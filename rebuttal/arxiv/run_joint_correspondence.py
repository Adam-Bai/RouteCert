#!/usr/bin/env python3
"""Joint correspondence audit on ogbn-arxiv; see the accompanying README.
No old result directory is modified. No evaluation label is parsed before all
conditions, bounds and predictions are frozen. --self-test uses synthetic data.
"""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, math, platform, secrets, struct, sys, tempfile, time, traceback
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
import numpy as np
import scipy
from scipy import sparse

UROUND = 2.0 ** -53
TINY = np.finfo(np.float64).tiny
ETA, NU, K, SOLVER_EPS = .5, .25, 12, 1e-6
ALPHA = 8.0 / 13.0
BLOCK, CHUNK = 8, 2048

def check_arithmetic_environment():
    observed=float(np.float64(TINY)*np.float64(.5))
    expected=float.fromhex('0x0.8p-1022')
    if struct.pack('>d',observed)!=struct.pack('>d',expected):
        raise ArithmeticError('Gradual underflow required by elementwise interval operations')

def up(x): return np.nextafter(np.asarray(x, dtype=np.float64), np.inf)
def dn(x): return np.nextafter(np.asarray(x, dtype=np.float64), -np.inf)
def point(x): return (np.asarray(x, dtype=np.float64), np.asarray(x, dtype=np.float64))
def ia(a, b): return dn(a[0] + b[0]), up(a[1] + b[1])
def ins(a, b): return dn(a[0] - b[1]), up(a[1] - b[0])
def im(a, b):
    v = [a[0]*b[0], a[0]*b[1], a[1]*b[0], a[1]*b[1]]
    return dn(np.minimum.reduce(v)), up(np.maximum.reduce(v))
def isc(a, c): return im(a, point(float(c)))
def ic(q):
    q = Fraction(q); f = float(q); exact = Fraction.from_float(f)
    return (math.nextafter(f, -math.inf) if exact > q else f,
            math.nextafter(f, math.inf) if exact < q else f)
def gamma(k):
    k = np.asarray(k, dtype=np.float64)
    if np.max(k) * UROUND >= .01: raise ArithmeticError("Unsupported rounding budget")
    return up(up(k*UROUND) / dn(1-up(k*UROUND)))

def sqrt_endpoint(x, upper):
    x = max(0., float(x)); r = math.sqrt(x)
    a, b = x.as_integer_ratio()
    for _ in range(32):
        p, q = r.as_integer_ratio()
        ok = p*p*b >= a*q*q if upper else p*p*b <= a*q*q
        if ok: return r
        r = math.nextafter(r, math.inf if upper else -math.inf)
    raise ArithmeticError("Cannot bracket square root")

SQRT2 = sqrt_endpoint(2., True)
EXP_COEFF = [ic(Fraction(1, math.factorial(j))) for j in range(13)]
EXP_REM = ic(Fraction(8, 7) * Fraction(1, 8)**13 / math.factorial(13))[1]
LOG_COEFF = [ic(Fraction(1, 2*j+1)) for j in range(22)]
LOG_REM = ic(2 * Fraction(1, 3)**45 / (45 * (1-Fraction(1, 9))))[1]
l2lo = 2 * sum((Fraction(1, 3)**(2*j+1) / (2*j+1) for j in range(22)), Fraction(0))
LN2 = (ic(l2lo)[0], ic(l2lo + Fraction(LOG_REM))[1])

def exp_endpoint(x):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all() or np.max(x) > 1e-8:
        raise ArithmeticError("Unexpected stable-exponential input")
    low_tail = x < -128.
    v = np.maximum(x, -128.)
    h = dn(v/1024.), up(v/1024.)
    p = point(0.)
    p = EXP_COEFF[-1]
    for c in EXP_COEFF[-2::-1]: p = ia(im(p, h), c)
    p = (np.maximum(0., dn(p[0]-EXP_REM)), up(p[1]+EXP_REM))
    for _ in range(10):
        p = np.maximum(0., dn(p[0]*p[0])), up(p[1]*p[1])
    return np.where(low_tail, 0., p[0]), np.where(low_tail, 2.**-128, p[1])

def positive_sum(a, axis):
    n = a[0].shape[axis]; g = gamma(2*n+4); tiny = up((2*n+4)*TINY)
    lo = np.sum(a[0], axis=axis); hi = np.sum(a[1], axis=axis)
    return (np.maximum(0., dn(dn(lo/up(1+g))-tiny)),
            up(up(hi/dn(1-g))+tiny))

def exp_shift_sum(z):
    m = np.max(z, axis=1, keepdims=True)
    x = dn(z-m), up(z-m)
    el = exp_endpoint(x[0])[0]; eh = exp_endpoint(x[1])[1]
    return (el, eh), positive_sum((el, eh), 1), m[:, 0]

def soft_interval(z):
    lo = np.empty_like(z); hi = np.empty_like(z)
    for s in range(0, len(z), CHUNK):
        sl = slice(s, s+CHUNK)
        e, d, _ = exp_shift_sum(z[sl])
        if np.any(d[0] <= 0): raise ArithmeticError("Nonpositive softmax denominator")
        lo[sl] = np.maximum(0., dn(e[0]/d[1][:, None]))
        hi[sl] = np.minimum(1., up(e[1]/d[0][:, None]))
    return lo, hi

def log_endpoint(x):
    x = np.asarray(x, dtype=np.float64)
    if np.any(x <= 0) or not np.isfinite(x).all(): raise ArithmeticError("Invalid log input")
    mant, ex = np.frexp(x); mant *= 2.; ex = ex.astype(np.int64)-1
    num = (dn(mant-1), up(mant-1)); den = (dn(mant+1), up(mant+1))
    z = np.maximum(0., dn(num[0]/den[1])), up(num[1]/den[0])
    z2 = im(z, z); p = LOG_COEFF[-1]
    for c in LOG_COEFF[-2::-1]: p = ia(im(p, z2), c)
    v = isc(im(z, p), 2.)
    v = v[0], up(v[1]+LOG_REM)
    term = im(point(ex.astype(float)), LN2)
    return ia(v, term)

def ce_interval(z, y):
    lo, hi = np.empty(len(z)), np.empty(len(z))
    for s in range(0, len(z), CHUNK):
        sl = slice(s, s+CHUNK); block = z[sl]
        _, d, m = exp_shift_sum(block)
        ld = log_endpoint(d[0])[0], log_endpoint(d[1])[1]
        delta = ins(point(m), point(block[np.arange(len(block)), y[sl]]))
        out = ia(delta, ld); lo[sl], hi[sl] = out
    return lo, hi

def square_sum_bounds(x, axis=None):
    count = x.size if axis is None else x.shape[axis]
    g = gamma(2*count+4); t = up((2*count+4)*TINY)
    val = np.sum(x*x, axis=axis)
    return (np.maximum(0., dn(dn(val/up(1+g))-t)),
            up(up(val/dn(1-g))+t))

def norm_bounds(a):
    lo, hi = a
    lowabs = np.where((lo <= 0) & (hi >= 0), 0., np.minimum(np.abs(lo), np.abs(hi)))
    highabs = np.maximum(np.abs(lo), np.abs(hi))
    low = square_sum_bounds(lowabs)[0]; high = square_sum_bounds(highabs)[1]
    return sqrt_endpoint(low, False), sqrt_endpoint(high, True)

def row_norm_up(x):
    a = square_sum_bounds(x, 1)[1]
    return np.fromiter((sqrt_endpoint(v, True) for v in a), float, count=len(a))

def row_difference_up(x, y):
    d = ins(point(x), point(y))
    return row_norm_up(np.maximum(np.abs(d[0]), np.abs(d[1])))

class SparseEnvelope:
    """Standard dot-product gamma bound; float64, no fast-math reassociation."""
    def __init__(self, a):
        self.a = a.tocsr(); self.ab = abs(self.a).tocsr()
        k = np.diff(self.a.indptr)
        self.g = gamma(2*k+4)[:, None]
        self.tiny = up((2*k+4)*TINY)[:, None]
    def mag_upper(self, value):
        return up(up(value/dn(1-self.g))+self.tiny)
    def interval(self, x):
        xl, xh = x
        outl = np.empty((self.a.shape[0], xl.shape[1]))
        outh = np.empty_like(outl)
        for j in range(0, xl.shape[1], BLOCK):
            sl = slice(j, j+BLOCK); l, h = xl[:, sl], xh[:, sl]
            mid = .5*l + .5*h
            radius = np.maximum(up(mid-l), up(h-mid))
            radius = np.maximum(0., radius)
            v = self.a @ mid
            mag = self.mag_upper(self.ab @ np.abs(mid))
            prop = self.mag_upper(self.ab @ radius)
            err = up(up(self.g*mag)+self.tiny)
            err = up(err+prop)
            outl[:, sl], outh[:, sl] = dn(v-err), up(v+err)
        return outl, outh
    def prediction(self, x):
        value = self.a @ x
        mag = self.mag_upper(self.ab @ np.abs(x))
        err = up(up(self.g*mag)+self.tiny)
        return value, row_norm_up(err)
    def rownorm(self):
        counts = np.diff(self.a.indptr)
        g = gamma(2*counts+4)
        val = np.asarray(self.a.multiply(self.a).sum(axis=1)).ravel()
        upper = up(up(val/dn(1-g))+up((2*counts+4)*TINY))
        return np.fromiter((sqrt_endpoint(v, True) for v in upper), float, len(upper))
    def absolute_row_sum_upper(self):
        v=np.asarray(self.ab.sum(axis=1)).ravel()
        return float(np.max(up(up(v/dn(1-self.g[:,0]))+self.tiny[:,0])))

def soft(z):
    e = np.exp(z-z.max(axis=1, keepdims=True)); return e/e.sum(axis=1, keepdims=True)
def ce(z, y):
    m = z.max(axis=1)
    return m+np.log(np.exp(z-m[:,None]).sum(axis=1))-z[np.arange(len(z)), y]
def normup(a): return norm_bounds(a)[1]

def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""): h.update(b)
    return h.hexdigest()

def build_graph(ids, years, edges):
    n=len(years); loc=np.full(n,-1,np.int64);loc[ids]=np.arange(len(ids))
    keep=(loc[edges[:,0]]>=0)&(loc[edges[:,1]]>=0)
    s,d=loc[edges[keep,0]],loc[edges[keep,1]]
    a=sparse.coo_matrix((np.ones(2*len(s)),(np.r_[s,d],np.r_[d,s])),
        shape=(len(ids),len(ids))).tocsr()
    a.sum_duplicates();a.data[:]=1.;a.setdiag(1.)
    degree=np.asarray(a.sum(axis=1)).ravel()
    inv=1/np.sqrt(degree)
    L=sparse.eye(len(ids),format="csr")-sparse.diags(inv)@a@sparse.diags(inv)
    R=.5*(sparse.eye(len(ids),format="csr")+sparse.diags(1/degree)@a)
    return L.tocsr(),R.tocsr()

class Objective:
    def __init__(self, L, S, task, a, pb, pbi, eta):
        self.L=L;self.LT=L.T.tocsr();self.le=SparseEnvelope(L);self.lte=SparseEnvelope(self.LT)
        self.S=S;self.task=task;self.a=a;self.pb=pb;self.pbi=pbi
        self.eta=eta;self.teacher=soft(S)
    def grad(self,u):
        v=self.L@(u-self.a)-self.pb
        return (u-self.S)+self.eta*(soft(u)-self.teacher)+NU*(self.LT@(self.task[:,None]*v))
    def phi_interval(self,u):
        p=soft_interval(u)
        return ia(ins(point(u),point(self.S)),isc(ins(p,point(self.teacher)),self.eta))
    def gradient_interval(self,u):
        v=ins(self.le.interval(ins(point(u),point(self.a))),self.pbi)
        v=(v[0]*self.task[:,None],v[1]*self.task[:,None])
        relational=isc(self.lte.interval(v),NU)
        return ia(self.phi_interval(u),relational)
    def bar_intervals(self,bar,carried):
        omega=ins(self.le.interval(point(carried)),self.pbi)
        masked=(omega[0]*self.task[:,None],omega[1]*self.task[:,None])
        z=isc(self.lte.interval(masked),NU); b=self.phi_interval(bar)
        return ia(b,z),z,normup(b)
    def solve(self,start,certify=True):
        u=start.copy()
        certified_checks=0;next_check=0
        for j in range(401):
            g=self.grad(u);res=float(np.linalg.norm(g))
            if not np.isfinite(res):raise ArithmeticError("Nonfinite solver")
            if res<=1e-8 and j>=next_check:
                if not certify:return u,res
                bound=normup(self.gradient_interval(u))
                if bound<=SOLVER_EPS:return u,bound
                certified_checks+=1;next_check=j+20
                if certified_checks>=3:
                    raise ArithmeticError('REFUSE_NUMERICAL_RESIDUAL_ENVELOPE: '+str(bound))
                if j==400:break
            if j==400:break
            u-=ALPHA*g
        raise ArithmeticError("REFUSE_SOLVER_OR_NUMERICAL_BUDGET")

def family_permutations(old_years, fraction, seed):
    rng=np.random.default_rng(seed);groups=[]
    for y in np.unique(old_years):
        ix=np.flatnonzero(old_years==y);rng.shuffle(ix)
        groups.extend(ix[j:j+8].copy() for j in range(0,len(ix)-7,8))
    rng.shuffle(groups)
    if not groups:raise ValueError("No eligible within-year identity groups")
    groups=groups[:min(len(groups),max(1,int(math.ceil(fraction*len(old_years)/8))))]
    maps=[]
    for k in range(8):
        perm=np.arange(len(old_years))
        for g in groups:perm[g]=np.roll(g,k)
        maps.append(perm)
    return maps,len(groups)*8/len(old_years)

def inject(rows, x, n):
    out=np.zeros((n,x.shape[1]));out[rows]=x;return out

def audit_transition(prev_ids, prev_L, prev_U, ids, L, R, S, years, root, stamp):
    root.mkdir(parents=True,exist_ok=False)
    n=len(ids);pos=np.searchsorted(ids,prev_ids)
    if not np.array_equal(ids[pos],prev_ids):raise ValueError("Bad transport support")
    perms,masked=family_permutations(years[prev_ids],.10,20261027+stamp)
    true_k=[0,2,4,6][secrets.randbelow(4)]
    truth={"true_key":true_k,"masked_node_fraction":masked,
        "generation":"controlled cyclic alias key, independent of outcomes"}
    write_json(root/"evaluator_only_truth.json",truth)
    # Only this masking interface uses the private key; audit calculations below do not.
    ptrue=perms[true_k]
    old=prev_U[ptrue].copy()
    oldL=prev_L[ptrue][:,ptrue].tocsr()
    oldB=oldL@old
    oldBi=SparseEnvelope(oldL).interval(point(old))
    query=years[ids]==stamp;qr=SparseEnvelope(R[query]);rn=qr.rownorm()
    nq=int(query.sum());a=S.copy();a[pos]=0.
    all_cases={}; start_total=time.perf_counter()
    lnorm_product=up(SparseEnvelope(L).absolute_row_sum_upper()*
        SparseEnvelope(L.T).absolute_row_sum_upper())
    variants=[("recent_nonlinear",ETA,list(range(8))),
              ("fullspace_nonlinear",ETA,[0,2,4,6]),
              ("recent_quadratic",0.,[0,2,4,6])]
    for name,eta,keys in variants:
        folder=root/name;folder.mkdir()
        task=np.ones(n) if name.startswith("fullspace") else (years[ids]>=stamp-1).astype(float)
        stats={}; r0=None;f0=None
        # Candidate membership, not outcome or true-key lookup, controls this loop.
        for key in keys:
            tick=time.perf_counter();rows=pos[perms[key]]
            write_json(root/'CURRENT_CANDIDATE.json',{'variant':name,'candidate':key,'phase':'bar_gradient_enclosures'})
            print(stamp,name,'candidate',key,'begin gradient envelopes',flush=True)
            carried=inject(rows,old,n);bar=carried+a
            pb=inject(rows,oldB,n)
            pbi=(inject(rows,oldBi[0],n),inject(rows,oldBi[1],n))
            obj=Objective(L,S,task,a,pb,pbi,eta)
            gb,zb,bup=obj.bar_intervals(bar,carried)
            gn=norm_bounds(gb);zn=norm_bounds(zb)
            if key==0:
                np.save(folder/"g0_lo.npy",gb[0]);np.save(folder/"g0_hi.npy",gb[1])
                np.save(folder/"z0_lo.npy",zb[0]);np.save(folder/"z0_hi.npy",zb[1])
                gz0,zup0=gn[1],zn[1]
                rho_g=(0.,0.);rho_z=(0.,0.)
            else:
                g0=(np.load(folder/"g0_lo.npy",mmap_mode="r"),np.load(folder/"g0_hi.npy",mmap_mode="r"))
                z0=(np.load(folder/"z0_lo.npy",mmap_mode="r"),np.load(folder/"z0_hi.npy",mmap_mode="r"))
                rho_g=norm_bounds(ins(gb,g0));rho_z=norm_bounds(ins(zb,z0))
            del gb,zb
            reuse,er=qr.prediction(bar)
            if key==0:r0=reuse.copy()
            uk=bar.copy()
            for _ in range(K):uk-=ALPHA*obj.grad(uk)
            rk,ek=qr.prediction(uk)
            residual_k=normup(obj.gradient_interval(uk))
            write_json(root/'CURRENT_CANDIDATE.json',{'variant':name,'candidate':key,'phase':'full_solver','refinement_residual_upper':residual_k})
            full,residual_full=obj.solve(uk)
            rf,ef=qr.prediction(full)
            if key==0:f0=rf.copy()
            # Bounds are relative to finite-solver output for each candidate.
            tail=up(rn*up(residual_k+SOLVER_EPS))
            moving=up(SQRT2*up(up(row_difference_up(rk,reuse)+ek)+up(er+up(tail+ef))))
            fixed=up(SQRT2*up(up(row_difference_up(rk,r0)+ek)+up(tail+ef)))
            refreshed=up(SQRT2*up(up(row_difference_up(rk,f0)+ek)+up(tail+ef)))
            shift=up(row_difference_up(reuse,r0)+er)
            shift_updated=up(row_difference_up(reuse,f0)+er)
            np.savez_compressed(folder/f"candidate_{key}.npz",
                node_ids=ids[query],reuse=reuse,updated=rf,
                moving=moving,fixed=fixed,refreshed=refreshed,shift=shift,shift_updated=shift_updated,
                readout_error_reuse=er,readout_error_updated=ef)
            if key==0:
                embed=sparse.coo_matrix((np.ones(len(pos)),(rows,np.arange(len(rows)))),
                    shape=(n,len(rows))).tocsr()
                raw=L-embed@oldL@embed.T
                defect=L@embed-embed@oldL
                omega=L@carried-pb
                z=NU*(L.T@(task[:,None]*omega));g=obj.grad(bar)
                rfeature=qr.a@S
                prob=soft(reuse);entropy=-np.sum(prob*np.log(np.maximum(prob,1e-300)),axis=1)
                scores={
                    "raw_drift":np.sqrt(np.asarray(raw.multiply(raw).sum(axis=1)).ravel())[query],
                    "operator_defect":np.sqrt(np.asarray(defect.multiply(defect).sum(axis=1)).ravel())[query],
                    "omega":np.linalg.norm(omega[query],axis=1),
                    "z":np.linalg.norm(z[query],axis=1),
                    "gradient":np.linalg.norm(g[query],axis=1),
                    "entropy":entropy,
                    "random":np.random.default_rng(20261027).random(nq)}
                one=qr.a@(bar-ALPHA*obj.grad(bar))
                np.savez_compressed(folder/"nominal_baselines.npz",
                    feature_only=S[query],current_graph_feature=rfeature,
                    one_step=one,fixed_K=rk,**scores)
            omega_forward=L@carried-pb
            z_forward=NU*(L.T@(task[:,None]*omega_forward))
            b_forward=(bar-S)+eta*(soft(bar)-obj.teacher)
            identity_error=float(np.max(np.abs(obj.grad(bar)-b_forward-z_forward)))
            if identity_error>1e-9*max(1.,float(np.max(np.abs(obj.grad(bar))))):
                raise ArithmeticError('Gradient decomposition failed')
            stats[str(key)]={"B_upper":bup,"g_lower":gn[0],"g_upper":gn[1],
                "z_lower":zn[0],"z_upper":zn[1],"rho_g":list(rho_g),"rho_z":list(rho_z),
                "refinement_residual_upper":residual_k,
                "full_residual_upper":residual_full,
                "gradient_decomposition_max_abs_error":identity_error,
                "curvature_lower":1.,
                "curvature_upper_envelope":float(up(up(1+eta/2)+up(NU*lnorm_product))),
                "seconds":time.perf_counter()-tick}
            print(stamp,name,"candidate",key,"certified residual",residual_full,flush=True)
        families={"point":[0],"main":[0,2,4,6]}
        if len(keys)==8:families["wide"]=list(range(8))
        for family,kk in families.items():
            B=max(stats[str(k)]["B_upper"] for k in kk)
            rg=max(stats[str(k)]["rho_g"][1] for k in kk)
            rz=max(stats[str(k)]["rho_z"][1] for k in kk)
            Aj=up(up(gz0+rg)+SOLVER_EPS)
            As=up(up(up(B+zup0)+rz)+SOLVER_EPS)
            moving=fixed=refreshed=shift=shift_updated=numeric_moving=None
            for k in kk:
                with np.load(folder/f"candidate_{k}.npz") as z:
                    moving=z["moving"].copy() if moving is None else np.maximum(moving,z["moving"])
                    fixed=z["fixed"].copy() if fixed is None else np.maximum(fixed,z["fixed"])
                    refreshed=z["refreshed"].copy() if refreshed is None else np.maximum(refreshed,z["refreshed"])
                    one_shift=up(z["shift"]+z["readout_error_updated"])
                    shift=one_shift.copy() if shift is None else np.maximum(shift,one_shift)
                    one_updated_shift=up(z['shift_updated']+z['readout_error_updated'])
                    shift_updated=one_updated_shift.copy() if shift_updated is None else np.maximum(shift_updated,one_updated_shift)
                    one_error=up(z["readout_error_reuse"]+z["readout_error_updated"])
                    numeric_moving=one_error.copy() if numeric_moving is None else np.maximum(numeric_moving,one_error)
            coarse_joint=up(SQRT2*up(rn*Aj));coarse_sep=up(SQRT2*up(rn*As))
            original_fixed=up(coarse_joint+up(SQRT2*shift))
            best=np.minimum(coarse_joint,coarse_sep)
            np.savez_compressed(folder/f"family_{family}.npz",
                moving=moving,fixed=fixed,refreshed=refreshed,
                original_joint=coarse_joint,original_separated=coarse_sep,
                original_joint_moving_numeric=up(coarse_joint+up(SQRT2*numeric_moving)),
                original_separated_moving_numeric=up(coarse_sep+up(SQRT2*numeric_moving)),
                original_best_fixed=up(best+up(SQRT2*shift)),
                original_best_refreshed=up(best+up(SQRT2*shift_updated)),
                naive_rho_z_joint=up(up(SQRT2*up(rn*up(up(gz0+rz)+SOLVER_EPS)))+up(SQRT2*numeric_moving)),
                original_joint_fixed=original_fixed)
            all_cases[name+"__"+family]={"folder":name,"family":family,"keys":kk,
                "rho_g_lower":max(stats[str(k)]['rho_g'][0] for k in kk),
                "rho_g_upper":rg,"rho_z_lower":max(stats[str(k)]['rho_z'][0] for k in kk),
                "rho_z_upper":rz,"B_upper":B}
        write_json(folder/"candidate_diagnostics.json",stats)
    # Pure task-null and coordinate-covariance algebraic checks, not performance claims.
    canonical_bar=inject(pos,prev_U,n)+a
    matched=inject(pos[perms[true_k]],old,n)+a
    canonical_field=inject(pos,prev_L@prev_U,n)
    matched_field=inject(pos[perms[true_k]],oldB,n)
    canonical_bi=SparseEnvelope(prev_L).interval(point(prev_U))
    field_difference=ins((inject(pos[perms[true_k]],oldBi[0],n),inject(pos[perms[true_k]],oldBi[1],n)),
                         (inject(pos,canonical_bi[0],n),inject(pos,canonical_bi[1],n)))
    covariance_enclosed=bool(np.all(field_difference[0]<=0)&np.all(field_difference[1]>=0))
    if not covariance_enclosed:raise ArithmeticError('Coordinate field covariance enclosure failed')
    task=(years[ids]>=stamp-1).astype(float)
    rng=np.random.default_rng(19)
    null=rng.normal(size=(n,1))*(1-task[:,None])
    null_z=L.T@(task[:,None]*null)
    tests={"matched_coordinate_reference_error":float(np.max(np.abs(matched-canonical_bar))),
           "matched_coordinate_field_max_abs_error":float(np.max(np.abs(matched_field-canonical_field))),
           "matched_field_covariance_zero_enclosed":covariance_enclosed,
           "task_null_pullback_norm":float(np.linalg.norm(null_z)),
           "scope":"algebraic controls; neither is an independent natural utility result"}
    write_json(root/"controls.json",tests)
    write_json(root/"cases.json",all_cases)
    write_json(root/"transition_metadata.json",{"year":stamp,"nodes":n,"old_nodes":len(pos),
        "queries":nq,"node_projector_rank":int(task.sum()),"masked_fraction":masked,
        "audit_seconds":time.perf_counter()-start_total})
    write_json(root/'CURRENT_CANDIDATE.json',{'phase':'COMPLETE'})
    return all_cases,truth

def freeze_decisions(calroot,evalroot):
    cases=json.loads((evalroot/"cases.json").read_text());decisions={}
    with np.load(calroot/'recent_nonlinear/family_main.npz') as z:
        common={str(q):float(np.quantile(z['fixed'],q)) for q in [.5,.8,.95]}
    for case,desc in cases.items():
        name,family=desc["folder"],desc["family"]
        with np.load(calroot/name/f"family_{family}.npz") as z:
            ceilings={str(q):float(np.quantile(z["fixed"],q)) for q in [.5,.8,.95]}
        with np.load(evalroot/name/f"family_{family}.npz") as z:
            fixed=z["fixed"].copy();refreshed=z["refreshed"].copy()
            original_score=z['original_joint_fixed'].copy()
            ofixed=z['original_best_fixed'].copy();orefresh=z['original_best_refreshed'].copy()
        c=common["0.8"]
        supported=family!="point"
        action=np.where(fixed<=c,0,np.where(refreshed<=c,1,2)).astype(np.int8)
        if not supported:action[:]=2
        original_action=np.where(ofixed<=c,0,np.where(orefresh<=c,1,2)).astype(np.int8)
        if not supported:original_action[:]=2
        np.save(evalroot/name/f'original_actions_{family}.npy',original_action)
        curves=[]
        for q,cq in common.items():
            aq=np.where(fixed<=cq,0,np.where(refreshed<=cq,1,2)).astype(np.int8)
            if not supported:aq[:]=2
            np.save(evalroot/name/f'actions_{family}_q{q}.npy',aq)
            curves.append({'q':float(q),'ceiling':cq,'reuse':int((aq==0).sum()),
                'refresh':int((aq==1).sum()),'unresolved':int((aq==2).sum())})
        decisions[case]={"own_calibration_ceilings":ceilings,"common_primary_ceilings":common,
            "width_action_curves":curves,"admit_reuse":int((action==0).sum()),
            "original_gate_same_ceiling":{"reuse":int((original_action==0).sum()),
                "refresh":int((original_action==1).sum()),"unresolved":int((original_action==2).sum())},
            "certified_refresh":int((action==1).sum()),"unresolved_refusal":int((action==2).sum()),
            "declared_family_contract_supported":supported,
            "refusal_reason":"width_or_remaining_correspondence" if supported else "unsupported_singleton_after_identity_masking"}
        np.save(evalroot/name/f"actions_{family}.npy",action)
        with np.load(evalroot/name/'nominal_baselines.npz') as z:
            scores={k:z[k].copy() for k in ['raw_drift','operator_defect','omega','z','gradient','entropy','random']}
        scores['refined_fixed']=fixed;scores['original_joint']=original_score
        abstain=int((action==2).sum());refresh=int((action==1).sum());policies={}
        for method,score in scores.items():
            order=np.argsort(-score,kind='stable')
            choose=np.zeros(len(fixed),bool);choose[order[:int(math.ceil(.2*len(fixed)))]]=True
            matched=np.zeros(len(fixed),np.int8)
            matched[order[:abstain]]=2;matched[order[abstain:abstain+refresh]]=1
            policies[method+'__20pct']=choose;policies[method+'__matched']=matched
        np.savez_compressed(evalroot/name/f'policies_{family}_before_outcomes.npz',**policies)
    write_json(evalroot/"decisions_before_outcomes.json",decisions)
    return cases,decisions

def evaluate(evalroot,labels):
    cases=json.loads((evalroot/"cases.json").read_text())
    decisions=json.loads((evalroot/"decisions_before_outcomes.json").read_text())
    truth=json.loads((evalroot/"evaluator_only_truth.json").read_text())
    rows=[];checks={};loss_cache={}
    def loss_interval(folder,key,kind):
        cache_key=(folder.name,key,kind)
        if cache_key not in loss_cache:
            with np.load(folder/f'candidate_{key}.npz') as z:
                loss_cache[cache_key]=ce_interval(z[kind],labels)
        return loss_cache[cache_key]
    for case,desc in cases.items():
        folder=evalroot/desc["folder"];kk=desc["keys"];true=truth["true_key"]
        with np.load(folder/"candidate_0.npz") as z:
            reuse=z["reuse"].copy();update=z["updated"].copy()
        with np.load(folder/f"family_{desc['family']}.npz") as z:
            bounds={k:z[k].copy() for k in z.files}
        base=loss_interval(folder,0,'reuse')
        nominal_updated_loss=loss_interval(folder,0,'updated')
        certified=possible=0
        original_bad={"joint_moving":0,"separated_moving":0,"joint_fixed":0,
            "best_fixed":0,"best_refreshed":0}
        naive_fail=0
        for key in kk:
            with np.load(folder/f"candidate_{key}.npz") as z:
                actual=loss_interval(folder,key,'updated')
                reference=loss_interval(folder,key,'reuse')
                fixed_delta=norm_abs_interval(ins(actual,base))
                moving_delta=norm_abs_interval(ins(actual,reference))
                refreshed_delta=norm_abs_interval(ins(actual,nominal_updated_loss))
                certified+=int((fixed_delta[0]>bounds["fixed"]).sum())
                possible+=int((fixed_delta[1]>bounds["fixed"]).sum())
                if np.any(moving_delta[1]>bounds["moving"]):
                    raise ArithmeticError("Moving-reference enclosure check failed")
                if np.any(refreshed_delta[1]>bounds['refreshed']):
                    raise ArithmeticError('Refreshed-reference enclosure check failed')
                original_bad["joint_moving"]+=int((moving_delta[1]>bounds["original_joint_moving_numeric"]).sum())
                original_bad["separated_moving"]+=int((moving_delta[1]>bounds["original_separated_moving_numeric"]).sum())
                original_bad["joint_fixed"]+=int((fixed_delta[1]>bounds["original_joint_fixed"]).sum())
                original_bad['best_fixed']+=int((fixed_delta[1]>bounds['original_best_fixed']).sum())
                original_bad['best_refreshed']+=int((refreshed_delta[1]>bounds['original_best_refreshed']).sum())
                naive_fail+=int((moving_delta[0]>bounds["naive_rho_z_joint"]).sum())
        check={"certified_fixed_bound_violations":certified,
               "not_proved_by_interval_check":possible,
               "truth_in_family":true in kk,
               "candidate_count":len(kk),"original_upper_enclosure_exceedances":original_bad,
               "naive_radius_substitution_certified_violations":naive_fail,
               "family_contract_supported":desc["family"]!="point"}
        with np.load(folder/f'candidate_{true}.npz') as z:
            true_actual=loss_interval(folder,true,'updated')
            oracle=z['updated'].copy();true_reference=z['reuse'].copy()
        true_delta=norm_abs_interval(ins(true_actual,base))
        check['truth_fixed_bound_certified_violations']=int((true_delta[0]>bounds['fixed']).sum())
        check['truth_fixed_bound_not_enclosed']=int((true_delta[1]>bounds['fixed']).sum())
        if desc['family']!='point' and check['truth_fixed_bound_not_enclosed']:
            raise ArithmeticError('Supported-family truth endpoint not enclosed')
        dd_fixed=np.abs(ce(oracle,labels)-ce(reuse,labels))
        dd_moving=np.abs(ce(oracle,labels)-ce(true_reference,labels))
        dd_refresh=np.abs(ce(oracle,labels)-ce(update,labels))
        diag={}
        for bn,delta in [('original_joint_moving_numeric',dd_moving),
                         ('original_separated_moving_numeric',dd_moving),
                         ('moving',dd_moving),('original_joint_fixed',dd_fixed),
                         ('fixed',dd_fixed),('refreshed',dd_refresh)]:
            width=bounds[bn];positive=delta>1e-12
            diag[bn]={'median_width':float(np.median(width)),
                'q95_width':float(np.quantile(width,.95)),
                'positive_displacement_rows':int(positive.sum()),
                'median_bound_over_displacement':float(np.median(width[positive]/delta[positive])) if positive.any() else None}
        check['certificate_diagnostics']=diag
        checks[case]=check
        if possible:raise ArithmeticError("Fixed-reference enclosure check failed")
        if any(original_bad.values()):raise ArithmeticError("Original-branch enclosure check failed")
        def record(method,logits,emit=None,refresh=None):
            if emit is None:emit=np.ones(len(labels),bool)
            n=int(emit.sum())
            rows.append({"case":case,"method":method,"family_contract_supported":desc["family"]!="point",
                "emitted_fraction":float(emit.mean()),
                "refresh_fraction":None if refresh is None else float(refresh.mean()),
                "CE":float(ce(logits[emit],labels[emit]).mean()) if n else None,
                "accuracy":float((logits[emit].argmax(1)==labels[emit]).mean()) if n else None})
        record("reuse_nominal",reuse);record("update_nominal",update)
        with np.load(folder/"nominal_baselines.npz") as z:
            baseline={k:z[k].copy() for k in z.files}
        for name in ["feature_only","current_graph_feature","one_step","fixed_K"]:
            record(name,baseline[name])
        action=np.load(folder/f"actions_{desc['family']}.npy")
        pred=np.where((action==1)[:,None],update,reuse);emit=action!=2
        record("certified_gate",pred,emit,action==1)
        oa=np.load(folder/f'original_actions_{desc["family"]}.npy')
        record('original_branch_gate',np.where((oa==1)[:,None],update,reuse),oa!=2,oa==1)
        for curve in decisions[case]['width_action_curves']:
            q=str(curve['q'])
            qa=np.load(folder/f'actions_{desc["family"]}_q{q}.npy')
            record('gate_curve_q'+q,np.where((qa==1)[:,None],update,reuse),qa!=2,qa==1)
        # All policies use nominal (not oracle) updated predictions.
        with np.load(folder/f'policies_{desc["family"]}_before_outcomes.npz') as z:
            policies={k:z[k].copy() for k in z.files}
        for method in ['raw_drift','operator_defect','omega','z','gradient','entropy','random','refined_fixed','original_joint']:
            choose=policies[method+'__20pct']
            record(method+"_20pct",np.where(choose[:,None],update,reuse),refresh=choose)
            matched=policies[method+'__matched']
            record(method+"_matched_actions",np.where((matched==1)[:,None],update,reuse),
                   matched!=2,matched==1)
        if true in kk:
            with np.load(folder/f"candidate_{true}.npz") as z:oracle=z["updated"].copy()
            record("oracle_aligned_update_evaluation_only",oracle)
    return rows,checks

def norm_abs_interval(x):
    lo,hi=x
    return np.where((lo<=0)&(hi>=0),0.,np.minimum(np.abs(lo),np.abs(hi))),np.maximum(np.abs(lo),np.abs(hi))

def self_test():
    from decimal import Decimal, localcontext
    check_arithmetic_environment()
    rng=np.random.default_rng(42)
    x=np.vstack([rng.normal(size=(5,40))*5,np.linspace(-400.,400.,40),np.zeros(40),np.linspace(-1e-100,1e-100,40)])
    targets=np.arange(len(x))
    pl,ph=soft_interval(x);cl,ch=ce_interval(x,targets)
    with localcontext() as ctx:
        ctx.prec=80
        for i,row in enumerate(x):
            ex=[Decimal.from_float(float(v)).exp() for v in row];den=sum(ex)
            for j in range(40):
                val=ex[j]/den
                assert Decimal.from_float(float(pl[i,j]))<=val<=Decimal.from_float(float(ph[i,j]))
            loss=den.ln()-Decimal.from_float(float(row[i]))
            assert Decimal.from_float(float(cl[i]))<=loss<=Decimal.from_float(float(ch[i]))
    A=rng.normal(size=(7,9));X=rng.normal(size=(9,4))
    l,h=SparseEnvelope(sparse.csr_matrix(A)).interval(point(X))
    with localcontext() as ctx:
        ctx.prec=80
        for i in range(7):
            for j in range(4):
                val=sum(Decimal.from_float(float(A[i,k]))*Decimal.from_float(float(X[k,j])) for k in range(9))
                assert Decimal.from_float(float(l[i,j]))<=val<=Decimal.from_float(float(h[i,j]))
    # Exact structural radius zero need not imply a zero complete-gradient radius.
    S=np.zeros((2,40));S[0,0]=1.
    b0=S.copy();b1=np.zeros_like(S);b1[1,0]=1.
    # Here G(U)=0.5||U-S||^2 exactly; its exact minimizer is S.
    g0i=point(np.zeros_like(S))
    g1i=point(b1-S)
    rg=norm_bounds(ins(g1i,g0i))
    assert rg[0]>0
    delta=norm_abs_interval(ins(ce_interval(b1[:1],np.array([0])),ce_interval(S[:1],np.array([0]))))
    assert delta[0][0]>0
    naive_upper=0.
    assert delta[0][0]>naive_upper
    # Legal coordinate change with rectangular injection and uncoupled new coordinates.
    oldL=sparse.csr_matrix(rng.normal(size=(5,5)));oldU=rng.normal(size=(5,3))
    rows=np.array([3,0,5,1,6]);P=sparse.coo_matrix((np.ones(5),(rows,np.arange(5))),shape=(7,5)).tocsr()
    newL=(P@oldL@P.T).tocsr()
    left=SparseEnvelope(newL).interval(point(P@oldU))
    ob=SparseEnvelope(oldL).interval(point(oldU))
    right=(P@ob[0],P@ob[1]);omega=ins(left,right)
    legal=bool(np.all(omega[0]<=0)&np.all(omega[1]>=0));assert legal
    report={"scope":"SYNTHETIC_ONLY","decimal_softmax_and_loss_enclosures":True,
        "decimal_sparse_product_enclosures":True,"naive_rho_z_for_rho_g_counterexample":{
        "rho_z":0.,"rho_g_lower":rg[0],"rho_g_upper":rg[1],
        "base_objective":"exact quadratic, stationary minimizer S",
        "naive_joint_bound_upper":naive_upper,"loss_displacement_lower":float(delta[0][0])},
        "legal_rectangular_route_zero_enclosed":legal}
    # Exercise the entire two-probe pipeline, including ablations and outcome evaluation.
    with tempfile.TemporaryDirectory(prefix='routecert_joint_synthetic_') as td:
        testroot=Path(td);yr=np.repeat(np.arange(2014,2021),16);nn=len(yr)
        ee=np.array([(i,int(rng.integers(0,i+1))) for i in range(nn) for _ in range(3)])
        ss=rng.normal(size=(nn,40))
        for t in [2017,2019]:
            oi=np.flatnonzero(yr<=t-1);ii=np.flatnonzero(yr<=t)
            ol,_=build_graph(oi,yr,ee);ll,rr=build_graph(ii,yr,ee)
            audit_transition(oi,ol,ss[oi],ii,ll,rr,ss[ii],yr,testroot/str(t),t)
        freeze_decisions(testroot/'2017',testroot/'2019')
        rows,checks=evaluate(testroot/'2019',rng.integers(0,40,int((yr==2019).sum())))
        for name,check in checks.items():
            assert check['not_proved_by_interval_check']==0
            assert not any(check['original_upper_enclosure_exceedances'].values())
            if check['family_contract_supported']:assert check['truth_fixed_bound_not_enclosed']==0
        ff=testroot/'2019/recent_nonlinear'
        with np.load(ff/'family_main.npz') as main,np.load(ff/'family_wide.npz') as wide:
            assert np.all(wide['fixed']>=main['fixed'])
            assert np.all(wide['refreshed']>=main['refreshed'])
        assert np.all(np.load(ff/'actions_point.npy')==2)
        report['synthetic_joint_cases']=len(checks)
        report['synthetic_method_rows']=len(rows)
        report['all_supported_truth_endpoints_enclosed']=True
        report['unsupported_singleton_refuses']=True
        report['nested_family_widths_monotone']=True
    print(json.dumps(report,indent=2))
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--self-test",action="store_true")
    p.add_argument('--allow-exposed-evaluation',action='store_true',
        help='Explicitly acknowledge that this output parent already opened 2019 labels; no fresh-heldout claim.')
    p.add_argument("--root",type=Path)
    p.add_argument("--base-model",type=Path)
    p.add_argument("--out-parent",type=Path)
    args=p.parse_args()
    if args.self_test:self_test();return
    if any(x is None for x in (args.root,args.base_model,args.out_parent)):
        p.error("--root, --base-model and --out-parent are required for a data run")
    check_arithmetic_environment()
    root=args.root.resolve();base=args.base_model.resolve()
    for name in ["node_year.csv.gz","edge.csv.gz","node-feat.csv.gz","node-label.csv.gz"]:
        if not(root/"raw"/name).is_file():raise FileNotFoundError(root/"raw"/name)
    if not base.is_file():raise FileNotFoundError(base)
    exposure_marker=args.out_parent/'2019_OUTCOMES_OPENED.json'
    previously_opened=exposure_marker.exists()
    if previously_opened and not args.allow_exposed_evaluation:
        raise RuntimeError('2019 labels already opened by this experiment. Do not rerun for a fresh result; use --allow-exposed-evaluation only to acknowledge replay.')
    source_contract=base.parent/'protocol_frozen_before_training.json'
    if not source_contract.is_file():raise FileNotFoundError(source_contract)
    source=json.loads(source_contract.read_text())
    if source.get('version')!='native_citation_replay_v1' or source.get('train_labels')!='publication_year <= 2015':
        raise ValueError('Frozen source classifier provenance not established')
    old_manifest=base.parent/'output_sha256_manifest.json'
    if not old_manifest.is_file():raise FileNotFoundError(old_manifest)
    expected=json.loads(old_manifest.read_text()).get('base_model.npz')
    if expected!=sha(base):raise ValueError('Source base_model hash mismatch')
    out=args.out_parent/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out.mkdir(parents=True,exist_ok=False)
    print('OUTPUT_DIRECTORY:',out,flush=True)
    write_json(out/"protocol.json",{
        "experiment":"joint deterministic correspondence audit v2",
        "new_evaluation_year":2019,"calibration_width_year":2017,
        "evaluation_label_exposure_in_other_tasks":"not independently verified",
        "previous_exposure_in_this_output_parent":previously_opened,
        "explicit_replay_acknowledged":args.allow_exposed_evaluation,
        "base_model":"reuse frozen <=2015 classifier; no hyperparameter refit",
        "identity_intervention":"10% within-year blocks, 8 cyclic keys; main family [0,2,4,6]",
        "ground_truth":"private uniformly drawn main-family key; never input to audit or policy",
        "variants":["recent_nonlinear","fullspace_nonlinear","recent_quadratic"],
        "families":"point diagnostic; main4; wide8 for primary",
        "primary_case":"recent_nonlinear__main","primary_ceiling_quantile":.8,
        "K":K,"eta":ETA,"nu":NU,"solver_epsilon":SOLVER_EPS,
        "certificate":"original robust separated/joint plus separately named residual refinement",
        "fixed_reference":"actual nominal reuse/update outputs versus candidate-aligned updated output",
        "roundoff_model":"float64 standard sum/product error model, gamma(2k+4), outward endpoints; rational transcendental brackets",
        "not_claimed":["natural identity ambiguity","beta-mixing population coverage",
            "arbitrary nonconvex GNN certification","computation savings","formal software verification"],
        "environment":{"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__},
        "base_sha256":sha(base),"script_sha256":sha(Path(__file__))})
    def stage(s):write_json(out/"STATUS.json",{"stage":s,"complete":False});print(s,flush=True)
    try:
        stage("INPUTS")
        write_json(out/'input_sha256_manifest.json',{name:sha(root/'raw'/name)
            for name in ['node_year.csv.gz','edge.csv.gz','node-feat.csv.gz','node-label.csv.gz']})
        def load(name):
            with gzip.open(root/"raw"/name,"rt") as h:return np.loadtxt(h,delimiter=",",dtype=np.int64,ndmin=2)
        years=load("node_year.csv.gz").ravel();edges=load("edge.csv.gz")
        if len(years)!=169343:raise ValueError("Unexpected dataset release")
        with np.load(base) as z:W=z["W"].copy();mean=z["mean"].copy();scale=z["scale"].copy()
        if W.shape!=(129,40) or mean.shape!=(128,) or scale.shape!=(128,):raise ValueError("Wrong frozen classifier")
        if not all(np.isfinite(v).all() for v in [W,mean,scale]) or np.any(scale<=0):raise ValueError('Nonfinite source model')
        X=np.zeros((len(years),128));count=0
        with gzip.open(root/"raw/node-feat.csv.gz","rt") as h:
            for i,row in enumerate(csv.reader(h)):
                if i>=len(years):raise ValueError('Too many feature rows')
                if years[i]<=2019:X[i]=np.asarray(row,float)
                count=i+1
        if count!=len(years):raise ValueError("Feature count mismatch")
        X=(X-mean)/scale
        previous=None
        for year in [2015,2016,2017,2018,2019]:
            stage("BUILD_"+str(year));ids=np.flatnonzero(years<=year)
            L,R=build_graph(ids,years,edges);S=X[ids]@W[:-1]+W[-1]
            task=(years[ids]>=year-1).astype(float);a=np.zeros_like(S)
            if previous is None:
                pb=np.zeros_like(S);bar=S.copy()
            else:
                old_ids,oldL,oldU=previous;pos=np.searchsorted(ids,old_ids)
                a=S.copy();a[pos]=0;bar=inject(pos,oldU,len(ids))+a
                pb=inject(pos,oldL@oldU,len(ids))
            if year in [2017,2019]:
                stage("JOINT_AUDIT_"+str(year))
                audit_transition(*previous,ids,L,R,S,years,out/str(year),year)
            if year<2019:
                obj=Objective(L,S,task,a,pb,point(pb),ETA)
                # History is an observed finite state; it need not be an exact minimizer.
                u,_=obj.solve(bar,certify=False)
                previous=(ids,L,u)
                del obj,bar,pb,a,u
        stage("FREEZE_ALL_DECISIONS")
        cases,decisions=freeze_decisions(out/"2017",out/"2019")
        frozen={str(z.relative_to(out)):sha(z) for z in sorted(out.rglob("*")) if z.is_file()
                and z.name not in ['STATUS.json','CURRENT_CANDIDATE.json']}
        write_json(out/"PRE_OUTCOME_SHA256.json",frozen)
        stage("OPEN_2019_LABELS_ONCE")
        try:
            with exposure_marker.open('x') as h:
                json.dump({'first_open_output':str(out),'year':2019,
                    'created_utc':datetime.now(timezone.utc).isoformat()},h,indent=2)
        except FileExistsError:
            if not args.allow_exposed_evaluation:
                raise RuntimeError('Another run opened the evaluation cohort; stopping before label parsing')
        wanted=years==2019;labels=[];count=0
        with gzip.open(root/"raw/node-label.csv.gz","rt") as h:
            for i,line in enumerate(h):
                if wanted[i]:labels.append(int(line.strip()))
                count=i+1
        if count!=len(years) or len(labels)!=39711:raise ValueError("Evaluation labels mismatch")
        rows,checks=evaluate(out/"2019",np.asarray(labels,np.int64))
        with(out/"methods.csv").open("w",newline="") as h:
            w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        summary={"status":"JOINT_EXPLORATORY_AUDIT_COMPLETE","evaluation_year":2019,
            "evaluation_nodes":len(labels),"primary":"recent_nonlinear__main",
            "decisions":decisions,"interval_checks":checks,"methods":rows,
            "case_definitions":cases,
            "controlled_identity_intervention":True,"2020_labels_parsed":False,
            "statistical_population_coverage_claim":False,
            "numerical_scope":"outward enclosures under declared float64 dot-product model; not formal program verification"}
        write_json(out/"summary.json",summary)
        write_json(out/"STATUS.json",{"stage":"COMPLETE","complete":True})
        write_json(out/"output_sha256_manifest.json",{
            str(z.relative_to(out)):sha(z) for z in sorted(out.rglob("*")) if z.is_file()
            and z.name!="output_sha256_manifest.json"})
        primary='recent_nonlinear__main'
        selected={'reuse_nominal','update_nominal','feature_only','current_graph_feature','one_step','fixed_K',
            'certified_gate','original_branch_gate','raw_drift_matched_actions','raw_drift_20pct','refined_fixed_20pct',
            'oracle_aligned_update_evaluation_only'}
        brief={'status':summary['status'],'evaluation_nodes':len(labels),'primary_decisions':decisions[primary],
            'primary_cases':cases[primary],'primary_checks':checks[primary],
            'primary_methods':[r for r in rows if r['case']==primary and r['method'] in selected]}
        print("\nSUMMARY\n"+json.dumps(brief,indent=2)+"\nOUTPUT: "+str(out),flush=True)
    except Exception:
        write_json(out/"STATUS.json",{"stage":"FAILED","complete":False,"error":traceback.format_exc()})
        print("FAILED_OUTPUT:",out,flush=True)
        raise

if __name__=="__main__":main()

