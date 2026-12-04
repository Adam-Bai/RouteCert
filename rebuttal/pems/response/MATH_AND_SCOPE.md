# 原生响应检查的数学含义

## 为什么不能只补一个正曲率数字

设固定窗口、注意力与第一层状态后，原网络的最后一层为

\[
T(\omega)=\operatorname{LN}\!\left[h+\operatorname{GELU}\!\left(a+\mathcal W_g(Sh-\omega)\right)\right].
\]

这里向 Laplacian field \(Lh=h-Sh\) 添加 \(\omega\)，所以原生 message 变为 \(Sh-\omega\)。定义原生输出的精确残差方程

\[
\mathcal G(X,\omega)=X-T(\omega).
\]

则

\[
\partial_X\mathcal G=I,\qquad
\partial_\omega\mathcal G=-DT(\omega).
\]

也可以事后构造

\[
F_\omega(X)=\tfrac12\|X-T(\omega)\|_F^2,
\qquad \nabla_X^2F_\omega=I.
\]

这给出全局 \(m=1\)，却没有证明

\[
\partial_\omega\mathcal G=\nu L^*\Pi.
\]

原生导数包含 LayerNorm、GELU 和 feature mixing 的导数。原 gate 使用 \(\nu=1,\Pi=I\)，其 canonical map 是 \(V\mapsto L^\top V\)。二者必须审计，不能由 Hessian I 推出。对于这个人为构造的二次目标，其完整梯度是实际输出位移，不是自动等于先前声明的 structural forcing；若把差额归入 nuisance，仍需独立控制相应预算。

## 此声明接口上的结构性障碍

在上述 post-diffusion 扰动接口，后续 linear/GELU/LayerNorm 均逐节点作用，所以 \(DT\) 对节点是 block diagonal。原 gate 的 canonical map \(L^\top\otimes I_d\) 则在每条非零非对角 diffusion edge 上具有跨节点项。

若存在 \(i\ne j\) 使 \(S_{ji}\ne0\)，取只支撑于节点 \(j\) 的扰动 \(V\)，则

\[
\bigl(\partial_\omega\mathcal G[V]\bigr)_i=0,
\qquad
(L^\top V)_i=-S_{ji}V_j\ne0.
\]

因此，在这个明确的、全空间的证据注入接口上，两者不可能相等。这一结论不依赖训练权重，但依赖该接口的定义、冻结上游计算及全空间扰动域。它不是对其他接口、受限可达扰动域或完整 RouteCert 的普遍不可能性结论。

如果 \(S\) 对称且有特征向量 \(Sq=q\)，则 \(V=qc^\top\) 还满足 \(L^\top V=0\)。代码检查原生响应及 head 响应是否仍非零。不能在没有额外证明时把这种受控 field 扰动说成自然 graph/transport 变化。

## 这个受控接口可以得到解析有限响应界

“canonical forcing 失配”不意味着非线性网络没有任何可证明的响应界。对 exact-real 的 LayerNorm，中心化投影范数不超过一，且

\[
\operatorname{Lip}(\operatorname{LN})\le\frac{\|\gamma\|_\infty}{\sqrt{\epsilon_{\rm LN}}}.
\]

对 exact GELU，\(\operatorname{GELU}'(x)=\Phi(x)+x\phi(x)\)，由 \(0\le\Phi\le1\) 及 \(\sup_x|x\phi(x)|=(2\pi e)^{-1/2}<1\)，可采用保守全局界二。因此

\[
\|T(\omega_1)-T(\omega_0)\|_F
\le K_{\rm field}\|\omega_1-\omega_0\|_F,
\qquad
K_{\rm field}=\frac{2\|\gamma\|_\infty\|W_g\|_F}{\sqrt{\epsilon_{\rm LN}}}.
\]

代码对矩阵 Frobenius 范数和该乘积向外舍入，在通常 IEEE-754 基本运算/平方根语义下给出存储参数所定义实数模型的上端点。这是解析界，不是用有限 JVP 样本“估计”全局 Lipschitz 常数。它可能很保守。

该界控制的是已明确声明的 last-field 注入，而不是直接控制原历史状态如何更新成当前状态。若要换用此响应界，仍需证明实际干预与观测到的更新属于同一对象，并核算其余输入变化；不能仅凭存在 \(K_{\rm field}\) 就宣布原 RouteCert 证书闭环。

## 为什么相关性还不够

保存的自然状态差包含观测窗口与关系算子的共同变化。令 \(T(x,S)\) 表示固定 diffusion 后的原生网络，则

\[
T(x_t,S_t)-T(x_{t-1},S_{t-1})
=\underbrace{T(x_t,S_t)-T(x_t,S_{t-1})}_{\text{固定当前窗口的图作用}}
+\underbrace{T(x_t,S_{t-1})-T(x_{t-1},S_{t-1})}_{\text{固定前一算子的窗口作用}}.
\]

因此，\(\|z\|\) 与整个状态差的相关性，不能代替完整梯度身份、驻点方程或有限区域响应保证。代码直接重算该分解，不读取未来目标。

## 已更新状态的直接读出界

同一当前窗口下，两个读出只改变保存的状态，故共同的 observation offset 与 bias 在实数算术中相消。原始单位预测差为

\[
\delta\widehat y_{ih}=s_i\sum_k W_{hk}(M_{t,ik}-\bar M_{ik}).
\]

对任何共同目标和任意非空共同 mask \(A\)，

\[
|\operatorname{MAE}_A(\widehat y_t,y)-\operatorname{MAE}_A(\widehat y_{\rm reuse},y)|
\le |A|^{-1}\sum_{(i,h)\in A}|\delta\widehat y_{ih}|
\le\max_{i,h}|\delta\widehat y_{ih}|.
\]

不读未来 mask 时，只有最后一个 mask-agnostic 上界适用于任意有效子集。无 mask 的均值端点可以使用均值上界。代码逐次使用 nextafter 向外扩张乘法与加法区间，并用 Fraction 的精确有理数验证工具。

该界针对已保存数组的 exact-real linear head。它不处理完整 native forward 的浮点模型误差，也不避免计算更新状态。它能回答“是否完全没有任何 native loss-displacement envelope”，但不能冒充原 RouteCert 的预更新响应证书或部署收益。
