from __future__ import annotations

import numpy as np
from scipy.signal import butter, coherence, filtfilt, hilbert, welch


BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


def bandpass_filter(
    signal: np.ndarray,
    sfreq_hz: float,
    low_hz: float,
    high_hz: float,
    order: int = 4,
) -> np.ndarray:
    """Band-pass filter [channels, samples] EEG data."""
    nyquist = sfreq_hz / 2.0
    low = low_hz / nyquist
    high = high_hz / nyquist

    if not 0.0 < low < high < 1.0:
        raise ValueError(
            f"Invalid band [{low_hz}, {high_hz}] for sfreq={sfreq_hz}"
        )

    b, a = butter(order, [low, high], btype="bandpass")
    return filtfilt(b, a, signal, axis=-1).astype(np.float32)


def spectral_entropy(
    signal: np.ndarray,
    sfreq_hz: float,
) -> np.ndarray:
    """Normalized spectral entropy for each channel."""
    freqs, psd = welch(
        signal,
        fs=sfreq_hz,
        nperseg=min(512, signal.shape[-1]),
        axis=-1,
    )

    valid = (freqs >= 1.0) & (freqs <= 45.0)
    psd = psd[:, valid] + 1e-12
    prob = psd / psd.sum(axis=-1, keepdims=True)

    entropy = -np.sum(prob * np.log(prob), axis=-1)
    entropy /= np.log(prob.shape[-1])

    return entropy.astype(np.float32)


def hjorth_parameters(
    signal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return Hjorth activity, mobility, and complexity per channel."""
    eps = 1e-12

    first_diff = np.diff(signal, axis=-1)
    second_diff = np.diff(first_diff, axis=-1)

    var0 = np.var(signal, axis=-1) + eps
    var1 = np.var(first_diff, axis=-1) + eps
    var2 = np.var(second_diff, axis=-1) + eps

    activity = var0
    mobility = np.sqrt(var1 / var0)
    complexity = np.sqrt(var2 / var1) / (mobility + eps)

    return (
        activity.astype(np.float32),
        mobility.astype(np.float32),
        complexity.astype(np.float32),
    )


def node_features(
    signal: np.ndarray,
    sfreq_hz: float,
) -> tuple[np.ndarray, list[str]]:
    """
    Build node features.

    Output shape:
        [n_channels, 9]

    Features:
        delta/theta/alpha/beta/gamma relative bandpower,
        spectral entropy,
        Hjorth activity/mobility/complexity.
    """
    freqs, psd = welch(
        signal,
        fs=sfreq_hz,
        nperseg=min(512, signal.shape[-1]),
        axis=-1,
    )

    total_mask = (freqs >= 1.0) & (freqs <= 45.0)
    total_power = np.trapezoid(
        psd[:, total_mask],
        freqs[total_mask],
        axis=-1,
    ) + 1e-12

    feats = []
    names = []

    for band_name, (low_hz, high_hz) in BANDS.items():
        band_mask = (freqs >= low_hz) & (freqs < high_hz)
        band_power = np.trapezoid(
            psd[:, band_mask],
            freqs[band_mask],
            axis=-1,
        )
        feats.append((band_power / total_power).astype(np.float32))
        names.append(f"rel_power_{band_name}")

    entropy = spectral_entropy(signal, sfreq_hz)
    activity, mobility, complexity = hjorth_parameters(signal)

    feats.extend([entropy, activity, mobility, complexity])
    names.extend(
        [
            "spectral_entropy",
            "hjorth_activity",
            "hjorth_mobility",
            "hjorth_complexity",
        ]
    )

    return np.stack(feats, axis=-1).astype(np.float32), names


def phase_locking_value(
    signal: np.ndarray,
    sfreq_hz: float,
    low_hz: float = 4.0,
    high_hz: float = 30.0,
) -> np.ndarray:
    """Compute pairwise phase-locking value adjacency."""
    filtered = bandpass_filter(
        signal,
        sfreq_hz,
        low_hz,
        high_hz,
    )

    phase = np.angle(hilbert(filtered, axis=-1))
    n_nodes = signal.shape[0]

    adjacency = np.eye(n_nodes, dtype=np.float32)

    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            phase_diff = phase[i] - phase[j]
            plv = np.abs(np.mean(np.exp(1j * phase_diff)))

            adjacency[i, j] = plv
            adjacency[j, i] = plv

    return adjacency


def coherence_adjacency(
    signal: np.ndarray,
    sfreq_hz: float,
    low_hz: float = 4.0,
    high_hz: float = 30.0,
) -> np.ndarray:
    """
    Compute average magnitude-squared coherence adjacency over a frequency band.

    For channels i and j, scipy.signal.coherence computes:
        |P_ij(f)|^2 / (P_ii(f) P_jj(f)).
    """
    n_nodes = signal.shape[0]
    adjacency = np.eye(n_nodes, dtype=np.float32)

    nperseg = min(512, signal.shape[-1])

    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            freqs, coh = coherence(
                signal[i],
                signal[j],
                fs=sfreq_hz,
                nperseg=nperseg,
            )

            mask = (freqs >= low_hz) & (freqs <= high_hz)

            if not np.any(mask):
                raise ValueError(
                    f"No coherence frequencies found in [{low_hz}, {high_hz}] Hz."
                )

            band_coh = coh[mask]

            # Flat, disconnected, or numerically degenerate channels can
            # yield NaN coherence values. Treat these channel pairs as
            # unsupported rather than allowing one bad pair to invalidate
            # the whole dynamic graph.
            band_coh = np.nan_to_num(
                band_coh,
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            )

            value = float(np.mean(band_coh))
            value = float(np.clip(value, 0.0, 1.0))

            adjacency[i, j] = value
            adjacency[j, i] = value

    return adjacency



def topk_sparsify(
    adjacency: np.ndarray,
    k: int = 5,
) -> np.ndarray:
    """
    Retain top-k off-diagonal neighbors per node and symmetrize.
    """
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be square.")

    n_nodes = adjacency.shape[0]
    if not 1 <= k < n_nodes:
        raise ValueError(f"k must be in [1, {n_nodes - 1}]")

    work = adjacency.copy().astype(np.float32)
    np.fill_diagonal(work, 0.0)

    sparse = np.zeros_like(work)

    for i in range(n_nodes):
        top_idx = np.argpartition(work[i], -k)[-k:]
        sparse[i, top_idx] = work[i, top_idx]

    sparse = np.maximum(sparse, sparse.T)
    np.fill_diagonal(sparse, 1.0)

    return sparse.astype(np.float32)


def build_dynamic_adjacency(
    signal: np.ndarray,
    sfreq_hz: float,
    coherence_weight: float = 0.5,
    plv_weight: float = 0.5,
    topk: int = 5,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Build dynamic functional-connectivity graph.

    A_t = alpha_coh * coherence + alpha_plv * PLV.
    """
    coherence = coherence_adjacency(signal, sfreq_hz)
    plv = phase_locking_value(signal, sfreq_hz)

    adjacency = (
        coherence_weight * coherence
        + plv_weight * plv
    )

    adjacency = np.clip(adjacency, 0.0, 1.0)
    adjacency = topk_sparsify(adjacency, k=topk)

    parts = {
        "coherence": coherence,
        "plv": plv,
    }

    return adjacency.astype(np.float32), parts
