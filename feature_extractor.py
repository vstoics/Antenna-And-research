"""
HAWK-EYE — 12-D Physics-Aware RF Feature Extractor
====================================================
Extracts the 12 features from each IQ burst window:

  #   Symbol    Feature Name          Physical discriminator
  1   f_c       Peak PSD Frequency    Carrier location (2.4 vs 5.8 GHz vs noise)
  2   BW        Signal Bandwidth      3-dB BW (FHSS narrow vs OFDM wide)
  3   T_burst   Burst Duration        DJI OcuSync: 10-16 ms vs continuous Wi-Fi
  4   Δf_hop    Hop Delta             FHSS hop step (regular vs irregular)
  5   K         Kurtosis              High for drone bursts, low for AWGN
  6   S         Skewness              Amplitude asymmetry
  7   E         Spectral Entropy      Low for drone (structured), high for OFDM
  8   V         Variance              Overall amplitude variance
  9   f_d       Doppler Shift         Non-zero for moving drone
  10  CSD       CSD Peak              Cyclostationary peak for FHSS detection
  11  PAPR      Envelope PAPR         High for OFDM, moderate for FHSS
  12  SNR       SNR Estimate          Per-burst reliability weight

Gopika N + Vedha Shree R — Sri Sairam Engineering College
"""

import numpy as np
from scipy import signal as sp_signal
from scipy.stats import kurtosis, skew
from signal_generator import FS, N_SAMPLES, generate_dataset


# ──────────────────────────────────────────────────────────────────────────────
# Individual feature functions
# ──────────────────────────────────────────────────────────────────────────────

def feat_peak_psd_freq(iq: np.ndarray) -> float:
    """F1 — Peak PSD frequency (normalised, 0-1 of Nyquist)."""
    freqs, psd = sp_signal.welch(iq, fs=FS, nperseg=512, return_onesided=False)
    idx = np.argmax(np.abs(psd))
    return float(freqs[idx] / (FS / 2))            # normalised


def feat_bandwidth(iq: np.ndarray) -> float:
    """F2 — 3-dB bandwidth (fraction of sample rate)."""
    freqs, psd = sp_signal.welch(iq, fs=FS, nperseg=512, return_onesided=False)
    psd_mag    = np.abs(psd)
    peak       = np.max(psd_mag)
    mask       = psd_mag >= peak / 2
    bw_hz      = np.sum(mask) * (FS / len(freqs))
    return float(bw_hz / FS)                        # normalised


def feat_burst_duration(iq: np.ndarray, threshold_frac: float = 0.1) -> float:
    """F3 — Fraction of window above power threshold (burst duty cycle)."""
    power      = np.abs(iq) ** 2
    threshold  = threshold_frac * np.max(power)
    return float(np.mean(power > threshold))


def feat_hop_delta(iq: np.ndarray, hop_len: int = 2000) -> float:
    """F4 — Mean absolute frequency hop step across hop intervals."""
    n_hops = N_SAMPLES // hop_len
    freqs  = []
    for h in range(n_hops):
        chunk = iq[h * hop_len:(h + 1) * hop_len]
        spec  = np.abs(np.fft.fft(chunk))
        peak  = np.argmax(spec[:len(spec)//2])
        freqs.append(peak)
    if len(freqs) < 2:
        return 0.0
    deltas = np.abs(np.diff(freqs))
    return float(np.mean(deltas) / (N_SAMPLES // 2))  # normalised


def feat_kurtosis(iq: np.ndarray) -> float:
    """F5 — Excess kurtosis of amplitude envelope."""
    envelope = np.abs(iq)
    return float(kurtosis(envelope, fisher=True))


def feat_skewness(iq: np.ndarray) -> float:
    """F6 — Skewness of amplitude envelope."""
    envelope = np.abs(iq)
    return float(skew(envelope))


def feat_spectral_entropy(iq: np.ndarray) -> float:
    """F7 — Normalised spectral entropy (Shannon)."""
    _, psd = sp_signal.welch(iq, fs=FS, nperseg=256, return_onesided=False)
    psd_norm = np.abs(psd) / (np.sum(np.abs(psd)) + 1e-12)
    entropy  = -np.sum(psd_norm * np.log2(psd_norm + 1e-12))
    return float(entropy / np.log2(len(psd_norm)))   # normalised 0-1


def feat_variance(iq: np.ndarray) -> float:
    """F8 — Variance of amplitude envelope."""
    return float(np.var(np.abs(iq)))


def feat_doppler(iq: np.ndarray) -> float:
    """
    F9 — Doppler shift estimate (Hz, normalised by FS/2).
    Uses instantaneous frequency from Hilbert phase derivative.
    """
    analytic   = sp_signal.hilbert(np.real(iq))
    inst_phase = np.unwrap(np.angle(analytic))
    inst_freq  = np.diff(inst_phase) / (2 * np.pi) * FS
    doppler    = float(np.median(inst_freq))
    return doppler / (FS / 2)                        # normalised


def feat_csd_peak(iq: np.ndarray, alpha: float = 1 / 0.012) -> float:
    """
    F10 — Cyclostationary Spectral Density peak.
    Detects FHSS periodicity at cycle frequency alpha = 1/T_hop.
    Uses a simplified CAF estimate via conjugate product spectrum.
    """
    shifted = iq * np.conj(np.roll(iq, int(FS / alpha + 0.5)))
    caf     = np.abs(np.fft.fft(shifted))
    return float(np.max(caf) / (np.mean(caf) + 1e-12))  # peak-to-mean ratio


def feat_papr(iq: np.ndarray) -> float:
    """F11 — Peak-to-Average Power Ratio (dB)."""
    power = np.abs(iq) ** 2
    papr  = np.max(power) / (np.mean(power) + 1e-12)
    return float(10 * np.log10(papr + 1e-9))


def feat_snr_estimate(iq: np.ndarray) -> float:
    """
    F12 — SNR estimate (dB).
    Uses minimum statistics method: noise floor = bottom 20% of PSD.
    """
    _, psd     = sp_signal.welch(iq, fs=FS, nperseg=256, return_onesided=False)
    psd_mag    = np.abs(psd)
    noise_floor = np.percentile(psd_mag, 20)
    signal_pwr  = np.mean(psd_mag)
    snr         = 10 * np.log10((signal_pwr - noise_floor) / (noise_floor + 1e-12) + 1e-9)
    return float(np.clip(snr, -30, 40))


# ──────────────────────────────────────────────────────────────────────────────
# Feature pipeline — extract all 12 from one IQ burst
# ──────────────────────────────────────────────────────────────────────────────

FEATURE_NAMES = [
    "Peak PSD Freq (norm)",
    "Bandwidth (norm)",
    "Burst Duty Cycle",
    "Hop Delta (norm)",
    "Kurtosis",
    "Skewness",
    "Spectral Entropy",
    "Amplitude Variance",
    "Doppler Shift (norm)",
    "CSD Peak Ratio",
    "PAPR (dB)",
    "SNR Estimate (dB)",
]

EXTRACTORS = [
    feat_peak_psd_freq,
    feat_bandwidth,
    feat_burst_duration,
    feat_hop_delta,
    feat_kurtosis,
    feat_skewness,
    feat_spectral_entropy,
    feat_variance,
    feat_doppler,
    feat_csd_peak,
    feat_papr,
    feat_snr_estimate,
]


def extract_features(iq: np.ndarray) -> np.ndarray:
    """Extract 12-D feature vector from a single IQ burst window."""
    return np.array([fn(iq) for fn in EXTRACTORS], dtype=np.float32)


def extract_dataset_features(X_iq: np.ndarray,
                              verbose: bool = True) -> np.ndarray:
    """Extract features from the full dataset. Returns shape (N, 12)."""
    N = len(X_iq)
    X_feat = np.zeros((N, 12), dtype=np.float32)
    for i, iq in enumerate(X_iq):
        X_feat[i] = extract_features(iq)
        if verbose and (i + 1) % 200 == 0:
            print(f"  Feature extraction: {i+1}/{N}")
    return X_feat


# ──────────────────────────────────────────────────────────────────────────────
# Main — quick sanity check
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating small dataset (30 samples per class)...")
    X_iq, y = generate_dataset(n_per_class=30)

    print("Extracting 12-D features...")
    X_feat = extract_dataset_features(X_iq, verbose=False)

    print(f"\nFeature matrix shape : {X_feat.shape}")
    print(f"\n{'#':>3}  {'Feature Name':<28}  {'Drone mean':>12}  {'Wi-Fi mean':>12}  {'Noise mean':>12}")
    print("-" * 75)
    for i, name in enumerate(FEATURE_NAMES):
        vals = [X_feat[y == c, i].mean() for c in range(3)]
        print(f"{i+1:>3}  {name:<28}  {vals[0]:>12.4f}  {vals[1]:>12.4f}  {vals[2]:>12.4f}")
