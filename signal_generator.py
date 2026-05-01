"""
HAWK-EYE — RF Signal Generator
================================
Generates synthetic IQ samples for 3 signal classes:
  Class 0 → Drone-Control  (2.4 GHz FHSS burst pattern)
  Class 1 → Wi-Fi          (OFDM continuous)
  Class 2 → Noise          (AWGN)

Output: numpy arrays of complex IQ samples per burst window.
Gopika N + Vedha Shree R — Sri Sairam Engineering College
"""

import numpy as np


FS          = 2e6          # sample rate  2 MSPS  (RTL-SDR typical)
T_BURST     = 0.012        # 12 ms burst window
N_SAMPLES   = int(FS * T_BURST)   # samples per window = 24 000
CARRIER     = 2.4e9        # centre frequency (Hz)
N_HOP_CHAN  = 79           # FHSS channels (Bluetooth / DJI OcuSync)
HOP_BW      = 1e6          # 1 MHz per hop channel
RNG         = np.random.default_rng(42)


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _awgn(n_samples: int, snr_db: float) -> np.ndarray:
    """Return complex AWGN with given SNR (signal power = 1)."""
    sigma = 10 ** (-snr_db / 20)
    return (RNG.standard_normal(n_samples) + 1j * RNG.standard_normal(n_samples)) * sigma / np.sqrt(2)


def _tone(freq_offset: float, n_samples: int, amplitude: float = 1.0) -> np.ndarray:
    t = np.arange(n_samples) / FS
    return amplitude * np.exp(1j * 2 * np.pi * freq_offset * t)


# ──────────────────────────────────────────────────────────────────────────────
# Class 0 — Drone Control (FHSS)
# ──────────────────────────────────────────────────────────────────────────────

def generate_drone_fhss(snr_db: float = 15.0, drone_velocity_mps: float = 5.0) -> np.ndarray:
    """
    Simulate DJI OcuSync 2.0 FHSS burst:
    - Frequency hops every ~1 ms across 79 channels
    - Doppler shift from drone radial velocity
    - Burst duration = T_BURST
    """
    hop_interval  = int(FS * 0.001)      # 1 ms per hop
    n_hops        = N_SAMPLES // hop_interval
    signal        = np.zeros(N_SAMPLES, dtype=complex)

    doppler_hz = (drone_velocity_mps / 3e8) * CARRIER   # Δf = v/c * fc

    for h in range(n_hops):
        chan_idx  = RNG.integers(0, N_HOP_CHAN)
        freq_off  = (chan_idx - N_HOP_CHAN // 2) * HOP_BW + doppler_hz
        start     = h * hop_interval
        end       = min(start + hop_interval, N_SAMPLES)
        n         = end - start
        signal[start:end] = _tone(freq_off, n)

    return signal + _awgn(N_SAMPLES, snr_db)


# ──────────────────────────────────────────────────────────────────────────────
# Class 1 — Wi-Fi (OFDM)
# ──────────────────────────────────────────────────────────────────────────────

def generate_wifi_ofdm(snr_db: float = 15.0, n_subcarriers: int = 64) -> np.ndarray:
    """
    802.11n OFDM: 64 subcarriers, 20 MHz BW.
    Random QPSK symbols on each subcarrier → IFFT → cyclic prefix.
    """
    symbols = RNG.choice([-1-1j, -1+1j, 1-1j, 1+1j], size=n_subcarriers)
    ofdm_sym = np.fft.ifft(symbols) * np.sqrt(n_subcarriers)

    cp_len   = n_subcarriers // 4
    ofdm_cp  = np.concatenate([ofdm_sym[-cp_len:], ofdm_sym])

    repeats  = N_SAMPLES // len(ofdm_cp) + 1
    signal   = np.tile(ofdm_cp, repeats)[:N_SAMPLES]
    signal   = signal / (np.max(np.abs(signal)) + 1e-9)

    return signal + _awgn(N_SAMPLES, snr_db)


# ──────────────────────────────────────────────────────────────────────────────
# Class 2 — Noise only
# ──────────────────────────────────────────────────────────────────────────────

def generate_noise() -> np.ndarray:
    return _awgn(N_SAMPLES, snr_db=0)


# ──────────────────────────────────────────────────────────────────────────────
# Dataset factory
# ──────────────────────────────────────────────────────────────────────────────

CLASS_NAMES = ["Drone-Control (FHSS)", "Wi-Fi (OFDM)", "Noise"]

def generate_dataset(n_per_class: int = 500,
                     snr_range_db: tuple = (-5, 25)) -> tuple:
    """
    Returns (X_iq, y) where X_iq shape = (N, N_SAMPLES) complex,
    y ∈ {0,1,2}.
    """
    X, y = [], []
    generators = [generate_drone_fhss, generate_wifi_ofdm, generate_noise]

    for cls, gen in enumerate(generators):
        for _ in range(n_per_class):
            snr = float(RNG.uniform(*snr_range_db))
            if cls == 2:
                sig = gen()
            else:
                sig = gen(snr_db=snr)
            X.append(sig)
            y.append(cls)

    return np.array(X), np.array(y)


if __name__ == "__main__":
    X, y = generate_dataset(n_per_class=10)
    print(f"Dataset shape : {X.shape}  (complex IQ)")
    print(f"Labels        : {np.bincount(y)}  [Drone | WiFi | Noise]")
    print(f"Samples/window: {N_SAMPLES}  @ {FS/1e6:.1f} MSPS")
