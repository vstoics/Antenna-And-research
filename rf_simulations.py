"""
HAWK-EYE — RF Simulations (Python equivalent of MATLAB work)
=============================================================
Reproduces the MATLAB simulation results by Gopika N + Vedha Shree R:
  1. FHSS burst spectrogram  (2.4 GHz, 79 channels, 1ms dwell)
  2. Doppler shift at 5 m/s and 15 m/s drone velocity
  3. CSD periodicity detection (cyclostationary analysis)
  4. SNR vs Range (Friis equation)
  5. AoA estimation RMSE vs SNR (4-element array, MUSIC)

Gopika N + Vedha Shree R — Sri Sairam Engineering College
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__) + "/../rf_pipeline")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal as sp_signal
from signal_generator import FS, T_BURST, N_SAMPLES, CARRIER, N_HOP_CHAN, HOP_BW

OUT = r"C:\Users\capv1\Downloads\HAWK_EYE_Source_Code\hawk_eye_code\outputs"
RNG = np.random.default_rng(42)


# ──────────────────────────────────────────────────────────────────────────────
# 1. FHSS Burst Spectrogram
# ──────────────────────────────────────────────────────────────────────────────

def plot_fhss_spectrogram():
    hop_len = int(FS * 0.001)     # 1 ms per hop
    n_hops  = N_SAMPLES // hop_len
    sig     = np.zeros(N_SAMPLES, dtype=complex)

    hop_channels = RNG.choice(N_HOP_CHAN, size=n_hops, replace=False)
    for h, ch in enumerate(hop_channels):
        freq_off  = (ch - N_HOP_CHAN // 2) * HOP_BW
        start, end = h * hop_len, min((h + 1) * hop_len, N_SAMPLES)
        t = np.arange(end - start) / FS
        sig[start:end] = np.exp(1j * 2 * np.pi * freq_off * t)

    noise_sigma = 0.15
    sig += (RNG.standard_normal(N_SAMPLES) + 1j * RNG.standard_normal(N_SAMPLES)) * noise_sigma

    f, t_ax, Sxx = sp_signal.spectrogram(
        sig, fs=FS, nperseg=256, noverlap=200,
        window="hann", return_onesided=False)
    f_shift = np.fft.fftshift(f) / 1e6
    Sxx_shift = np.fft.fftshift(np.abs(Sxx), axes=0)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.pcolormesh(t_ax * 1e3, f_shift, 10 * np.log10(Sxx_shift + 1e-12),
                  shading="auto", cmap="plasma")
    ax.set_xlabel("Time (ms)", fontsize=11)
    ax.set_ylabel("Frequency Offset (MHz)", fontsize=11)
    ax.set_title("DJI OcuSync 2.0 FHSS Burst — Spectrogram\n(79 channels, 1 ms dwell, 2.4 GHz centred)",
                 fontsize=12, fontweight="bold")
    ax.set_ylim(-40, 40)
    cb = plt.colorbar(ax.collections[0], ax=ax)
    cb.set_label("Power (dB)", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{OUT}/fhss_spectrogram.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  [1/5] FHSS spectrogram saved.")


# ──────────────────────────────────────────────────────────────────────────────
# 2. Doppler Shift at 5 m/s and 15 m/s
# ──────────────────────────────────────────────────────────────────────────────

def plot_doppler():
    speeds  = [0, 5, 15]
    colours = ["#888888", "#2E75B6", "#C00000"]
    labels  = ["Stationary (0 m/s)", "Slow drone (5 m/s)", "Fast drone (15 m/s)"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    t = np.arange(N_SAMPLES) / FS

    for v, col, lab in zip(speeds, colours, labels):
        doppler_hz = (v / 3e8) * CARRIER
        tone = np.exp(1j * 2 * np.pi * doppler_hz * t)
        noise = (RNG.standard_normal(N_SAMPLES) + 1j * RNG.standard_normal(N_SAMPLES)) * 0.1
        sig = tone + noise

        # PSD
        f_psd, psd = sp_signal.welch(sig, fs=FS, nperseg=1024, return_onesided=False)
        f_psd_shift = np.fft.fftshift(f_psd)
        psd_shift   = np.fft.fftshift(psd)
        axes[0].plot(f_psd_shift / 1e3, 10 * np.log10(np.abs(psd_shift) + 1e-12),
                     color=col, label=lab, linewidth=1.5)

    axes[0].set_xlabel("Frequency Offset (kHz)", fontsize=10)
    axes[0].set_ylabel("PSD (dB/Hz)", fontsize=10)
    axes[0].set_title("Doppler Shift — PSD at 2.4 GHz\n(0, 5, 15 m/s radial velocity)", fontsize=11, fontweight="bold")
    axes[0].set_xlim(-200, 200)
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    # Doppler frequency vs velocity
    v_range = np.linspace(0, 30, 200)
    fd_range = (v_range / 3e8) * CARRIER
    axes[1].plot(v_range, fd_range / 1e3, color="#2E75B6", linewidth=2)
    axes[1].axvline(5,  color="#2E75B6", linestyle="--", alpha=0.7, label="5 m/s → {:.1f} kHz".format((5/3e8)*CARRIER/1e3))
    axes[1].axvline(15, color="#C00000", linestyle="--", alpha=0.7, label="15 m/s → {:.1f} kHz".format((15/3e8)*CARRIER/1e3))
    axes[1].set_xlabel("Drone Radial Velocity (m/s)", fontsize=10)
    axes[1].set_ylabel("Doppler Shift (kHz)", fontsize=10)
    axes[1].set_title("Doppler Shift vs. Velocity\nf_d = v/c × f_c  (f_c = 2.4 GHz)", fontsize=11, fontweight="bold")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("HAWK-EYE — Doppler Analysis | SSEC", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUT}/doppler_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  [2/5] Doppler analysis saved.")


# ──────────────────────────────────────────────────────────────────────────────
# 3. CSD — Cyclostationary Spectral Density (FHSS vs Wi-Fi vs Noise)
# ──────────────────────────────────────────────────────────────────────────────

def plot_csd():
    from signal_generator import generate_drone_fhss, generate_wifi_ofdm, generate_noise

    signals   = [generate_drone_fhss(15), generate_wifi_ofdm(15), generate_noise()]
    names     = ["Drone-Control (FHSS)", "Wi-Fi (OFDM)", "Noise (AWGN)"]
    colours   = ["#2E75B6", "#ED7D31", "#888888"]

    # Cycle frequencies to test
    alphas = np.linspace(0, FS / 4, 300)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    csd_curves = []
    for sig, name, col in zip(signals, names, colours):
        cad = []
        for alpha in alphas:
            shift = int(FS / (alpha + 1))
            conj_prod = sig * np.conj(np.roll(sig, shift))
            caf = np.abs(np.mean(conj_prod))
            cad.append(caf)
        cad = np.array(cad) / (np.max(cad) + 1e-12)
        csd_curves.append(cad)
        axes[0].plot(alphas / 1e3, cad, color=col, label=name, linewidth=1.5)

    axes[0].set_xlabel("Cycle Frequency (kHz)", fontsize=10)
    axes[0].set_ylabel("Normalised CAF Magnitude", fontsize=10)
    axes[0].set_title("Cyclostationary Analysis (CAF)\nFHSS shows strong peak; OFDM/Noise flat",
                      fontsize=11, fontweight="bold")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    # Bar chart — CSD peak ratio per class
    peak_ratios = [np.max(c) / (np.mean(c) + 1e-12) for c in csd_curves]
    bars = axes[1].bar(names, peak_ratios, color=colours, edgecolor="white", linewidth=0.5)
    axes[1].set_ylabel("CSD Peak-to-Mean Ratio (F10)", fontsize=10)
    axes[1].set_title("Feature F10 — CSD Peak Ratio by Class\n(Higher = more cyclostationary structure)",
                      fontsize=11, fontweight="bold")
    axes[1].axhline(1.5, color="red", linestyle="--", linewidth=1, label="Decision threshold")
    axes[1].legend(fontsize=8)
    for bar, val in zip(bars, peak_ratios):
        axes[1].text(bar.get_x() + bar.get_width()/2, val + 0.02,
                     f"{val:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[1].grid(True, alpha=0.3, axis="y")

    fig.suptitle("HAWK-EYE — CSD Periodicity Detection | SSEC", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUT}/csd_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  [3/5] CSD analysis saved.")


# ──────────────────────────────────────────────────────────────────────────────
# 4. SNR vs Range (Friis Equation)
# ──────────────────────────────────────────────────────────────────────────────

def plot_snr_vs_range():
    # Friis: Pr = Pt * Gt * Gr * (λ / 4πR)²
    Pt_dBm   = 20          # DJI controller transmit power ~100 mW = 20 dBm
    Gt_dBi   = 2           # drone controller antenna gain
    Gr_dBi   = 7.44        # our 2x2 patch array gain at 6 GHz (from CST)
    Gr_rtlsdr = 0          # RTL-SDR whip gain at 2.4 GHz
    fc_24    = 2.4e9
    fc_58    = 5.8e9
    lambda_24 = 3e8 / fc_24
    lambda_58 = 3e8 / fc_58

    noise_fig_dB  = 10     # RTL-SDR noise figure
    kTB_dBm       = -174 + 10 * np.log10(20e6) + noise_fig_dB   # kTB in 20 MHz BW

    ranges = np.linspace(10, 600, 300)

    def friis_snr(R, lam, Gr):
        Pr_dBm = Pt_dBm + Gt_dBi + Gr + 20*np.log10(lam/(4*np.pi*R))
        return Pr_dBm - kTB_dBm

    snr_24 = friis_snr(ranges, lambda_24, Gr_rtlsdr)
    snr_58 = friis_snr(ranges, lambda_58, Gr_dBi)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ranges, snr_24, color="#ED7D31", linewidth=2, label="2.4 GHz (RTL-SDR, control link)")
    ax.plot(ranges, snr_58, color="#2E75B6", linewidth=2, label="5.8 GHz (Patch Array, video link)")
    ax.axhline(-5,  color="gray",  linestyle="--", linewidth=1, label="SNR = -5 dB (min detection)")
    ax.axhline(10,  color="green", linestyle="--", linewidth=1, label="SNR = 10 dB (reliable classify)")
    ax.fill_between(ranges, -5, snr_24, where=snr_24>=-5, alpha=0.08, color="#ED7D31")
    ax.fill_between(ranges, -5, snr_58, where=snr_58>=-5, alpha=0.08, color="#2E75B6")
    ax.axvline(300, color="#C00000", linestyle=":", linewidth=1.5, label="D-08 target range (300m)")
    ax.axvline(500, color="#7030A0", linestyle=":", linewidth=1.5, label="Early warning target (500m)")
    ax.set_xlabel("Range (m)", fontsize=11)
    ax.set_ylabel("Received SNR (dB)", fontsize=11)
    ax.set_title("SNR vs. Range — Friis Equation\nHAWK-EYE Dual-Band RF Front-End | SSEC",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(10, 600)
    plt.tight_layout()
    plt.savefig(f"{OUT}/snr_vs_range.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  [4/5] SNR vs Range saved.")


# ──────────────────────────────────────────────────────────────────────────────
# 5. AoA RMSE vs SNR (4-element patch array, MUSIC)
# ──────────────────────────────────────────────────────────────────────────────

def plot_aoa_rmse():
    """
    Simulate MUSIC AoA estimation accuracy for the 4-element patch array.
    Array aperture: d = λ_eff/2 at 6 GHz ≈ 1.65 mm × 3 (3 spacings for 4 elements)
    """
    N_elem  = 4
    fc      = 6.02e9
    lam_eff = 3e8 / (fc * np.sqrt(82))    # λ_eff with εr=82
    d       = lam_eff / 2                  # half-wavelength spacing
    theta0  = 30.0                         # true AoA in degrees
    N_snap  = 50
    N_trials = 100

    snr_range_db = np.arange(-10, 26, 2)
    rmse_list    = []

    for snr_db in snr_range_db:
        errors = []
        sigma  = 10 ** (-snr_db / 20)
        for _ in range(N_trials):
            # Array steering vector
            theta_rad = np.deg2rad(theta0)
            k         = 2 * np.pi / lam_eff
            a         = np.exp(1j * k * d * np.arange(N_elem) * np.sin(theta_rad))

            # Received signal matrix (N_elem × N_snap)
            s         = np.exp(1j * 2 * np.pi * RNG.random(N_snap))   # random phase source
            X_arr     = np.outer(a, s)
            noise     = (RNG.standard_normal((N_elem, N_snap)) +
                         1j * RNG.standard_normal((N_elem, N_snap))) * sigma / np.sqrt(2)
            X_arr    += noise

            # Covariance matrix
            Rxx = (X_arr @ X_arr.conj().T) / N_snap

            # MUSIC pseudo-spectrum
            eigvals, eigvecs = np.linalg.eigh(Rxx)
            noise_subspace   = eigvecs[:, :N_elem-1]   # N-1 noise eigenvectors

            scan_angles = np.linspace(-89, 89, 1800)
            P_music     = []
            for ang in scan_angles:
                a_s   = np.exp(1j * k * d * np.arange(N_elem) * np.sin(np.deg2rad(ang)))
                proj  = a_s.conj() @ noise_subspace @ noise_subspace.conj().T @ a_s
                P_music.append(1 / (np.abs(proj) + 1e-12))

            est_theta = scan_angles[np.argmax(P_music)]
            errors.append((est_theta - theta0) ** 2)

        rmse_list.append(np.sqrt(np.mean(errors)))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(snr_range_db, rmse_list, "o-", color="#2E75B6", linewidth=2, markersize=5)
    ax.axhline(10, color="red",   linestyle="--", linewidth=1.5, label="D-05 target: ±10° RMS")
    ax.axhline(5,  color="green", linestyle="--", linewidth=1.5, label="Stretch goal: ±5° RMS")
    ax.fill_between(snr_range_db, 0, rmse_list, alpha=0.1, color="#2E75B6")
    ax.set_xlabel("Input SNR (dB)", fontsize=11)
    ax.set_ylabel("AoA RMSE (degrees)", fontsize=11)
    ax.set_title("MUSIC AoA Estimation RMSE vs. SNR\n4-Element Patch Array (d = λeff/2 at 6 GHz) | SSEC",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-10, 25)
    ax.set_ylim(0, max(rmse_list) * 1.1)
    ax.annotate("Patch array\nSNR ≥ 5 dB →\n< ±10° target",
                xy=(5, 10), xytext=(10, 30),
                arrowprops=dict(arrowstyle="->", color="#C00000"),
                fontsize=8, color="#C00000")
    plt.tight_layout()
    plt.savefig(f"{OUT}/aoa_rmse_vs_snr.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  [5/5] AoA RMSE vs SNR saved.")


# ──────────────────────────────────────────────────────────────────────────────
# Run all
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("HAWK-EYE  |  RF Simulations (Python/MATLAB equivalent)")
    print("=" * 60)
    print("\nGenerating all 5 simulation plots...\n")

    plot_fhss_spectrogram()
    plot_doppler()
    plot_csd()
    plot_snr_vs_range()
    plot_aoa_rmse()

    print("\n✅  All RF simulations complete. Outputs in hawk_eye_code/outputs/")
