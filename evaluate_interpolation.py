"""
Leave-one-out comparison of the HRTF interpolation methods (see dsp_engine.INTERPOLATION_MODES).

Measured directions are held out; each is predicted from the remaining measurements with the
same triangle and barycentric weights the engine uses, and compared with the real measurement:

  SD          spectral distortion, sqrt(mean_k (20 log10 |H_k| - 20 log10 |Ĥ_k|)^2), 0.2-16 kHz
  deepest dip most negative dB difference (prediction below measurement), i.e. artificial notches
  ITD error   |ITD_pred - ITD_measured| in µs, ITD from the low-frequency excess-phase delays

Two hold-out cases:
  random  4 folds of 5% random directions - dense neighbours, the typical case
  rings   whole elevation rings (-15°, 15°, 18°, 25°) - the direction sits between rings that are
          10-18° apart, like the 0°-15° gap that every ear-level source crosses

Run:  python evaluate_interpolation.py
Prints a table and saves output/hrtf_interpolation_eval.png
"""
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from dsp_engine import (MAG_FLOOR_DB, Spatializer, analyse_hrirs, direction_vector,  # noqa: E402
                        interpolate_log_magnitude, minimum_phase_filter)
from spatial_parser import create_triangles_grid, load_spatial_data  # noqa: E402

BLOCK = 512
BAND_HZ = (200.0, 16000.0)
METHODS = ("barycentric", "nearest", "db_only", "logmag")
LABELS = {"barycentric": "Mix of HRIRs (current)", "nearest": "Nearest HRIR",
          "db_only": "dB average + ITD", "logmag": "Log-magnitude + ITD (engine)"}
OUTPUT = Path(__file__).resolve().parent / "output" / "hrtf_interpolation_eval.png"


def locate(inverse_matrices, triangles, vectors, chunk=50):
    """Triangle vertices and barycentric weights for many directions at once."""
    tris, weights = [], []
    for start in range(0, len(vectors), chunk):
        w = np.einsum("nij,mj->mni", inverse_matrices, vectors[start:start + chunk])
        inside = np.all(w >= -1e-5, axis=2)
        best = np.where(inside.any(axis=1), inside.argmax(axis=1), w.min(axis=2).argmax(axis=1))
        chosen = np.clip(w[np.arange(len(best)), best], 0.0, None)
        tris.append(triangles[best])
        weights.append(chosen / chosen.sum(axis=1, keepdims=True))
    return np.concatenate(tris), np.concatenate(weights)


def predict(method, tri, w, hrirs, log_mag, delays, spectra, n_fft):
    """Predicted impulse responses (2 ears, m, taps) for held-out directions."""
    if method in ("logmag", "db_only"):
        exponent = {} if method == "logmag" else {"exponent": None}   # engine default vs pure dB
        L = interpolate_log_magnitude(w, log_mag[:, tri, :], spectra[:, tri, :], delays[:, tri], n_fft, **exponent)
        tau = np.einsum("mi,emi->em", w, delays[:, tri])
        return minimum_phase_filter(L, tau, n_fft, n_fft - BLOCK + 1)
    if method == "nearest":
        w = (w == w.max(axis=1, keepdims=True)).astype(float)
        w /= w.sum(axis=1, keepdims=True)
    # hrirs: (2, taps, positions) -> weighted sum of the 3 vertex responses
    return np.einsum("mi,etmi->emt", w, hrirs[:, :, tri])


def evaluate(held_out, train, data, hrirs, log_mag, delays, spectra, n_fft, fs):
    az, el = data["az"], data["el"]
    inverse_matrices, triangles = create_triangles_grid(az[train], el[train])
    vectors = direction_vector(az[held_out], el[held_out]).T
    tri_local, w = locate(inverse_matrices, triangles, vectors)
    tri = train[tri_local]

    freqs = np.fft.rfftfreq(n_fft, 1.0 / fs)
    band = (freqs >= BAND_HZ[0]) & (freqs <= BAND_HZ[1])
    measured = np.abs(np.fft.rfft(hrirs[:, :, held_out], n_fft, axis=1)).transpose(0, 2, 1)  # (2, m, bins)
    floor = measured.max(axis=2, keepdims=True) * 10 ** (MAG_FLOOR_DB / 20)
    itd_measured = (delays[1, held_out] - delays[0, held_out]) / fs * 1e6

    results = {}
    for method in METHODS:
        h = predict(method, tri, w, hrirs, log_mag, delays, spectra, n_fft)  # (2, m, taps)
        spectrum = np.abs(np.fft.rfft(h, n_fft, axis=2))
        diff = 20 * np.log10(np.maximum(spectrum, floor) / np.maximum(measured, floor))[:, :, band]
        tau = np.stack([analyse_hrirs(h[ear].T, n_fft, fs)[1] for ear in range(2)])
        level = measured.mean(axis=2)
        results[method] = {
            "sd": np.sqrt(np.mean(diff ** 2, axis=2)).ravel(),            # both ears pooled
            "ipsi": (level >= level[::-1]).ravel(),                       # the louder ear
            "dip": diff.min(axis=2).ravel(),
            "itd_err": np.abs((tau[1] - tau[0]) / fs * 1e6 - itd_measured),
            "spectrum": spectrum,
        }
    return results, measured, held_out


def merge(parts):
    merged = {m: {k: np.concatenate([p[0][m][k] for p in parts]) for k in ("sd", "ipsi", "dip", "itd_err")}
              for m in METHODS}
    return merged


def main():
    t0 = time.perf_counter()
    data = load_spatial_data()
    fs = data["sample_rate"]
    n_fft = Spatializer.fft_size(BLOCK, data["hrir_left"].shape[0])
    hrirs = np.stack([data["hrir_left"], data["hrir_right"]])            # (2, taps, positions)
    left, right = (analyse_hrirs(h, n_fft, fs) for h in (data["hrir_left"], data["hrir_right"]))
    log_mag, delays = np.stack([left[0], right[0]]), np.stack([left[1], right[1]])
    spectra = np.fft.rfft(hrirs, n_fft, axis=1).transpose(0, 2, 1)       # (2, positions, bins)
    positions = len(data["az"])
    everything = np.arange(positions)
    print(f"Loaded and analysed {positions} directions in {time.perf_counter() - t0:.1f} s")

    rng = np.random.default_rng(0)
    order = rng.permutation(positions)
    fold_size = int(0.05 * positions)
    random_parts = []
    for k in range(4):
        held = np.sort(order[k * fold_size:(k + 1) * fold_size])
        random_parts.append(evaluate(held, np.setdiff1d(everything, held), data, hrirs, log_mag, delays,
                                     spectra, n_fft, fs))

    ring_parts = []
    for ring in (-15, 15, 18, 25):
        held = np.where(np.round(data["el"]) == ring)[0]
        ring_parts.append(evaluate(held, np.setdiff1d(everything, held), data, hrirs, log_mag, delays,
                                   spectra, n_fft, fs))

    cases = {"random 5% hold-out": merge(random_parts), "whole-ring hold-out": merge(ring_parts)}
    print(f"\n{'case':20s} {'method':29s} {'SD median':>9s} {'mean':>6s} {'95%':>6s} {'ipsi 95%':>8s} "
          f"{'shadow 95%':>10s} {'dip median':>10s} {'ITD err median':>14s} {'95%':>6s}")
    for case, res in cases.items():
        for m in METHODS:
            r = res[m]
            ipsi = r["ipsi"].astype(bool)
            print(f"{case:20s} {LABELS[m]:29s} {np.median(r['sd']):7.2f}dB {np.mean(r['sd']):6.2f} "
                  f"{np.percentile(r['sd'], 95):6.2f} {np.percentile(r['sd'][ipsi], 95):8.2f} "
                  f"{np.percentile(r['sd'][~ipsi], 95):10.2f} {np.median(r['dip']):8.1f}dB "
                  f"{np.median(r['itd_err']):12.1f}µs {np.percentile(r['itd_err'], 95):5.1f}")
    print("SD in dB; ipsi = the louder ear, shadow = the ear on the far side of the head")

    # ----- figure -----
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    colors = {"barycentric": "#d1495b", "nearest": "#8d99ae", "db_only": "#f4a259", "logmag": "#2e86ab"}
    for ax, (case, res) in zip(axes[:2], cases.items()):
        for m in METHODS:
            sd = np.sort(res[m]["sd"])
            ax.plot(sd, np.arange(1, len(sd) + 1) / len(sd), color=colors[m], lw=2,
                    label=f"{LABELS[m]} (median {np.median(sd):.2f} dB)")
        ax.set_title(case)
        ax.set_xlabel("spectral distortion [dB]")
        ax.set_ylabel("fraction of predictions")
        ax.set_xlim(0, np.percentile(res["barycentric"]["sd"], 99) * 1.1)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)

    # Example: the ring hold-out prediction where the time-domain mix is worst relative to logmag
    best = None
    for part in ring_parts:
        results, measured, held = part
        gain = (results["barycentric"]["sd"] - results["logmag"]["sd"]).reshape(2, -1)
        ear, i = np.unravel_index(np.argmax(gain), gain.shape)
        if best is None or gain[ear, i] > best[0]:
            best = (gain[ear, i], results, measured, held, ear, i)
    _, results, measured, held, ear, i = best
    freqs = np.fft.rfftfreq(n_fft, 1.0 / fs)
    keep = (freqs >= 100) & (freqs <= 20000)
    ax = axes[2]
    ax.semilogx(freqs[keep], 20 * np.log10(measured[ear, i, keep] + 1e-12), color="black", lw=2, label="measured")
    for m in ("barycentric", "logmag"):
        ax.semilogx(freqs[keep], 20 * np.log10(results[m]["spectrum"][ear, i, keep] + 1e-12),
                    color=colors[m], lw=1.6, label=LABELS[m])
    p = held[i]
    ax.set_title(f"example: {'left' if ear == 0 else 'right'} ear, az {data['az'][p]:.0f}°, el {data['el'][p]:.0f}° (held out)")
    ax.set_xlabel("frequency [Hz]")
    ax.set_ylabel("magnitude [dB]")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.suptitle("HRTF interpolation, leave-one-out on SADIE II D2", fontweight="bold")
    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=120)
    print(f"\nSaved {OUTPUT}  ({time.perf_counter() - t0:.1f} s)")


if __name__ == "__main__":
    main()
