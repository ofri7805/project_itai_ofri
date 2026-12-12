"""
Load and inspect the SADIE II D2 HRIR SOFA file in this directory.

SOFA files are HDF5/NetCDF; this script uses h5py (no MATLAB SOFA toolbox required).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np

# Default filename in this project (works both from source and when frozen by PyInstaller).
APP_DIR = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent
)
DEFAULT_SOFA = APP_DIR / "D2_44K_16bit_256tap_FIR_SOFA.sofa"


def _decode_attr(value: Any) -> str | Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray) and value.dtype.kind in "SU":
        if value.ndim == 0:
            return str(value.item())
        return "".join(value.astype(str).tolist())
    return value


def load_sofa(path: str | Path) -> dict[str, Any]:
    """
    Read a SOFA file and return metadata plus main arrays.

    Returns
    -------
    dict with keys:
        path, attributes, sampling_rate, delay,
        source_position, receiver_position,
        ir  -- float array, shape (N, R, M): samples x ears x positions
        n, r, m  -- IR length, receivers, measurement count
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"SOFA file not found: {path}")

    with h5py.File(path, "r") as f:
        attributes = {k: _decode_attr(v) for k, v in f.attrs.items()}

        sampling_rate = float(np.asarray(f["Data.SamplingRate"][()]).reshape(-1)[0])
        delay = np.asarray(f["Data.Delay"][()])
        source_position = np.asarray(f["SourcePosition"][()], dtype=np.float64)
        receiver_position = np.asarray(f["ReceiverPosition"][()])
        ir = np.asarray(f["Data.IR"][()], dtype=np.float64)

        # This file stores (M, R, N) and (M, 3) in HDF5; SOFA uses (N, R, M) and (3, M).
        if ir.shape[0] > ir.shape[-1]:
            ir = np.transpose(ir, (2, 1, 0))
        if source_position.ndim == 2 and source_position.shape[0] > source_position.shape[1]:
            source_position = source_position.T

        n, r, m = ir.shape

    return {
        "path": path,
        "attributes": attributes,
        "sampling_rate": sampling_rate,
        "delay": delay,
        "source_position": source_position,
        "receiver_position": receiver_position,
        "ir": ir,
        "n": n,
        "r": r,
        "m": m,
    }


def print_summary(data: dict[str, Any]) -> None:
    attrs = data["attributes"]
    sp = data["source_position"]
    ir = data["ir"]

    print(f"File: {data['path']}")
    print(f"Conventions: {attrs.get('SOFAConventions', attrs.get('Conventions', '?'))}")
    print(f"Title: {attrs.get('Title', '')}")
    print(f"Database: {attrs.get('DatabaseName', '')}  Listener: {attrs.get('ListenerShortName', '')}")
    print(f"Data type: {attrs.get('DataType', '')}")
    print(f"Sampling rate: {data['sampling_rate']:.0f} Hz")
    print(f"IR shape (N, R, M): {ir.shape}  — {data['n']} taps, {data['r']} ears, {data['m']} positions")
    print(f"Source azimuth: [{sp[0].min():.1f}, {sp[0].max():.1f}] deg")
    print(f"Source elevation: [{sp[1].min():.1f}, {sp[1].max():.1f}] deg")
    if sp.shape[0] > 2:
        print(f"Source distance: [{sp[2].min():.2f}, {sp[2].max():.1f}] m")


def print_attributes(data: dict[str, Any]) -> None:
    """Print all SOFA metadata fields stored in the file header."""
    print("\n--- SOFA attributes (metadata) ---")
    for key in sorted(data["attributes"]):
        val = data["attributes"][key]
        text = str(val).replace("\n", " ")
        if len(text) > 120:
            text = text[:117] + "..."
        print(f"  {key}: {text}")


def plot_sofa(data: dict[str, Any], position_index: int = 0) -> None:
    """Show source grid + one binaural HRIR pair (requires matplotlib)."""
    import matplotlib.pyplot as plt

    sp = data["source_position"]
    fs = data["sampling_rate"]
    n = data["n"]
    t_ms = np.arange(n) / fs * 1000

    left = get_hrir(data, position_index, ear=0)
    right = get_hrir(data, position_index, ear=1)
    az, el = sp[0, position_index], sp[1, position_index]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle(
        f"{data['attributes'].get('Title', 'SOFA')} — pos #{position_index} "
        f"(az={az:.1f}°, el={el:.1f}°)"
    )

    ax = axes[0]
    ax.plot(t_ms, left, label="Left")
    ax.plot(t_ms, right, label="Right", alpha=0.85)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude")
    ax.set_title("HRIR (256 taps)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    sc = ax.scatter(sp[0], sp[1], c=sp[1], s=4, cmap="twilight", alpha=0.7)
    ax.scatter([az], [el], c="red", s=80, edgecolors="white", linewidths=1.5, zorder=5)
    ax.set_xlabel("Azimuth (deg)")
    ax.set_ylabel("Elevation (deg)")
    ax.set_title(f"All {data['m']} source directions")
    ax.set_xlim(0, 360)
    ax.set_ylim(-90, 90)
    ax.grid(True, alpha=0.3)
    plt.colorbar(sc, ax=ax, label="Elevation (deg)")

    plt.tight_layout()
    plt.show()


def get_hrir(data: dict[str, Any], position_index: int, ear: int = 0) -> np.ndarray:
    """
    Return one HRIR (length N) for measurement index `position_index` and ear `ear`.

    ear 0 = left, 1 = right (SOFA receiver order for this file).
    """
    return data["ir"][:, ear, position_index].copy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Read D2 SADIE II SOFA HRIR file.")
    parser.add_argument(
        "sofa_path",
        nargs="?",
        default=str(DEFAULT_SOFA),
        help="Path to .sofa file (default: D2_44K_16bit_256tap_FIR_SOFA.sofa in this folder)",
    )
    parser.add_argument(
        "--attrs",
        action="store_true",
        help="Print full SOFA metadata (title, comments, license, ...)",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Open plots: HRIR waveform + map of source directions",
    )
    parser.add_argument(
        "--position-index",
        type=int,
        default=0,
        metavar="M",
        help="Which measurement index to plot (0 .. 8801)",
    )
    parser.add_argument(
        "--export-index",
        type=int,
        default=None,
        metavar="M",
        help="Save one HRIR (left ear) to hrir_pos<M>.npy in the current directory",
    )
    args = parser.parse_args()

    data = load_sofa(args.sofa_path)
    print_summary(data)
    if args.attrs:
        print_attributes(data)

    if args.plot:
        plot_sofa(data, args.position_index)

    if args.export_index is not None:
        idx = args.export_index
        if idx < 0 or idx >= data["m"]:
            raise SystemExit(f"position index must be in [0, {data['m'] - 1}]")
        out = Path(f"hrir_pos{idx}.npy")
        np.save(out, get_hrir(data, idx, ear=0))
        print(f"Wrote {out} ({data['n']} samples)")

if __name__ == "__main__":
    main()
    

