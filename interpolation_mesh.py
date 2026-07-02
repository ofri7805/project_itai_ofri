"""Build the interpolation mesh for the D2 SOFA measurement grid.

Step 1 of interpolation:
1. Load all available measurement directions from the D2 SOFA file.
2. Convert azimuth/elevation pairs to Cartesian coordinates on the unit sphere.
3. Build a triangular surface mesh from those points.

This gives us the geometric structure needed before we interpolate HRIRs
between neighboring measurement positions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import ConvexHull

from read_sofa import DEFAULT_SOFA, load_sofa


@dataclass(frozen=True)
class MeasurementMesh:
    """Container for the D2 measurement grid in spherical and Cartesian form."""

    azimuth_deg: np.ndarray
    elevation_deg: np.ndarray
    xyz: np.ndarray
    faces: np.ndarray


def spherical_to_cartesian(
    azimuth_deg: np.ndarray,
    elevation_deg: np.ndarray,
    radius: float = 1.0,
) -> np.ndarray:
    """Convert azimuth/elevation angles to Cartesian coordinates on a sphere.

    Coordinate convention used here:
    - azimuth = 0 deg points forward along +Y
    - azimuth = +90 deg points left along +X
    - elevation = +90 deg points upward along +Z

    The exact axis orientation can be adjusted later if your interpolation code
    needs a different audio convention. For mesh construction, the important
    part is that nearby directions remain nearby in 3D space.
    """

    az = np.deg2rad(np.asarray(azimuth_deg, dtype=np.float64))
    el = np.deg2rad(np.asarray(elevation_deg, dtype=np.float64))

    x = radius * np.cos(el) * np.sin(az)
    y = radius * np.cos(el) * np.cos(az)
    z = radius * np.sin(el)
    return np.column_stack((x, y, z))


def load_measurement_positions(sofa_path: str | Path = DEFAULT_SOFA) -> dict[str, Any]:
    """Load the SOFA file and return azimuth/elevation arrays plus metadata."""

    data = load_sofa(sofa_path)
    source_position = np.asarray(data["source_position"], dtype=np.float64)

    if source_position.shape[0] < 2:
        raise ValueError("SOFA file does not contain azimuth/elevation positions")

    azimuth_deg = source_position[0]
    elevation_deg = source_position[1]
    xyz = spherical_to_cartesian(azimuth_deg, elevation_deg)

    return {
        "data": data,
        "azimuth_deg": azimuth_deg,
        "elevation_deg": elevation_deg,
        "xyz": xyz,
    }


def build_triangle_mesh(xyz: np.ndarray) -> np.ndarray:
    """Build a triangular surface mesh over the measurement points.

    For points sampled on a sphere, the convex hull gives a surface triangulation
    that connects the outer measurement locations. This is a good first mesh for
    interpolation because it provides the local neighborhood structure between
    directions.
    """

    points = np.asarray(xyz, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("xyz must have shape (M, 3)")
    if points.shape[0] < 4:
        raise ValueError("At least 4 points are required to build a 3D mesh")

    hull = ConvexHull(points)
    return hull.simplices.copy()


def load_d2_measurement_mesh(sofa_path: str | Path = DEFAULT_SOFA) -> MeasurementMesh:
    """Load the D2 positions, convert them to unit-sphere coordinates, and mesh them."""

    payload = load_measurement_positions(sofa_path)
    faces = build_triangle_mesh(payload["xyz"])
    return MeasurementMesh(
        azimuth_deg=payload["azimuth_deg"],
        elevation_deg=payload["elevation_deg"],
        xyz=payload["xyz"],
        faces=faces,
    )


def save_mesh_npz(mesh: MeasurementMesh, output_path: str | Path) -> Path:
    """Save the measurement mesh to a compact .npz file for later interpolation."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        azimuth_deg=mesh.azimuth_deg,
        elevation_deg=mesh.elevation_deg,
        xyz=mesh.xyz,
        faces=mesh.faces,
    )
    return output_path


def print_mesh_summary(mesh: MeasurementMesh) -> None:
    """Print a short summary of the measurement grid and its mesh."""

    print(f"Measurement points: {mesh.xyz.shape[0]}")
    print(f"Mesh triangles:     {mesh.faces.shape[0]}")
    print(
        "Azimuth range:      "
        f"[{mesh.azimuth_deg.min():.1f}, {mesh.azimuth_deg.max():.1f}] deg"
    )
    print(
        "Elevation range:    "
        f"[{mesh.elevation_deg.min():.1f}, {mesh.elevation_deg.max():.1f}] deg"
    )


def plot_mesh(mesh: MeasurementMesh) -> None:
    """Visualize the spherical measurement points and their triangle mesh."""

    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(mesh.xyz[:, 0], mesh.xyz[:, 1], mesh.xyz[:, 2], s=6, alpha=0.5)

    tris = [mesh.xyz[face] for face in mesh.faces]
    collection = Poly3DCollection(tris, alpha=0.08, edgecolor="black", facecolor="tab:blue")
    ax.add_collection3d(collection)

    ax.set_title("D2 measurement grid on the unit sphere")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_box_aspect((1, 1, 1))
    plt.tight_layout()
    plt.show()


def main() -> None:
    """Load the D2 mesh and print a summary."""

    mesh = load_d2_measurement_mesh(DEFAULT_SOFA)
    print_mesh_summary(mesh)
    save_mesh_npz(mesh, Path(__file__).resolve().parent / "d2_measurement_mesh.npz")
    plot_mesh(mesh)

if __name__ == "__main__":
    main()
