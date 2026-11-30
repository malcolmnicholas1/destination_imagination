#!/usr/bin/env python3
"""
Parametric 3D CAD Generator for the Destination Imagination Collector Trolley.

Generates 9 strictly watertight, 2-manifold binary STL files (in mm) ready for
direct import into Tinkercad and FDM 3D printing, plus automated mechanical
clearance verification and multi-angle 3D assembly preview renders.

Parts generated in cad/stl/:
  1. flatbed_with_rack.stl    (print 1x) - 150x100x5 mm deck + 3 mm raised lips + integrated Module 2.0 rack
  2. collector_box.stl        (print 3x) - 45.2x93.2x50 mm open-top sorting bin
  3. axle_mount.stl           (print 2x) - Single-piece twin-fork axle carrier (glues to flatbed underside)
  4. axle_rod.stl             (print 2x) - 5.0 mm dia x 90 mm axle rod (flat-bottomed for horizontal printing)
  5. wheel.stl                (print 4x) - 15 mm tread / 19 mm inner-flange train-style wheel
  6. pinion_gear.stl          (print 1x) - 16-tooth Module 2.0 involute pinion for 28BYJ-48 double-flat shaft
  7. rail_section_left.stl    (print 1x) - 150x100 mm left rail half with male dovetails & left end-stop
  8. rail_section_right.stl   (print 1x) - 150x100 mm right rail half with female dovetails & right end-stop
  9. motor_mount_28byj48.stl  (print 1x) - Vertical 28BYJ-48 cradle bridging both rail sections at X=150 mm
"""

from __future__ import annotations

import json
import math
import os
import struct
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import shapely
from shapely.geometry import MultiPolygon, Polygon, box as sbox
from shapely.ops import polygonize, unary_union


# =============================================================================
# 1. PARAMETRIC DIMENSIONS (all units in millimeters)
# =============================================================================

# --- Flatbed & Box Bays ---
FLATBED_LEN_X = 150.0          # Along direction of travel (left-right)
FLATBED_WID_Y = 100.0          # Across the rails
FLATBED_THICK_Z = 5.0          # Requested 5 mm thick flatbed base
LIP_WALL_THICK = 3.0           # Requested 2-3 mm thick raised edges (gives exact 46x94 mm bays)
LIP_HEIGHT = 6.0               # Height of raised outer lip & internal dividers above flatbed
NUM_BAYS = 3
BAY_LEN_X = (FLATBED_LEN_X - (NUM_BAYS + 1) * LIP_WALL_THICK) / NUM_BAYS  # 46.0 mm
BAY_WID_Y = FLATBED_WID_Y - 2.0 * LIP_WALL_THICK                          # 94.0 mm

# --- Open-Top Collector Boxes ---
BOX_CLEARANCE_PER_SIDE = 0.4   # Drop-in clearance per side inside flatbed bay
BOX_OUTER_X = BAY_LEN_X - 2.0 * BOX_CLEARANCE_PER_SIDE  # 45.2 mm
BOX_OUTER_Y = BAY_WID_Y - 2.0 * BOX_CLEARANCE_PER_SIDE  # 93.2 mm
BOX_HEIGHT_Z = 50.0            # Requested ~5 cm tall
BOX_WALL_THICK = 2.0
BOX_FLOOR_THICK = 2.0

# --- Rack & Pinion (Module 2.0 mm, 20 deg pressure angle) ---
GEAR_MODULE = 2.0
PRESSURE_ANGLE_DEG = 20.0
PRESSURE_ANGLE_RAD = math.radians(PRESSURE_ANGLE_DEG)
GEAR_PITCH = math.pi * GEAR_MODULE          # 6.283185 mm
GEAR_ADDENDUM = 1.0 * GEAR_MODULE           # 2.0 mm
GEAR_DEDENDUM = 1.25 * GEAR_MODULE          # 2.5 mm

RACK_BACKING_Y = 4.0                        # Solid flange outside Y=100 mm before tooth roots
RACK_ROOT_Y = FLATBED_WID_Y + RACK_BACKING_Y             # 104.0 mm
RACK_PITCH_Y = RACK_ROOT_Y + GEAR_DEDENDUM               # 106.5 mm
RACK_TIP_Y = RACK_PITCH_Y + GEAR_ADDENDUM                # 108.5 mm
RACK_NUM_TEETH = 23                                      # Centered along 150 mm flatbed
RACK_BACKLASH = 0.15                                     # Tooth thinning for FDM printability

PINION_TEETH = 16
PINION_PITCH_R = GEAR_MODULE * PINION_TEETH / 2.0        # 16.0 mm
PINION_OUTER_R = PINION_PITCH_R + GEAR_ADDENDUM          # 18.0 mm
PINION_ROOT_R = PINION_PITCH_R - GEAR_DEDENDUM           # 13.5 mm
PINION_BASE_R = PINION_PITCH_R * math.cos(PRESSURE_ANGLE_RAD)
PINION_BACKLASH = 0.25                                   # Additional pinion tooth thinning
PINION_RADIAL_CLEARANCE = 0.25                           # Center distance extra clearance
PINION_CENTER_Y = RACK_PITCH_Y + PINION_PITCH_R + PINION_RADIAL_CLEARANCE  # 122.75 mm
PINION_FACE_THICK = 6.0                                  # Toothed face height
PINION_COLLAR_THICK = 2.0                                # Lower hub collar height
PINION_COLLAR_DIA = 16.0

# --- 28BYJ-48 Stepper Motor Dimensions ---
SHAFT_BORE_DIA = 5.30          # Nominal 5.0 mm shaft -> 5.30 mm FDM press-fit bore
SHAFT_BORE_FLATS = 3.25        # Nominal 3.0 mm across flats -> 3.25 mm FDM press-fit
MOTOR_BODY_DIA = 28.0
MOTOR_POCKET_DIA = 28.8        # 0.4 mm radial clearance for easy drop-in
MOTOR_BODY_HEIGHT = 19.0       # Motor cylinder height
MOTOR_SHAFT_OFFSET = 8.0       # Shaft offset from motor cylinder center
MOTOR_CENTER_Y = PINION_CENTER_Y + MOTOR_SHAFT_OFFSET    # 130.75 mm
MOTOR_EAR_SPACING = 35.0       # Center-to-center M3/M4 ear holes
MOTOR_SCREW_HOLE_DIA = 3.3     # Self-tapping M3 hole in PLA/PETG
MOTOR_WIRE_SLOT_W = 17.0       # Rear cutout for the blue plastic wire housing

# --- Rails, Wheels, Axles & Vertical Z-Stack ---
RAIL_SECTION_LEN = 150.0       # Each interlocking rail half (300 mm total)
RAIL_TOTAL_LEN = 2.0 * RAIL_SECTION_LEN  # 300.0 mm
RAIL_BASE_WID_Y = 100.0
RAIL_BASE_THICK_Z = 3.0        # Z = 0.0 -> 3.0 mm
RAIL_WIDTH_Y = 5.0
RAIL_HEIGHT_Z = 4.0            # Z = 3.0 -> 7.0 mm
RAIL_TOP_Z = RAIL_BASE_THICK_Z + RAIL_HEIGHT_Z           # 7.0 mm
RAIL_Y1 = 18.0                 # Center of Rail 1 (64 mm gauge)
RAIL_Y2 = 82.0                 # Center of Rail 2
RAIL_BUMPER_LEN = 4.0
RAIL_BUMPER_TOP_Z = 14.0

WHEEL_TREAD_DIA = 15.0
WHEEL_TREAD_R = WHEEL_TREAD_DIA / 2.0                    # 7.5 mm
WHEEL_FLANGE_DIA = 19.0
WHEEL_FLANGE_R = WHEEL_FLANGE_DIA / 2.0                  # 9.5 mm
WHEEL_TREAD_W = 6.0
WHEEL_FLANGE_W = 2.0
WHEEL_TOTAL_W = WHEEL_TREAD_W + WHEEL_FLANGE_W           # 8.0 mm
WHEEL_BORE_DIA = 5.6           # Free-spinning clearance on 5.0 mm axle

AXLE_ROD_DIA = 5.0
AXLE_ROD_LEN = 90.0            # Spans Y = 5.0 -> 95.0 mm
AXLE_FLAT_CUT = 0.4            # Small flat bottom for horizontal 3D printing
AXLE_HOLE_DIA = 5.4            # Slip fit in axle mount tabs
AXLE_CENTER_Z = RAIL_TOP_Z + WHEEL_TREAD_R               # 14.5 mm
AXLE_X_POSITIONS = (28.0, 122.0)  # Local X positions on flatbed

# Flatbed underside Z clears wheel flange (14.5 + 9.5 = 24.0) + 1.0 mm gap + 2.5 mm axle mount bar
AXLE_MOUNT_BAR_THICK = 2.5
AXLE_MOUNT_BAR_W = 14.0
AXLE_MOUNT_BOTTOM_Z = 9.0      # Clears rail top (7.0 mm) by 2.0 mm
AXLE_MOUNT_BAR_BOT_Z = AXLE_CENTER_Z + WHEEL_FLANGE_R + 1.0  # 25.0 mm
FLATBED_BOTTOM_Z = AXLE_MOUNT_BAR_BOT_Z + AXLE_MOUNT_BAR_THICK  # 27.5 mm
FLATBED_TOP_Z = FLATBED_BOTTOM_Z + FLATBED_THICK_Z              # 32.5 mm

# Motor vertical stack aligned to rack (Z = 27.5 -> 32.5 mm):
MOTOR_FLOOR_Z = 4.0            # Motor sits on 4.0 mm floor -> top face at 23.0 mm
MOTOR_TOP_Z = MOTOR_FLOOR_Z + MOTOR_BODY_HEIGHT          # 23.0 mm
PINION_BOT_Z = 25.0            # Collar 25..27 mm, toothed face 27..33 mm (centers rack 27.5..32.5!)
PINION_TOP_Z = PINION_BOT_Z + PINION_COLLAR_THICK + PINION_FACE_THICK  # 33.0 mm

# Axle mount Y tab intervals (total span Y = 5.0 -> 95.0 mm)
AXLE_MOUNT_Y_MIN = 5.0
AXLE_MOUNT_Y_MAX = 95.0
# Wheel 1 occupies Y = 15.0..23.0 (tread 15..21, inner flange 21..23)
# Wheel 2 occupies Y = 77.0..85.0 (inner flange 77..79, tread 79..85)
AXLE_MOUNT_TABS_Y = [
    (5.0, 14.2),    # Outer tab 1
    (23.8, 30.0),   # Inner tab 1
    (70.0, 76.2),   # Inner tab 2
    (85.8, 95.0),   # Outer tab 2
]

# Dovetail joint parameters
DOVETAIL_CLEARANCE = 0.30
DOVETAIL_DEPTH = 8.0
DOVETAIL_NECK_W = 8.0
DOVETAIL_HEAD_W = 12.0


# =============================================================================
# 2. STRICTLY WATER-TIGHT 2.5D LAYERED MANIFOLD MESH KERNEL
# =============================================================================

GRID_PREC = 1e-4  # 0.1 micron snap grid ensures exact shared vertices across layers


def clean_poly(geom) -> Polygon | MultiPolygon:
    """Clean and snap a 2D Shapely geometry to the precision grid."""
    if geom is None or geom.is_empty:
        return Polygon()
    g = shapely.make_valid(geom)
    g = shapely.set_precision(g, GRID_PREC)
    if g.geom_type == "GeometryCollection":
        polys = [p for p in g.geoms if p.geom_type in ("Polygon", "MultiPolygon") and p.area > 1e-6]
        g = unary_union(polys) if polys else Polygon()
    return g


def _key2(pt: tuple[float, float]) -> tuple[int, int]:
    return (int(round(pt[0] / GRID_PREC)), int(round(pt[1] / GRID_PREC)))


def _pt2_from_key(k: tuple[int, int]) -> tuple[float, float]:
    return (k[0] * GRID_PREC, k[1] * GRID_PREC)


def _orient_ccw(a: tuple[int, int], b: tuple[int, int], c: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return (a, b, c) if cross > 0 else (a, c, b)


def build_layered_mesh(layers: Sequence[tuple[float, float, Polygon | MultiPolygon]]) -> np.ndarray:
    """
    Build a strictly 2-manifold, watertight triangle mesh (shape (N, 3, 3) float64)
    from a stack of horizontal Z-layers [(z_bot, z_top, shapely_2d_geom), ...].

    Guarantees:
      - Zero T-junctions
      - Zero internal faces or overlapping shells
      - Every undirected edge shared by exactly 2 triangles with opposite winding
      - Consistent outward-facing normals
    """
    cleaned = []
    for z0, z1, geom in layers:
        assert z1 > z0, f"Invalid Z layer [{z0}, {z1}]"
        g = clean_poly(geom)
        if not g.is_empty and g.area > 1e-6:
            cleaned.append((round(z0, 4), round(z1, 4), g))

    # Collect all unique sorted Z transition planes
    z_planes = sorted({z for z0, z1, _ in cleaned for z in (z0, z1)})
    n_intervals = len(z_planes) - 1

    # Merge geometries active on each elementary Z-interval [z_planes[i], z_planes[i+1]]
    interval_geoms: list[Polygon | MultiPolygon] = []
    for i in range(n_intervals):
        zm = 0.5 * (z_planes[i] + z_planes[i + 1])
        active = [g for z0, z1, g in cleaned if z0 < zm < z1]
        if active:
            interval_geoms.append(clean_poly(unary_union(active)))
        else:
            interval_geoms.append(Polygon())

    # Global planar subdivision of ALL boundary linework across all layers
    # -> Guarantees 100% conformal vertices/edges between every adjacent layer!
    boundaries = [g.boundary for g in interval_geoms if not g.is_empty]
    noded_lines = unary_union(boundaries)
    elementary_faces = [f for f in polygonize(noded_lines) if f.area > 1e-7]

    # Triangulate each elementary face ONCE using exact Constrained Delaunay Triangulation
    face_tris_2d: list[list[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]]] = []
    face_rep_pts = []
    for f in elementary_faces:
        cdt = shapely.constrained_delaunay_triangles(f)
        tris = []
        for t in cdt.geoms:
            coords = list(t.exterior.coords)[:3]
            k0, k1, k2 = _key2(coords[0]), _key2(coords[1]), _key2(coords[2])
            if k0 == k1 or k1 == k2 or k2 == k0:
                continue
            cross = (k1[0] - k0[0]) * (k2[1] - k0[1]) - (k1[1] - k0[1]) * (k2[0] - k0[0])
            if cross == 0:
                continue
            tris.append(_orient_ccw(k0, k1, k2))
        face_tris_2d.append(tris)
        face_rep_pts.append(f.representative_point())

    # Determine which elementary faces belong to each Z-interval
    interval_face_sets: list[set[int]] = []
    for g in interval_geoms:
        if g.is_empty:
            interval_face_sets.append(set())
        else:
            fset = {idx for idx, pt in enumerate(face_rep_pts) if g.contains(pt)}
            interval_face_sets.append(fset)

    mesh_tris: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = []

    def add_tri_2d_at_z(a: tuple[int, int], b: tuple[int, int], c: tuple[int, int], z: float, up: bool):
        pa, pb, pc = _pt2_from_key(a), _pt2_from_key(b), _pt2_from_key(c)
        va = (pa[0], pa[1], z)
        vb = (pb[0], pb[1], z)
        vc = (pc[0], pc[1], z)
        if up:
            mesh_tris.append((va, vb, vc))
        else:
            mesh_tris.append((va, vc, vb))

    # 1. Emit horizontal caps at every Z plane z_planes[i]
    for i, z in enumerate(z_planes):
        below = interval_face_sets[i - 1] if i > 0 else set()
        above = interval_face_sets[i] if i < n_intervals else set()
        # Faces present below and absent above -> +Z upward cap
        for fidx in (below - above):
            for a, b, c in face_tris_2d[fidx]:
                add_tri_2d_at_z(a, b, c, z, up=True)
        # Faces present above and absent below -> -Z downward cap
        for fidx in (above - below):
            for a, b, c in face_tris_2d[fidx]:
                add_tri_2d_at_z(a, b, c, z, up=False)

    # 2. Emit vertical side walls for every Z interval
    for i in range(n_intervals):
        fset = interval_face_sets[i]
        if not fset:
            continue
        z0, z1 = z_planes[i], z_planes[i + 1]
        # Directed half-edges of all CCW triangles in fset; interior edges cancel out
        directed_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        for fidx in fset:
            for a, b, c in face_tris_2d[fidx]:
                for u, v in ((a, b), (b, c), (c, a)):
                    if (v, u) in directed_edges:
                        directed_edges.remove((v, u))
                    else:
                        directed_edges.add((u, v))
        # Remaining edges (u -> v) trace CCW outer boundaries & CW hole boundaries
        # Outward normal is to the RIGHT of (u -> v), so quad (u,z0)->(v,z0)->(v,z1)->(u,z1) faces OUTWARD!
        for u, v in directed_edges:
            pu, pv = _pt2_from_key(u), _pt2_from_key(v)
            u0 = (pu[0], pu[1], z0)
            v0 = (pv[0], pv[1], z0)
            v1 = (pv[0], pv[1], z1)
            u1 = (pu[0], pu[1], z1)
            mesh_tris.append((u0, v0, v1))
            mesh_tris.append((u0, v1, u1))

    return np.asarray(mesh_tris, dtype=np.float64)


def transform_mesh(tris: np.ndarray, fn) -> np.ndarray:
    """Apply a rigid transform fn(pts_Nx3) -> pts_Nx3 to a triangle array (M, 3, 3)."""
    flat = tris.reshape(-1, 3)
    out = fn(flat).reshape(-1, 3, 3)
    return out


def translate_mesh(tris: np.ndarray, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> np.ndarray:
    return tris + np.array([dx, dy, dz], dtype=np.float64)


def rotate_mesh_x(tris: np.ndarray, angle_deg: float) -> np.ndarray:
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)
    return tris @ R.T


def rotate_mesh_y(tris: np.ndarray, angle_deg: float) -> np.ndarray:
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
    return tris @ R.T


def rotate_mesh_z(tris: np.ndarray, angle_deg: float) -> np.ndarray:
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
    return tris @ R.T


def rest_on_build_plate(tris: np.ndarray, center_xy: bool = True) -> np.ndarray:
    """Shift mesh so Z_min = 0 and optionally center X/Y at (0, 0) for Tinkercad."""
    pts = tris.reshape(-1, 3)
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    dx = -0.5 * (mins[0] + maxs[0]) if center_xy else -mins[0]
    dy = -0.5 * (mins[1] + maxs[1]) if center_xy else -mins[1]
    dz = -mins[2]
    return translate_mesh(tris, dx, dy, dz)


def write_binary_stl(path: Path, tris: np.ndarray, header_note: str = "DI Collector Trolley STL (mm)") -> None:
    """Write a binary STL file with computed outward unit normals."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(tris)
    v0 = tris[:, 0, :]
    v1 = tris[:, 1, :]
    v2 = tris[:, 2, :]
    normals = np.cross(v1 - v0, v2 - v0)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 1e-12)

    header = header_note.encode("ascii", errors="ignore")[:80].ljust(80, b"\x00")
    with open(path, "wb") as f:
        f.write(header)
        f.write(struct.pack("<I", n))
        # Vectorized binary packing
        rec = np.zeros(n, dtype=[("n", "<f4", 3), ("v0", "<f4", 3), ("v1", "<f4", 3), ("v2", "<f4", 3), ("attr", "<u2")])
        rec["n"] = normals.astype(np.float32)
        rec["v0"] = v0.astype(np.float32)
        rec["v1"] = v1.astype(np.float32)
        rec["v2"] = v2.astype(np.float32)
        rec["attr"] = 0
        f.write(rec.tobytes())


@dataclass
class MeshValidation:
    name: str
    num_triangles: int
    file_bytes: int
    bbox_mm: tuple[float, float, float]
    volume_cm3: float
    open_edges: int
    non_manifold_edges: int
    degenerate_tris: int
    watertight: bool


def validate_mesh(name: str, tris: np.ndarray, file_bytes: int) -> MeshValidation:
    """Strictly verify 2-manifoldness, watertightness, positive volume, and non-degeneracy."""
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    degenerate = int(np.sum(areas < 1e-8))

    # Signed volume (mm^3 -> cm^3)
    signed_vol_mm3 = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    vol_cm3 = signed_vol_mm3 / 1000.0

    # Quantized vertex keys for strict half-edge topological check
    q = np.round(tris / GRID_PREC).astype(np.int64)
    directed_counts: dict[tuple, int] = defaultdict(int)
    undirected_counts: dict[tuple, int] = defaultdict(int)
    for tri in q:
        p0, p1, p2 = tuple(tri[0]), tuple(tri[1]), tuple(tri[2])
        for a, b in ((p0, p1), (p1, p2), (p2, p0)):
            directed_counts[(a, b)] += 1
            undirected_counts[(a, b) if a < b else (b, a)] += 1

    open_edges = 0
    non_manifold = 0
    for (a, b), cnt in undirected_counts.items():
        if cnt == 1:
            open_edges += 1
        elif cnt != 2:
            non_manifold += 1
        else:
            # Verify opposite orientation (1 forward, 1 backward)
            if directed_counts.get((a, b), 0) != 1 or directed_counts.get((b, a), 0) != 1:
                non_manifold += 1

    pts = tris.reshape(-1, 3)
    dims = tuple(round(float(x), 2) for x in (pts.max(axis=0) - pts.min(axis=0)))
    watertight = (open_edges == 0 and non_manifold == 0 and degenerate == 0 and signed_vol_mm3 > 0)
    return MeshValidation(
        name=name,
        num_triangles=len(tris),
        file_bytes=file_bytes,
        bbox_mm=dims,
        volume_cm3=round(vol_cm3, 2),
        open_edges=open_edges,
        non_manifold_edges=non_manifold,
        degenerate_tris=degenerate,
        watertight=watertight,
    )


# =============================================================================
# 3. 2D GEOMETRY HELPERS (gears, racks, dovetails, motor bores, circles)
# =============================================================================

def circle_poly(cx: float, cy: float, radius: float, segments: int = 64) -> Polygon:
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    pts = [(cx + radius * math.cos(a), cy + radius * math.sin(a)) for a in angles]
    return Polygon(pts)


def teardrop_hole_poly(cx: float, cy: float, radius: float, segments: int = 48) -> Polygon:
    """Circle with a 45-degree teardrop crown at +Y (so horizontal holes print support-free)."""
    # Bottom arc from -135 deg to +45 deg around circle, then apex at (cx, cy + radius*sqrt(2))
    angles = np.linspace(math.radians(135), math.radians(405), segments, endpoint=True)
    pts = [(cx + radius * math.cos(a), cy + radius * math.sin(a)) for a in angles]
    pts.append((cx, cy + radius * math.sqrt(2.0)))
    return Polygon(pts)


def double_flat_shaft_bore(cx: float, cy: float, dia: float, across_flats: float, segments: int = 64) -> Polygon:
    """28BYJ-48 double-flat D-shaft bore (flats parallel to X axis)."""
    circ = circle_poly(cx, cy, dia / 2.0, segments=segments)
    slab = sbox(cx - dia, cy - across_flats / 2.0, cx + dia, cy + across_flats / 2.0)
    return circ.intersection(slab)


def build_rack_polygon() -> Polygon:
    """
    Build the Module 2.0, 20-deg rack polygon along the +Y edge of the 150x100 mm flatbed.
    Spans X in [0, 150], Y from FLATBED_WID_Y (100.0) out to RACK_TIP_Y (108.5).
    Overlaps slightly into the flatbed (Y=98..100) for clean union with flatbed base.
    """
    half_pitch_tooth = (GEAR_PITCH / 2.0 - RACK_BACKLASH) / 2.0
    tan_a = math.tan(PRESSURE_ANGLE_RAD)
    w_tip = half_pitch_tooth - GEAR_ADDENDUM * tan_a
    w_root = half_pitch_tooth + GEAR_DEDENDUM * tan_a

    # Center RACK_NUM_TEETH teeth along X in [0, FLATBED_LEN_X]
    # Note: Tooth centers at x_c = x_start + k * GEAR_PITCH
    # For odd RACK_NUM_TEETH=23, middle tooth (k=11) is centered right at X = 75.0 mm!
    x_center = FLATBED_LEN_X / 2.0
    pts = [(0.0, FLATBED_WID_Y - 2.0), (FLATBED_LEN_X, FLATBED_WID_Y - 2.0), (FLATBED_LEN_X, RACK_ROOT_Y)]

    # Trace teeth from right to left so polygon is CCW
    for k in range(RACK_NUM_TEETH - 1, -1, -1):
        xc = x_center + (k - (RACK_NUM_TEETH - 1) / 2.0) * GEAR_PITCH
        pts.append((xc + w_root, RACK_ROOT_Y))
        pts.append((xc + w_tip, RACK_TIP_Y))
        pts.append((xc - w_tip, RACK_TIP_Y))
        pts.append((xc - w_root, RACK_ROOT_Y))

    pts.append((0.0, RACK_ROOT_Y))
    return clean_poly(Polygon(pts))


def build_involute_pinion_polygon(cx: float = 0.0, cy: float = 0.0, involute_steps: int = 8) -> Polygon:
    """
    Build an exact 16-tooth Module 2.0, 20-deg involute pinion gear polygon.
    Tooth 0 is centered on -Y (or +X) — rotated so that at angle=0 a valley aligns
    straight with the rack tooth at X=75 mm (pointing toward -Y)!
    """
    z = PINION_TEETH
    rp = PINION_PITCH_R
    rb = PINION_BASE_R
    ro = PINION_OUTER_R
    rr = PINION_ROOT_R

    tp = math.tan(PRESSURE_ANGLE_RAD)
    psi_p = tp - PRESSURE_ANGLE_RAD
    tmax = math.sqrt((ro / rb) ** 2 - 1.0)
    # Half tooth angular width at pitch circle (minus FDM backlash)
    half_tooth_p = (math.pi / (2.0 * z)) - (PINION_BACKLASH / (2.0 * rp))
    half_tooth_b = half_tooth_p + psi_p

    # Rotate so a tooth VALLEY faces straight toward -Y (angle = -pi/2)
    # Since tooth k is centered at phi_k, shifting by -pi/2 + pi/z puts a valley at -pi/2!
    phase = -math.pi / 2.0 + math.pi / z

    pts = []
    t_vals = np.linspace(0.0, tmax, involute_steps)
    for k in range(z):
        phi = phase + k * (2.0 * math.pi / z)

        # Root arc start -> base circle -> right involute flank (going outward)
        a_right_base = phi - half_tooth_b
        pts.append((cx + rr * math.cos(a_right_base), cy + rr * math.sin(a_right_base)))
        for t in t_vals:
            r = rb * math.sqrt(1.0 + t * t)
            psi = t - math.atan(t)
            ang = a_right_base + psi
            pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))

        # Left involute flank (going inward from tip to base) -> root
        a_left_base = phi + half_tooth_b
        for t in reversed(t_vals):
            r = rb * math.sqrt(1.0 + t * t)
            psi = t - math.atan(t)
            ang = a_left_base - psi
            pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
        pts.append((cx + rr * math.cos(a_left_base), cy + rr * math.sin(a_left_base)))

    return clean_poly(Polygon(pts))


def dovetail_x(x_base: float, y_center: float, depth: float, neck_w: float, head_w: float, clearance: float = 0.0) -> Polygon:
    """Trapezoidal dovetail protruding in +X from x_base (clearance>0 expands for female socket)."""
    c = clearance
    x0 = x_base - 0.5  # tiny overlap into base for clean union/difference
    x1 = x_base + depth + c
    hn = neck_w / 2.0 + c
    hh = head_w / 2.0 + c
    return Polygon([
        (x0, y_center - hn),
        (x_base, y_center - hn),
        (x1, y_center - hh),
        (x1, y_center + hh),
        (x_base, y_center + hn),
        (x0, y_center + hn),
    ])


def dovetail_y_neg(x_center: float, y_base: float, depth: float, neck_w: float, head_w: float, clearance: float = 0.0) -> Polygon:
    """Trapezoidal dovetail protruding in -Y from y_base (clearance>0 expands for female socket)."""
    c = clearance
    y0 = y_base + 0.5
    y1 = y_base - depth - c
    hn = neck_w / 2.0 + c
    hh = head_w / 2.0 + c
    return Polygon([
        (x_center - hn, y0),
        (x_center - hn, y_base),
        (x_center - hh, y1),
        (x_center + hh, y1),
        (x_center + hn, y_base),
        (x_center + hn, y0),
    ])


# =============================================================================
# 4. PART BUILDERS (each returns mesh in PRINT orientation & ASSEMBLY transform)
# =============================================================================

def build_flatbed_with_rack() -> np.ndarray:
    """
    150x100x5 mm flatbed + integrated Module 2.0 rack along +Y edge
    + 3 mm thick, 6 mm tall outer lip & 2 internal dividers (3 equal 46x94 mm bays)
    + 0.4 mm deep x 1.5 mm wide glue-alignment outline grooves on underside.
    """
    deck = sbox(0.0, 0.0, FLATBED_LEN_X, FLATBED_WID_Y)
    rack = build_rack_polygon()
    deck_with_rack = clean_poly(deck.union(rack))

    # 0.4 mm deep alignment outline grooves on underside (Z = 0.0 -> 0.4 mm)
    grooves = []
    gw = 1.5
    for ax in AXLE_X_POSITIONS:
        outer = sbox(ax - AXLE_MOUNT_BAR_W / 2.0 - gw, AXLE_MOUNT_Y_MIN - gw,
                     ax + AXLE_MOUNT_BAR_W / 2.0 + gw, AXLE_MOUNT_Y_MAX + gw)
        inner = sbox(ax - AXLE_MOUNT_BAR_W / 2.0, AXLE_MOUNT_Y_MIN,
                     ax + AXLE_MOUNT_BAR_W / 2.0, AXLE_MOUNT_Y_MAX)
        grooves.append(outer.difference(inner))
    bottom_layer = clean_poly(deck_with_rack.difference(unary_union(grooves)))

    # Raised lips & dividers (Z = 5.0 -> 11.0 mm)
    bays = []
    for i in range(NUM_BAYS):
        x0 = LIP_WALL_THICK + i * (BAY_LEN_X + LIP_WALL_THICK)
        x1 = x0 + BAY_LEN_X
        bays.append(sbox(x0, LIP_WALL_THICK, x1, FLATBED_WID_Y - LIP_WALL_THICK))
    lips = clean_poly(deck.difference(unary_union(bays)))

    return build_layered_mesh([
        (0.0, 0.4, bottom_layer),
        (0.4, FLATBED_THICK_Z, deck_with_rack),
        (FLATBED_THICK_Z, FLATBED_THICK_Z + LIP_HEIGHT, lips),
    ])


def build_collector_box() -> np.ndarray:
    """45.2 x 93.2 x 50.0 mm open-top box with 2 mm walls & floor."""
    outer = sbox(0.0, 0.0, BOX_OUTER_X, BOX_OUTER_Y)
    inner = sbox(BOX_WALL_THICK, BOX_WALL_THICK,
                 BOX_OUTER_X - BOX_WALL_THICK, BOX_OUTER_Y - BOX_WALL_THICK)
    walls = clean_poly(outer.difference(inner))
    return build_layered_mesh([
        (0.0, BOX_FLOOR_THICK, outer),
        (BOX_FLOOR_THICK, BOX_HEIGHT_Z, walls),
    ])


def build_wheel() -> np.ndarray:
    """Flanged train wheel: 19 mm flange (2 mm thick) + 15 mm tread (6 mm wide), 5.6 mm bore."""
    bore = circle_poly(0.0, 0.0, WHEEL_BORE_DIA / 2.0, segments=48)
    flange = clean_poly(circle_poly(0.0, 0.0, WHEEL_FLANGE_R, segments=64).difference(bore))
    tread = clean_poly(circle_poly(0.0, 0.0, WHEEL_TREAD_R, segments=64).difference(bore))
    return build_layered_mesh([
        (0.0, WHEEL_FLANGE_W, flange),
        (WHEEL_FLANGE_W, WHEEL_TOTAL_W, tread),
    ])


def build_axle_rod() -> np.ndarray:
    """5.0 mm dia x 90 mm rod with 0.4 mm flat bottom for strong horizontal 3D printing."""
    r = AXLE_ROD_DIA / 2.0
    circ = circle_poly(0.0, 0.0, r, segments=48)
    # Trim bottom flat at y = -(r - AXLE_FLAT_CUT)
    clip = sbox(-r - 1.0, -(r - AXLE_FLAT_CUT), r + 1.0, r + 1.0)
    profile = clean_poly(circ.intersection(clip))
    # Extrude along Z (which becomes rod length), then rotate -90 deg around X so flat sits on Z=0
    mesh = build_layered_mesh([(0.0, AXLE_ROD_LEN, profile)])
    # Currently profile is in (X, Y) with flat at Y_min; rotate +90 deg about X maps (x, y, z) -> (x, -z, y)
    # so Y_min becomes Z_min (flat bottom right on build plate!) and rod runs along Y!
    mesh = rotate_mesh_x(mesh, 90.0)
    return rest_on_build_plate(mesh, center_xy=True)


def build_axle_mount() -> np.ndarray:
    """
    Single-piece twin-fork axle carrier (glues to underside of flatbed).
    Built in (X, Z_print) cross-section stacked along Y = 5..95 mm, then rotated so
    the flat gluing face sits on Z = 0 for support-free printing.
    """
    # In print coordinates:
    #   gluing bar sits at zp in [0.0, AXLE_MOUNT_BAR_THICK (2.5)]
    #   axle center sits at zp = FLATBED_BOTTOM_Z - AXLE_CENTER_Z = 27.5 - 14.5 = 13.0 mm
    #   tab tip sits at zp = FLATBED_BOTTOM_Z - AXLE_MOUNT_BOTTOM_Z = 27.5 - 9.0 = 18.5 mm
    zp_axle = FLATBED_BOTTOM_Z - AXLE_CENTER_Z      # 13.0 mm
    zp_tip = FLATBED_BOTTOM_Z - AXLE_MOUNT_BOTTOM_Z # 18.5 mm
    tab_r = zp_tip - zp_axle                        # 5.5 mm radius around axle center

    bar_2d = sbox(-AXLE_MOUNT_BAR_W / 2.0, 0.0, AXLE_MOUNT_BAR_W / 2.0, AXLE_MOUNT_BAR_THICK)

    # Smooth tapered fork tab from bar (width 14 mm) up to rounded boss (radius 5.5 mm at zp=13.0)
    stem = Polygon([
        (-AXLE_MOUNT_BAR_W / 2.0, AXLE_MOUNT_BAR_THICK - 0.2),
        (AXLE_MOUNT_BAR_W / 2.0, AXLE_MOUNT_BAR_THICK - 0.2),
        (tab_r, zp_axle),
        (-tab_r, zp_axle),
    ])
    boss = circle_poly(0.0, zp_axle, tab_r, segments=48)
    hole = teardrop_hole_poly(0.0, zp_axle, AXLE_HOLE_DIA / 2.0, segments=40)
    tab_2d = clean_poly(bar_2d.union(stem).union(boss).difference(hole))

    # Stack along local Z (which maps to Y = 5.0 -> 95.0 mm)
    layers = [
        (5.0, 14.2, tab_2d),
        (14.2, 23.8, bar_2d),
        (23.8, 30.0, tab_2d),
        (30.0, 70.0, bar_2d),
        (70.0, 76.2, tab_2d),
        (76.2, 85.8, bar_2d),
        (85.8, 95.0, tab_2d),
    ]
    mesh_xz_y = build_layered_mesh(layers)
    # Currently coords are (X, zp, Y). Rotate +90 deg about X -> (X, -Y, zp) so gluing face zp=0 is on build plate!
    mesh_print = rotate_mesh_x(mesh_xz_y, 90.0)
    return rest_on_build_plate(mesh_print, center_xy=True)


def build_pinion_gear() -> np.ndarray:
    """16-tooth Module 2.0 involute pinion gear with 28BYJ-48 double-flat bore."""
    bore = double_flat_shaft_bore(0.0, 0.0, SHAFT_BORE_DIA, SHAFT_BORE_FLATS)
    gear_2d = clean_poly(build_involute_pinion_polygon(0.0, 0.0).difference(bore))
    collar_2d = clean_poly(circle_poly(0.0, 0.0, PINION_COLLAR_DIA / 2.0, segments=64).difference(bore))

    # Print gear teeth flat on build plate (Z=0..6), smaller collar on top (Z=6..8) -> zero overhangs!
    return build_layered_mesh([
        (0.0, PINION_FACE_THICK, gear_2d),
        (PINION_FACE_THICK, PINION_FACE_THICK + PINION_COLLAR_THICK, collar_2d),
    ])


def _rail_base_features(is_left: bool) -> tuple[Polygon, Polygon, Polygon]:
    """Build 2D polygons for baseplate, twin rails, and end-stop bumper of left/right rail half."""
    x0 = 0.0 if is_left else RAIL_SECTION_LEN
    x1 = RAIL_SECTION_LEN if is_left else RAIL_TOTAL_LEN
    base = sbox(x0, 0.0, x1, RAIL_BASE_WID_Y)

    # Interlocking dovetails at X = 150.0 mm
    dt_y_positions = (38.0, 62.0)
    if is_left:
        tabs = unary_union([dovetail_x(RAIL_SECTION_LEN, yc, DOVETAIL_DEPTH, DOVETAIL_NECK_W, DOVETAIL_HEAD_W, 0.0)
                            for yc in dt_y_positions])
        base = base.union(tabs)
        # Motor mount female dovetail slot on +Y edge at X = 134.0 mm
        mm_slot = dovetail_y_neg(134.0, RAIL_BASE_WID_Y, DOVETAIL_DEPTH, DOVETAIL_NECK_W, 11.5, DOVETAIL_CLEARANCE)
        base = base.difference(mm_slot)
    else:
        slots = unary_union([dovetail_x(RAIL_SECTION_LEN, yc, DOVETAIL_DEPTH, DOVETAIL_NECK_W, DOVETAIL_HEAD_W, DOVETAIL_CLEARANCE)
                             for yc in dt_y_positions])
        base = base.difference(slots)
        # Motor mount female dovetail slot on +Y edge at X = 166.0 mm
        mm_slot = dovetail_y_neg(166.0, RAIL_BASE_WID_Y, DOVETAIL_DEPTH, DOVETAIL_NECK_W, 11.5, DOVETAIL_CLEARANCE)
        base = base.difference(mm_slot)

    # Twin raised rails running full section length
    r1 = sbox(x0, RAIL_Y1 - RAIL_WIDTH_Y / 2.0, x1, RAIL_Y1 + RAIL_WIDTH_Y / 2.0)
    r2 = sbox(x0, RAIL_Y2 - RAIL_WIDTH_Y / 2.0, x1, RAIL_Y2 + RAIL_WIDTH_Y / 2.0)
    rails = unary_union([r1, r2])

    # End-stop bumper on outer end (stops wheels cleanly)
    if is_left:
        bumper = sbox(0.0, 12.0, RAIL_BUMPER_LEN, 88.0)
    else:
        bumper = sbox(RAIL_TOTAL_LEN - RAIL_BUMPER_LEN, 12.0, RAIL_TOTAL_LEN, 88.0)

    rails_and_bumper = clean_poly(rails.union(bumper))
    return clean_poly(base), rails_and_bumper, clean_poly(bumper)


def build_rail_section(is_left: bool) -> np.ndarray:
    base, rails_and_bumper, bumper = _rail_base_features(is_left=is_left)
    return build_layered_mesh([
        (0.0, RAIL_BASE_THICK_Z, base),
        (RAIL_BASE_THICK_Z, RAIL_TOP_Z, rails_and_bumper),
        (RAIL_TOP_Z, RAIL_BUMPER_TOP_Z, bumper),
    ])


def build_motor_mount_28byj48() -> np.ndarray:
    """
    Vertical 28BYJ-48 stepper motor holder bridging left & right rail sections at X=150 mm.
    Positions motor shaft at X=150.0, Y=122.75 mm, mounting plate at Z=23.0 mm.
    Includes rear wire-housing exit slot and M3 mounting screw holes.
    """
    cx = RAIL_SECTION_LEN  # 150.0 mm
    cy_body = MOTOR_CENTER_Y  # 130.75 mm
    x0, x1 = cx - 24.0, cx + 24.0  # 126..174 mm (48 mm wide)
    y_cradle_front = 112.0         # Clears rack tip (108.5 mm) by 3.5 mm!
    y_cradle_back = 150.0

    # Base flange (Z = 0..3 mm) connects rail +Y edge (Y=100) to cradle with 2 male dovetails
    flange = sbox(x0, RAIL_BASE_WID_Y, x1, y_cradle_back)
    dt_left = dovetail_y_neg(134.0, RAIL_BASE_WID_Y, DOVETAIL_DEPTH, DOVETAIL_NECK_W, 11.5, 0.0)
    dt_right = dovetail_y_neg(166.0, RAIL_BASE_WID_Y, DOVETAIL_DEPTH, DOVETAIL_NECK_W, 11.5, 0.0)
    base_plate = clean_poly(flange.union(dt_left).union(dt_right))

    # Solid motor floor pad (Z = 3..4 mm)
    cradle_block = sbox(x0, y_cradle_front, x1, y_cradle_back)

    # Motor cradle walls (Z = 4..11 mm: solid wall with motor pocket + rear wire slot)
    motor_pocket = circle_poly(cx, cy_body, MOTOR_POCKET_DIA / 2.0, segments=64)
    wire_slot = sbox(cx - MOTOR_WIRE_SLOT_W / 2.0, cy_body, cx + MOTOR_WIRE_SLOT_W / 2.0, y_cradle_back + 2.0)
    wall_lower = clean_poly(cradle_block.difference(motor_pocket).difference(wire_slot))

    # Upper cradle walls (Z = 11..23 mm: adds two 12 mm deep M3 screw holes at X = 150 +/- 17.5 mm)
    screw_l = circle_poly(cx - MOTOR_EAR_SPACING / 2.0, cy_body, MOTOR_SCREW_HOLE_DIA / 2.0, segments=32)
    screw_r = circle_poly(cx + MOTOR_EAR_SPACING / 2.0, cy_body, MOTOR_SCREW_HOLE_DIA / 2.0, segments=32)
    wall_upper = clean_poly(wall_lower.difference(screw_l).difference(screw_r))

    return build_layered_mesh([
        (0.0, RAIL_BASE_THICK_Z, base_plate),
        (RAIL_BASE_THICK_Z, MOTOR_FLOOR_Z, cradle_block),
        (MOTOR_FLOOR_Z, 11.0, wall_lower),
        (11.0, MOTOR_TOP_Z, wall_upper),
    ])


# =============================================================================
# 5. SOFTWARE 3D Z-BUFFER RENDERER (pure numpy + PIL, crisp orthographic & iso)
# =============================================================================

def _rasterize_scene(
    colored_meshes: list[tuple[np.ndarray, tuple[int, int, int]]],
    elev_deg: float,
    azim_deg: float,
    img_w: int = 1200,
    img_h: int = 800,
    bg_color: tuple[int, int, int] = (248, 250, 252),
    title: str = "",
    subtitle: str = "",
    margin: float = 0.08,
) -> Image.Image:
    """Fast vectorized painter/z-buffer orthographic 3D renderer with flat Lambertian shading."""
    # Combine all triangles & per-triangle colors
    all_tris = np.concatenate([m for m, _ in colored_meshes], axis=0)
    all_cols = np.concatenate([np.tile(np.array(c, dtype=np.float64), (len(m), 1)) for m, c in colored_meshes], axis=0)

    # View rotation: rotate around Z by azim, then tilt by elev
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    Rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.sin(el), math.cos(el)], [0, -math.cos(el), math.sin(el)]])
    # Map world (x, y, z) -> camera (right, up, depth)
    R_cam = Rx @ Rz

    # Center scene
    pts = all_tris.reshape(-1, 3)
    center = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    cam_tris = (all_tris - center) @ R_cam.T  # shape (N, 3, 3): [:, :, 0]=right, [:, :, 1]=up, [:, :, 2]=depth (toward viewer)

    # Compute face normals in camera space & shading
    e1 = cam_tris[:, 1] - cam_tris[:, 0]
    e2 = cam_tris[:, 2] - cam_tris[:, 0]
    nrm = np.cross(e1, e2)
    nlen = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.divide(nrm, nlen, out=np.zeros_like(nrm), where=nlen > 1e-12)

    # Backface culling (camera looks from +depth toward -depth; keep nrm[:, 2] > 0)
    front_mask = nrm[:, 2] > -0.02
    cam_tris = cam_tris[front_mask]
    nrm = nrm[front_mask]
    all_cols = all_cols[front_mask]

    # Two-light shading (key light upper-left-front + fill light)
    l1 = np.array([-0.45, 0.55, 0.70])
    l1 /= np.linalg.norm(l1)
    l2 = np.array([0.60, -0.25, 0.55])
    l2 /= np.linalg.norm(l2)
    diff1 = np.clip(nrm @ l1, 0.0, 1.0)
    diff2 = np.clip(nrm @ l2, 0.0, 1.0)
    intensity = np.clip(0.32 + 0.55 * diff1 + 0.22 * diff2, 0.15, 1.08)
    shaded = np.clip(all_cols * intensity[:, None], 0, 255).astype(np.uint8)

    # Fit projected bounds to viewport (reserve top 70 px for title)
    header_h = 68 if title else 16
    avail_w = img_w * (1.0 - 2.0 * margin)
    avail_h = (img_h - header_h) * (1.0 - 2.0 * margin)
    c_pts = cam_tris.reshape(-1, 3)
    xmin, xmax = c_pts[:, 0].min(), c_pts[:, 0].max()
    ymin, ymax = c_pts[:, 1].min(), c_pts[:, 1].max()
    scale = min(avail_w / max(xmax - xmin, 1e-3), avail_h / max(ymax - ymin, 1e-3))

    cx_view = img_w * 0.5
    cy_view = header_h + (img_h - header_h) * 0.5
    px = (cam_tris[:, :, 0] - 0.5 * (xmin + xmax)) * scale + cx_view
    py = cy_view - (cam_tris[:, :, 1] - 0.5 * (ymin + ymax)) * scale
    pz = cam_tris[:, :, 2]

    # Exact scanline Z-buffer rasterization (chunked per triangle bbox for clean occlusions)
    fb = np.full((img_h, img_w, 3), bg_color, dtype=np.uint8)
    zb = np.full((img_h, img_w), -1e18, dtype=np.float64)

    for i in range(len(cam_tris)):
        x0, x1, x2 = px[i, 0], px[i, 1], px[i, 2]
        y0, y1, y2 = py[i, 0], py[i, 1], py[i, 2]
        z0, z1, z2 = pz[i, 0], pz[i, 1], pz[i, 2]

        minx = max(0, int(math.floor(min(x0, x1, x2))))
        maxx = min(img_w - 1, int(math.ceil(max(x0, x1, x2))))
        miny = max(0, int(math.floor(min(y0, y1, y2))))
        maxy = min(img_h - 1, int(math.ceil(max(y0, y1, y2))))
        if minx > maxx or miny > maxy:
            continue

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-6:
            continue

        xs = np.arange(minx, maxx + 1, dtype=np.float64)[None, :] + 0.5
        ys = np.arange(miny, maxy + 1, dtype=np.float64)[:, None] + 0.5

        w0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / denom
        w1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / denom
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        z_interp = w0 * z0 + w1 * z1 + w2 * z2
        z_sub = zb[miny:maxy + 1, minx:maxx + 1]
        vis = inside & (z_interp > z_sub)
        if np.any(vis):
            z_sub[vis] = z_interp[vis]
            fb[miny:maxy + 1, minx:maxx + 1][vis] = shaded[i]

    img = Image.fromarray(fb, mode="RGB")
    draw = ImageDraw.Draw(img)
    try:
        font_title = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
        font_sub = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
    except Exception:
        font_title = ImageFont.load_default()
        font_sub = font_title

    if title:
        draw.text((24, 14), title, fill=(15, 23, 42), font=font_title)
    if subtitle:
        draw.text((24, 44), subtitle, fill=(71, 85, 105), font=font_sub)

    return img


def build_28byj48_dummy_mesh() -> np.ndarray:
    """Visual reference only (not exported as STL): 28BYJ-48 motor body + ears + shaft."""
    cx, cy = RAIL_SECTION_LEN, MOTOR_CENTER_Y
    body = circle_poly(cx, cy, MOTOR_BODY_DIA / 2.0, segments=48)
    wire_box = sbox(cx - 7.3, cy, cx + 7.3, cy + 17.5)
    body_full = clean_poly(body.union(wire_box))

    ear_bar = sbox(cx - 21.0, cy - 3.5, cx + 21.0, cy + 3.5)
    ears = clean_poly(body_full.union(ear_bar))

    collar = circle_poly(cx, PINION_CENTER_Y, 4.5, segments=32)
    shaft = double_flat_shaft_bore(cx, PINION_CENTER_Y, 5.0, 3.0, segments=32)

    return build_layered_mesh([
        (MOTOR_FLOOR_Z, MOTOR_TOP_Z - 0.8, body_full),
        (MOTOR_TOP_Z - 0.8, MOTOR_TOP_Z, ears),
        (MOTOR_TOP_Z, MOTOR_TOP_Z + 1.5, collar),
        (MOTOR_TOP_Z + 1.5, MOTOR_TOP_Z + 10.0, shaft),
    ])


# =============================================================================
# 6. MAIN GENERATION, CLEARANCE CHECKS & PREVIEW RENDERING
# =============================================================================

def main() -> None:
    root = Path(__file__).resolve().parent
    stl_dir = root / "stl"
    preview_dir = root / "previews"
    stl_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    print("Building 9 parametric STL parts (strict 2-manifold layered kernel)...")

    # Build parts in print orientation
    flatbed_print = rest_on_build_plate(build_flatbed_with_rack(), center_xy=True)
    box_print = rest_on_build_plate(build_collector_box(), center_xy=True)
    wheel_print = rest_on_build_plate(build_wheel(), center_xy=True)
    axle_rod_print = build_axle_rod()
    axle_mount_print = build_axle_mount()
    pinion_print = rest_on_build_plate(build_pinion_gear(), center_xy=True)
    rail_left_print = rest_on_build_plate(build_rail_section(is_left=True), center_xy=True)
    rail_right_print = rest_on_build_plate(build_rail_section(is_left=False), center_xy=True)
    motor_mount_print = rest_on_build_plate(build_motor_mount_28byj48(), center_xy=True)

    parts_export = [
        ("flatbed_with_rack.stl", flatbed_print, 1),
        ("collector_box.stl", box_print, 3),
        ("axle_mount.stl", axle_mount_print, 2),
        ("axle_rod.stl", axle_rod_print, 2),
        ("wheel.stl", wheel_print, 4),
        ("pinion_gear.stl", pinion_print, 1),
        ("rail_section_left.stl", rail_left_print, 1),
        ("rail_section_right.stl", rail_right_print, 1),
        ("motor_mount_28byj48.stl", motor_mount_print, 1),
    ]

    validations: list[MeshValidation] = []
    all_ok = True
    print("\n--- MESH VALIDATION REPORT ---")
    for fname, mesh, qty in parts_export:
        out_path = stl_dir / fname
        write_binary_stl(out_path, mesh, header_note=f"DI Trolley - {fname} (mm)")
        v = validate_mesh(fname, mesh, out_path.stat().st_size)
        validations.append(v)
        status = "PASS" if v.watertight else "FAIL"
        if not v.watertight:
            all_ok = False
        print(
            f"[{status}] {fname:<26s} qty={qty}x | tris={v.num_triangles:5d} | "
            f"size={v.bbox_mm[0]:6.2f} x {v.bbox_mm[1]:6.2f} x {v.bbox_mm[2]:5.2f} mm | "
            f"vol={v.volume_cm3:6.2f} cm^3 | open={v.open_edges} non_man={v.non_manifold_edges} deg={v.degenerate_tris}"
        )

    assert all_ok, "One or more meshes failed strict watertight validation!"

    # --- Mechanical Clearance & Travel Range Verification ---
    print("\n--- MECHANICAL CLEARANCE & TRAVEL CHECK ---")
    wheel_flange_bot = AXLE_CENTER_Z - WHEEL_FLANGE_R
    wheel_flange_top = AXLE_CENTER_Z + WHEEL_FLANGE_R
    pinion_tip_closest_y = PINION_CENTER_Y - PINION_OUTER_R
    pinion_root_closest_y = PINION_CENTER_Y - PINION_ROOT_R

    checks = [
        ("Box X clearance per side", (BAY_LEN_X - BOX_OUTER_X) / 2.0, 0.4),
        ("Box Y clearance per side", (BAY_WID_Y - BOX_OUTER_Y) / 2.0, 0.4),
        ("Wheel flange bottom -> rail baseplate", wheel_flange_bot - RAIL_BASE_THICK_Z, 2.0),
        ("Wheel flange top -> axle mount bar", AXLE_MOUNT_BAR_BOT_Z - wheel_flange_top, 1.0),
        ("Axle mount tab bottom -> rail top", AXLE_MOUNT_BOTTOM_Z - RAIL_TOP_Z, 2.0),
        ("Pinion tip -> rack root radial clearance", pinion_tip_closest_y - RACK_ROOT_Y, 0.75),
        ("Rack tip -> pinion root radial clearance", pinion_root_closest_y - RACK_TIP_Y, 0.75),
        ("Motor cradle front -> rack tip Y clearance", 112.0 - RACK_TIP_Y, 3.5),
        ("Rack Z centered in pinion face (bottom margin)", FLATBED_BOTTOM_Z - (PINION_BOT_Z + PINION_COLLAR_THICK), 0.5),
        ("Rack Z centered in pinion face (top margin)", PINION_TOP_Z - FLATBED_TOP_Z, 0.5),
    ]
    for label, actual, expected in checks:
        assert actual > 0.25, f"Clearance violation: {label} = {actual:.3f} mm"
        print(f"  [OK] {label:<46s}: {actual:+.2f} mm (target {expected:+.2f} mm)")

    # Check 3-box alignment travel under center drop point X = 150 mm
    drop_x = RAIL_SECTION_LEN  # 150.0 mm
    for bay_idx in range(NUM_BAYS):
        bay_cx_local = LIP_WALL_THICK + bay_idx * (BAY_LEN_X + LIP_WALL_THICK) + BAY_LEN_X / 2.0
        trolley_x0 = drop_x - bay_cx_local
        trolley_x1 = trolley_x0 + FLATBED_LEN_X
        w_left = trolley_x0 + AXLE_X_POSITIONS[0] - WHEEL_FLANGE_R
        w_right = trolley_x0 + AXLE_X_POSITIONS[1] + WHEEL_FLANGE_R
        rack_margin_l = drop_x - trolley_x0
        rack_margin_r = trolley_x1 - drop_x
        assert w_left > RAIL_BUMPER_LEN + 10.0 and w_right < RAIL_TOTAL_LEN - RAIL_BUMPER_LEN - 10.0
        assert rack_margin_l >= 20.0 and rack_margin_r >= 20.0
        print(
            f"  [OK] Bay {bay_idx + 1} centered at X=150 mm -> trolley [{trolley_x0:5.1f}, {trolley_x1:5.1f}] | "
            f"wheels [{w_left:5.1f}, {w_right:5.1f}] | rack margins ({rack_margin_l:.1f}, {rack_margin_r:.1f}) mm"
        )

    # --- Build Full Assembled Scene (in world coordinates) for Visual Inspection ---
    print("\nRendering 3D inspection previews...")
    trolley_x = 75.0  # Centered (Bay 2 directly under X = 150 mm)

    # World-space meshes
    rail_l_w = build_rail_section(is_left=True)
    rail_r_w = build_rail_section(is_left=False)
    motor_mount_w = build_motor_mount_28byj48()
    motor_dummy_w = build_28byj48_dummy_mesh()

    # Flatbed in world space
    flatbed_w = translate_mesh(build_flatbed_with_rack(), trolley_x, 0.0, FLATBED_BOTTOM_Z)

    # 3 collector boxes seated inside the 3 bays
    boxes_w = []
    box_raw = build_collector_box()
    box_colors = [(239, 68, 68), (34, 197, 94), (59, 130, 246)]  # Red, Green, Blue (Cube, Sphere, Pyramid!)
    for i in range(NUM_BAYS):
        bx = trolley_x + LIP_WALL_THICK + i * (BAY_LEN_X + LIP_WALL_THICK) + BOX_CLEARANCE_PER_SIDE
        by = LIP_WALL_THICK + BOX_CLEARANCE_PER_SIDE
        bz = FLATBED_BOTTOM_Z + FLATBED_THICK_Z
        boxes_w.append((translate_mesh(box_raw, bx, by, bz), box_colors[i]))

    # 2 axle mounts flipped back into assembly orientation (gluing face up at Z = 27.5 mm)
    axle_mounts_w = []
    axle_rods_w = []
    wheels_w = []

    am_base = build_axle_mount()
    # Flip 180 deg around X so gluing face (Z=0) goes to Z_max, then shift Z_max -> FLATBED_BOTTOM_Z
    am_asm = rotate_mesh_x(am_base, 180.0)
    am_pts = am_asm.reshape(-1, 3)
    am_asm = translate_mesh(
        am_asm,
        -0.5 * (am_pts[:, 0].min() + am_pts[:, 0].max()),
        50.0 - 0.5 * (am_pts[:, 1].min() + am_pts[:, 1].max()),
        FLATBED_BOTTOM_Z - am_pts[:, 2].max(),
    )

    rod_base = build_axle_rod()
    r_pts = rod_base.reshape(-1, 3)
    rod_asm = translate_mesh(
        rod_base,
        -0.5 * (r_pts[:, 0].min() + r_pts[:, 0].max()),
        50.0 - 0.5 * (r_pts[:, 1].min() + r_pts[:, 1].max()),
        AXLE_CENTER_Z - 0.5 * (r_pts[:, 2].min() + r_pts[:, 2].max()),
    )

    # Wheel raw has flange at Z=0..2, tread at Z=2..8
    w_raw = build_wheel()
    # Wheel 1 (on Rail 1, Y=18): tread spans Y=15..21, inner flange spans Y=21..23
    # Rotate +90 deg around X maps (x, y, z) -> (x, -z, y): flange at Y=0..-2, tread at Y=-2..-8
    w1_asm = translate_mesh(rotate_mesh_x(w_raw, 90.0), 0.0, 23.0, AXLE_CENTER_Z)
    # Wheel 2 (on Rail 2, Y=82): inner flange spans Y=77..79, tread spans Y=79..85
    # Rotate -90 deg around X maps (x, y, z) -> (x, z, -y): flange at Y=0..2, tread at Y=2..8
    w2_asm = translate_mesh(rotate_mesh_x(w_raw, -90.0), 0.0, 77.0, AXLE_CENTER_Z)

    for ax in AXLE_X_POSITIONS:
        wx = trolley_x + ax
        axle_mounts_w.append(translate_mesh(am_asm, wx, 0.0, 0.0))
        axle_rods_w.append(translate_mesh(rod_asm, wx, 0.0, 0.0))
        wheels_w.append(translate_mesh(w1_asm, wx, 0.0, 0.0))
        wheels_w.append(translate_mesh(w2_asm, wx, 0.0, 0.0))

    # Pinion gear flipped collar-down in assembly (collar Z=25..27, teeth Z=27..33)
    pin_asm = rotate_mesh_x(build_pinion_gear(), 180.0)
    p_pts = pin_asm.reshape(-1, 3)
    pin_asm = translate_mesh(pin_asm, RAIL_SECTION_LEN, PINION_CENTER_Y, PINION_TOP_Z - p_pts[:, 2].max())

    # Assemble full colored scene
    scene_full: list[tuple[np.ndarray, tuple[int, int, int]]] = [
        (rail_l_w, (100, 116, 139)),       # Slate left rail
        (rail_r_w, (148, 163, 184)),       # Light slate right rail
        (motor_mount_w, (71, 85, 105)),    # Dark slate motor mount
        (motor_dummy_w, (180, 190, 200)),  # Silver 28BYJ-48 reference motor
        (flatbed_w, (245, 158, 11)),       # Amber flatbed + integrated rack
        (pin_asm, (234, 88, 12)),          # Orange pinion gear
    ]
    for am in axle_mounts_w:
        scene_full.append((am, (15, 118, 110)))   # Teal axle mounts
    for rd in axle_rods_w:
        scene_full.append((rd, (51, 65, 85)))     # Steel axle rods
    for wh in wheels_w:
        scene_full.append((wh, (30, 41, 59)))     # Dark wheels
    scene_full.extend(boxes_w)

    # Preview 1: Hero Isometric Assembly from the Rack & Pinion (+Y) side so EVERY feature is visible!
    img_iso = _rasterize_scene(
        scene_full, elev_deg=28, azim_deg=138, img_w=1280, img_h=820,
        title="Collector Trolley Prototype — Assembled Isometric View (Drive Side)",
        subtitle="300 mm interlocking rails | 150x100 mm flatbed + Mod-2 rack | 3x 50 mm boxes | 28BYJ-48 stepper & 16T pinion",
    )
    img_iso.save(preview_dir / "01_assembly_isometric.png")

    # Preview 2: 4-Panel Technical Inspection Sheet
    img_top = _rasterize_scene(
        scene_full, elev_deg=89.9, azim_deg=0, img_w=900, img_h=560,
        title="Top View (Rack & Pinion Mesh + 3 Bays + Dovetails)",
        subtitle="Rack teeth on +Y edge mesh cleanly with 16T pinion driven by 28BYJ-48 bridging the center rail joint",
    )
    img_end = _rasterize_scene(
        scene_full, elev_deg=0.0, azim_deg=-90, img_w=900, img_h=560,
        title="True End Elevation (Wheel Flanges, Rails, Axle Mount & Rack-Pinion Z-Alignment)",
        subtitle="Flanges ride inside 64 mm rails; 5 mm flatbed+rack (Z=27.5-32.5) sits centered inside pinion (Z=27-33)",
    )
    # Close-up of rack, pinion, motor mount & wheel/axle underside (no boxes so rack/pinion is super clear!)
    scene_mech = scene_full[:-len(boxes_w)]
    img_mech = _rasterize_scene(
        scene_mech, elev_deg=34, azim_deg=132, img_w=900, img_h=560,
        title="Mechanical View — Boxes Removed (Flatbed Bays, Rack/Pinion & Motor Mount)",
        subtitle="3 equal 46x94 mm bays with 3 mm lips | Mod-2.0 rack/pinion mesh | 28BYJ-48 cradle with rear wire slot",
    )
    # Print-bed layout preview of all 9 individual STL files side-by-side
    plate_scene = [
        (translate_mesh(flatbed_print, 0, 0, 0), (245, 158, 11)),
        (translate_mesh(box_print, 120, 0, 0), (59, 130, 246)),
        (translate_mesh(axle_mount_print, 170, 0, 0), (15, 118, 110)),
        (translate_mesh(axle_rod_print, 195, 0, 0), (51, 65, 85)),
        (translate_mesh(wheel_print, 225, -25, 0), (30, 41, 59)),
        (translate_mesh(pinion_print, 225, 25, 0), (234, 88, 12)),
        (translate_mesh(motor_mount_print, 125, -95, 0), (71, 85, 105)),
        (translate_mesh(rail_left_print, -10, -125, 0), (100, 116, 139)),
        (translate_mesh(rail_right_print, -10, -240, 0), (148, 163, 184)),
    ]
    img_plate = _rasterize_scene(
        plate_scene, elev_deg=48, azim_deg=-25, img_w=900, img_h=560,
        title="All 9 Separate STL Parts (Print Orientations)",
        subtitle="Every part sits flat on Z=0 for support-free FDM printing & clean Tinkercad import",
    )

    # Combine 4 technical views into a single 1800x1120 inspection sheet
    sheet = Image.new("RGB", (1800, 1120), (226, 232, 240))
    sheet.paste(img_top, (0, 0))
    sheet.paste(img_end, (900, 0))
    sheet.paste(img_mech, (0, 560))
    sheet.paste(img_plate, (900, 560))
    sheet.save(preview_dir / "02_technical_views.png")

    # Save manifest JSON
    manifest = {
        "units": "mm",
        "parts": [
            {
                "file": v.name,
                "print_qty": qty,
                "triangles": v.num_triangles,
                "file_bytes": v.file_bytes,
                "bbox_mm": list(v.bbox_mm),
                "volume_cm3": v.volume_cm3,
                "watertight": v.watertight,
            }
            for (_, _, qty), v in zip(parts_export, validations)
        ],
    }
    (stl_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nDone! Wrote 9 STL files to {stl_dir} and preview images to {preview_dir}")


if __name__ == "__main__":
    main()
