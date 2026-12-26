"""Deterministic 100% synthetic aerospace NDT surface-inspection patch generator.

Generates grayscale surface patches (32x32 float grid in [0.0, 1.0]) covering:
- nominal: machined metallic grain + subtle periodic tool-path texture
- crack: narrow dark linear/jagged discontinuity with sharp directional gradient
- porosity: clustered low-intensity circular micro-voids
- delamination: broad low-frequency dark subsurface shadow with edge halo

All splits are strictly partitioned by ``panel_id`` so patches from the same
synthetic inspection panel never cross between train, calibration, and test.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import random
from typing import Dict, Iterable, List, Sequence, Tuple

DEFECT_CLASSES: Tuple[str, ...] = ("crack", "porosity", "delamination")
ALL_CLASSES: Tuple[str, ...] = ("nominal",) + DEFECT_CLASSES


@dataclass(frozen=True)
class SamplePatch:
    """One synthetic NDT surface patch with full provenance metadata."""

    sample_id: str
    panel_id: str
    split: str
    label: str  # "nominal" | "crack" | "porosity" | "delamination"
    is_defect: bool
    perturbation: str  # "none" | "blur" | "illumination" | "rotation" | "combined_ood"
    severity: float  # 0.0 for nominal, (0, 1] for defects
    pixels: Tuple[Tuple[float, ...], ...]  # H x W in [0.0, 1.0]


def _clamp01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _generate_nominal_grid(rng: random.Random, size: int) -> List[List[float]]:
    base = rng.uniform(0.62, 0.72)
    grain_freq = rng.uniform(0.45, 0.85)
    phase = rng.uniform(0.0, math.tau)
    grid: List[List[float]] = []
    for r in range(size):
        row_wave = 0.025 * math.sin(r * grain_freq + phase)
        row: List[float] = []
        for c in range(size):
            noise = rng.gauss(0.0, 0.018)
            row.append(_clamp01(base + row_wave + noise))
        grid.append(row)
    return grid


def _inject_crack(grid: List[List[float]], rng: random.Random, severity: float) -> None:
    size = len(grid)
    depth = 0.22 + 0.30 * severity
    horizontal = rng.random() < 0.5
    pos = rng.randint(size // 4, (3 * size) // 4)
    start = rng.randint(2, size // 4)
    end = rng.randint((3 * size) // 4, size - 2)
    for step in range(start, end):
        pos = max(1, min(size - 2, pos + rng.choice((-1, 0, 0, 1))))
        if horizontal:
            grid[pos][step] = _clamp01(grid[pos][step] - depth)
            grid[pos + 1][step] = _clamp01(grid[pos + 1][step] - depth * 0.35)
        else:
            grid[step][pos] = _clamp01(grid[step][pos] - depth)
            grid[step][pos + 1] = _clamp01(grid[step][pos + 1] - depth * 0.35)


def _inject_porosity(grid: List[List[float]], rng: random.Random, severity: float) -> None:
    size = len(grid)
    n_voids = rng.randint(3, 6)
    depth = 0.24 + 0.28 * severity
    cx0 = rng.randint(6, size - 7)
    cy0 = rng.randint(6, size - 7)
    for _ in range(n_voids):
        vr = max(2, min(size - 3, cx0 + rng.randint(-5, 5)))
        vc = max(2, min(size - 3, cy0 + rng.randint(-5, 5)))
        rad = rng.uniform(1.1, 2.2)
        for r in range(max(0, vr - 3), min(size, vr + 4)):
            for c in range(max(0, vc - 3), min(size, vc + 4)):
                dist = math.hypot(r - vr, c - vc)
                if dist <= rad:
                    falloff = 1.0 - (dist / (rad + 1e-6)) * 0.45
                    grid[r][c] = _clamp01(grid[r][c] - depth * falloff)


def _inject_delamination(grid: List[List[float]], rng: random.Random, severity: float) -> None:
    size = len(grid)
    cr = rng.randint(size // 3, (2 * size) // 3)
    cc = rng.randint(size // 3, (2 * size) // 3)
    rad_r = rng.uniform(4.5, 7.5)
    rad_c = rng.uniform(4.5, 7.5)
    depth = 0.14 + 0.18 * severity
    for r in range(size):
        for c in range(size):
            norm = math.hypot((r - cr) / rad_r, (c - cc) / rad_c)
            if norm <= 1.0:
                grid[r][c] = _clamp01(grid[r][c] - depth * (1.0 - 0.35 * norm * norm))
            elif norm <= 1.25:
                grid[r][c] = _clamp01(grid[r][c] + 0.03 * severity)


def apply_perturbation(
    grid: Sequence[Sequence[float]],
    perturbation: str,
    rng: random.Random,
) -> List[List[float]]:
    """Apply deterministic OOD optical/inspection perturbations."""
    size = len(grid)
    out = [list(row) for row in grid]

    if perturbation in ("blur", "combined_ood"):
        blurred = [[0.0] * size for _ in range(size)]
        for r in range(size):
            for c in range(size):
                acc = 0.0
                cnt = 0
                for dr in (-1, 0, 1):
                    rr = r + dr
                    if 0 <= rr < size:
                        for dc in (-1, 0, 1):
                            cc = c + dc
                            if 0 <= cc < size:
                                acc += out[rr][cc]
                                cnt += 1
                blurred[r][c] = acc / cnt
        out = blurred

    if perturbation in ("illumination", "combined_ood"):
        gain = rng.uniform(0.78, 1.18)
        bias = rng.uniform(-0.10, 0.08)
        slope_r = rng.uniform(-0.08, 0.08) / max(1, size)
        slope_c = rng.uniform(-0.08, 0.08) / max(1, size)
        for r in range(size):
            for c in range(size):
                val = out[r][c] * gain + bias + slope_r * r + slope_c * c
                out[r][c] = _clamp01(val)

    if perturbation in ("rotation", "combined_ood"):
        turns = rng.choice((1, 2, 3))
        for _ in range(turns):
            out = [[out[size - 1 - c][r] for c in range(size)] for r in range(size)]

    return out


def _make_split(
    split_name: str,
    n_nominal: int,
    n_per_defect: int,
    panel_prefix: str,
    perturbation: str,
    rng: random.Random,
    patch_size: int,
) -> List[SamplePatch]:
    samples: List[SamplePatch] = []
    idx = 0

    for i in range(n_nominal):
        panel_id = f"{panel_prefix}-P{(i // 4):03d}"
        grid = _generate_nominal_grid(rng, patch_size)
        if perturbation != "none":
            grid = apply_perturbation(grid, perturbation, rng)
        samples.append(
            SamplePatch(
                sample_id=f"{split_name}-{idx:04d}",
                panel_id=panel_id,
                split=split_name,
                label="nominal",
                is_defect=False,
                perturbation=perturbation,
                severity=0.0,
                pixels=tuple(tuple(round(v, 5) for v in row) for row in grid),
            )
        )
        idx += 1

    for defect in DEFECT_CLASSES:
        for i in range(n_per_defect):
            panel_id = f"{panel_prefix}-{defect[:2].upper()}{(i // 4):03d}"
            severity = round(rng.uniform(0.35, 1.0), 4)
            grid = _generate_nominal_grid(rng, patch_size)
            if defect == "crack":
                _inject_crack(grid, rng, severity)
            elif defect == "porosity":
                _inject_porosity(grid, rng, severity)
            else:
                _inject_delamination(grid, rng, severity)
            if perturbation != "none":
                grid = apply_perturbation(grid, perturbation, rng)
            samples.append(
                SamplePatch(
                    sample_id=f"{split_name}-{idx:04d}",
                    panel_id=panel_id,
                    split=split_name,
                    label=defect,
                    is_defect=True,
                    perturbation=perturbation,
                    severity=severity,
                    pixels=tuple(tuple(round(v, 5) for v in row) for row in grid),
                )
            )
            idx += 1

    return samples


def build_disjoint_dataset(
    seed: int = 20261226,
    patch_size: int = 32,
    n_train_nominal: int = 120,
    n_cal_nominal: int = 80,
    n_cal_per_defect: int = 30,
    n_test_nominal: int = 80,
    n_test_per_defect: int = 30,
) -> Dict[str, List[SamplePatch]]:
    """Build deterministic panel-disjoint train, calibration, ID test, and OOD test splits."""
    rng = random.Random(seed)
    splits: Dict[str, List[SamplePatch]] = {
        "train": _make_split("train", n_train_nominal, 0, "TR", "none", rng, patch_size),
        "cal": _make_split("cal", n_cal_nominal, n_cal_per_defect, "CA", "none", rng, patch_size),
        "test_id": _make_split("test_id", n_test_nominal, n_test_per_defect, "ID", "none", rng, patch_size),
        "test_ood_blur": _make_split("test_ood_blur", n_test_nominal, n_test_per_defect, "OB", "blur", rng, patch_size),
        "test_ood_illumination": _make_split(
            "test_ood_illumination", n_test_nominal, n_test_per_defect, "OI", "illumination", rng, patch_size
        ),
        "test_ood_rotation": _make_split(
            "test_ood_rotation", n_test_nominal, n_test_per_defect, "OR", "rotation", rng, patch_size
        ),
        "test_ood_combined": _make_split(
            "test_ood_combined", n_test_nominal, n_test_per_defect, "OC", "combined_ood", rng, patch_size
        ),
    }
    verify_disjoint_panels(splits)
    return splits


def verify_disjoint_panels(splits: Dict[str, Iterable[SamplePatch]]) -> None:
    """Assert zero panel_id overlap across all dataset splits (anti-leakage DQ gate)."""
    seen: Dict[str, str] = {}
    for split_name, samples in splits.items():
        for sample in samples:
            prev = seen.get(sample.panel_id)
            if prev is not None and prev != split_name:
                raise ValueError(
                    f"Panel leakage detected: panel_id={sample.panel_id!r} "
                    f"present in both {prev!r} and {split_name!r}"
                )
            seen[sample.panel_id] = split_name


def dataset_fingerprint(splits: Dict[str, Sequence[SamplePatch]]) -> str:
    """Deterministic SHA-256 fingerprint of split IDs, panels, labels, and pixel stats."""
    h = hashlib.sha256()
    for split_name in sorted(splits):
        for s in splits[split_name]:
            mean_val = sum(sum(r) for r in s.pixels) / (len(s.pixels) * len(s.pixels[0]))
            line = f"{split_name}|{s.sample_id}|{s.panel_id}|{s.label}|{s.perturbation}|{mean_val:.6f}\n"
            h.update(line.encode("utf-8"))
    return h.hexdigest()
