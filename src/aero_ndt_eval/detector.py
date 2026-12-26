"""Inspectable, zero-dependency nominal-baseline NDT anomaly scorer.

Extracts 4 physically grounded surface-inspection statistics per patch:
1. ``dark_tail``: contrast between median-like mean and 5th-percentile dark tail
   (sensitive to cracks and porosity voids).
2. ``max_grad``: 98th-percentile directional finite-difference magnitude
   (sensitive to sharp crack edges and porosity rims).
3. ``block_contrast``: worst-case 4x4 sub-block darkness deficit relative to patch mean
   (sensitive to broad delamination shadows and clustered voids).
4. ``global_std``: overall patch intensity dispersion.

Fitted strictly on ``train`` nominal patches (z-score standardization against
train nominal mean/std) so calibration and test splits never leak into fitting.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

from .synthetic_ndt import SamplePatch

FEATURE_NAMES: Tuple[str, ...] = ("dark_tail", "max_grad", "block_contrast", "global_std")


def extract_patch_features(pixels: Sequence[Sequence[float]]) -> Tuple[float, float, float, float]:
    """Compute the 4 deterministic surface-inspection features for a grayscale patch."""
    h = len(pixels)
    w = len(pixels[0])
    flat = [v for row in pixels for v in row]
    n = len(flat)
    mean = sum(flat) / n
    var = sum((v - mean) ** 2 for v in flat) / max(1, n)
    global_std = math.sqrt(var)

    sorted_flat = sorted(flat)
    p05 = sorted_flat[max(0, int(0.05 * (n - 1)))]
    dark_tail = max(0.0, mean - p05)

    grads: List[float] = []
    for r in range(h - 1):
        row = pixels[r]
        nxt = pixels[r + 1]
        for c in range(w - 1):
            gx = abs(row[c + 1] - row[c])
            gy = abs(nxt[c] - row[c])
            grads.append(gx if gx >= gy else gy)
    grads.sort()
    max_grad = grads[int(0.98 * (len(grads) - 1))] if grads else 0.0

    block = 4
    worst_deficit = 0.0
    for r0 in range(0, h - block + 1, block):
        for c0 in range(0, w - block + 1, block):
            b_sum = 0.0
            for r in range(r0, r0 + block):
                for c in range(c0, c0 + block):
                    b_sum += pixels[r][c]
            b_mean = b_sum / (block * block)
            deficit = mean - b_mean
            if deficit > worst_deficit:
                worst_deficit = deficit

    return (dark_tail, max_grad, worst_deficit, global_std)


class NominalBaselineDetector:
    """One-class nominal baseline scorer fitted strictly on nominal training patches."""

    def __init__(self) -> None:
        self._means: Tuple[float, ...] | None = None
        self._stds: Tuple[float, ...] | None = None

    def fit(self, train_samples: Sequence[SamplePatch]) -> "NominalBaselineDetector":
        if not train_samples:
            raise ValueError("train_samples must not be empty")
        if any(s.is_defect for s in train_samples):
            raise ValueError("NominalBaselineDetector.fit requires nominal-only training samples")

        feats = [extract_patch_features(s.pixels) for s in train_samples]
        k = len(FEATURE_NAMES)
        means: List[float] = []
        stds: List[float] = []
        for j in range(k):
            col = [row[j] for row in feats]
            mu = sum(col) / len(col)
            var = sum((x - mu) ** 2 for x in col) / max(1, len(col))
            means.append(mu)
            stds.append(max(math.sqrt(var), 1e-4))
        self._means = tuple(means)
        self._stds = tuple(stds)
        return self

    def score_patch(self, sample: SamplePatch) -> float:
        """Return a non-negative anomaly score (higher = more anomalous)."""
        if self._means is None or self._stds is None:
            raise RuntimeError("Detector must be fitted before scoring")
        feats = extract_patch_features(sample.pixels)
        # Positive-part RMS z-score: only deviations above nominal defect signatures contribute.
        pos_z2 = 0.0
        for x, mu, sd in zip(feats, self._means, self._stds):
            z = max(0.0, (x - mu) / sd)
            pos_z2 += z * z
        score = math.sqrt(pos_z2 / len(feats))
        if not math.isfinite(score):
            raise ValueError(f"Non-finite anomaly score for sample {sample.sample_id!r}")
        return round(score, 6)

    def score_many(self, samples: Sequence[SamplePatch]) -> List[float]:
        return [self.score_patch(s) for s in samples]

    def summary(self) -> Dict[str, Dict[str, float]]:
        if self._means is None or self._stds is None:
            raise RuntimeError("Detector not fitted")
        return {
            name: {"mean": round(mu, 6), "std": round(sd, 6)}
            for name, mu, sd in zip(FEATURE_NAMES, self._means, self._stds)
        }
