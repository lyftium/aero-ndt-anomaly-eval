"""Split-conformal FN risk control and fail-closed selective abstention for NDT.

Safety-critical aerospace NDT has asymmetric error costs:
- A False Negative (passing a defective part as nominal) is safety-critical.
- Escalating an uncertain patch to a certified NDT inspector (abstention) is safe.

Given calibration scores on held-out defects (S_def, size n_def) and nominal
patches (S_nom, size n_nom):
- ``q_def_low`` is the finite-sample lower conformal quantile on S_def at risk
  level ``alpha_fn``: k_low = floor((n_def + 1) * alpha_fn). Any score <= q_def_low
  satisfies P(defect passes) <= alpha_fn under exchangeability.
- ``q_nom_high`` is the finite-sample upper conformal quantile on S_nom at risk
  level ``alpha_fp``: k_high = ceil((n_nom + 1) * (1 - alpha_fp)). Any score >= q_nom_high
  satisfies P(nominal rejected) <= alpha_fp under exchangeability.
- Safe 3-way triage bands:
    * ``tau_low = min(q_def_low, q_nom_high)`` (auto-pass ceiling, disabled if
      n_def < min_cal_defects, k_low <= 0, or q_def_low <= min(S_nom) inversion)
    * ``tau_high = max(q_def_low, q_nom_high)`` (auto-reject floor)
    * score >= tau_high -> REJECT_DEFECT
    * auto_pass_enabled and score <= tau_low -> PASS_NOMINAL
    * otherwise (gap/overlap band or non-finite score) -> ABSTAIN_HUMAN_NDT
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Dict, Sequence, Tuple

DECISION_PASS = "PASS_NOMINAL"
DECISION_REJECT = "REJECT_DEFECT"
DECISION_ABSTAIN = "ABSTAIN_HUMAN_NDT"


@dataclass(frozen=True)
class ConformalThresholds:
    alpha_fn: float
    alpha_fp: float
    tau_low: float
    tau_high: float
    n_cal_defects: int
    n_cal_nominal: int
    auto_pass_enabled: bool
    finite_sample_fn_bound: float

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        if not math.isfinite(self.tau_low):
            d["tau_low"] = None
        if not math.isfinite(self.tau_high):
            d["tau_high"] = None
        return d


@dataclass(frozen=True)
class SplitMetrics:
    split: str
    n_total: int
    n_defects: int
    n_nominal: int
    n_pass: int
    n_reject: int
    n_abstain: int
    false_negatives: int
    false_positives: int
    fn_rate: float
    fn_rate_ci95: Tuple[float, float]
    fp_rate: float
    fp_rate_ci95: Tuple[float, float]
    abstention_rate: float
    auto_decision_coverage: float
    defect_recall_incl_abstain: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 1.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return (round(max(0.0, center - margin), 6), round(min(1.0, center + margin), 6))


def calibrate_split_conformal(
    cal_scores: Sequence[float],
    cal_is_defect: Sequence[bool],
    alpha_fn: float = 0.05,
    alpha_fp: float = 0.05,
    min_cal_defects: int = 20,
) -> ConformalThresholds:
    """Calibrate split-conformal triage thresholds with strict finite-sample FN bound."""
    if len(cal_scores) != len(cal_is_defect) or not cal_scores:
        raise ValueError("cal_scores and cal_is_defect must be non-empty and equal length")
    if not (0.0 < alpha_fn < 0.5 and 0.0 < alpha_fp < 0.5):
        raise ValueError("alpha_fn and alpha_fp must be in (0, 0.5)")
    if any(not math.isfinite(s) for s in cal_scores):
        raise ValueError("All calibration scores must be finite")

    def_scores = sorted(s for s, d in zip(cal_scores, cal_is_defect) if d)
    nom_scores = sorted(s for s, d in zip(cal_scores, cal_is_defect) if not d)
    n_def = len(def_scores)
    n_nom = len(nom_scores)
    if n_def == 0 or n_nom == 0:
        raise ValueError("Calibration split must contain both defective and nominal samples")

    k_high = min(n_nom, max(1, math.ceil((n_nom + 1) * (1.0 - alpha_fp))))
    q_nom_high = nom_scores[k_high - 1]

    k_low = math.floor((n_def + 1) * alpha_fn)
    if n_def < min_cal_defects or k_low <= 0:
        return ConformalThresholds(
            alpha_fn=alpha_fn,
            alpha_fp=alpha_fp,
            tau_low=float("-inf"),
            tau_high=q_nom_high,
            n_cal_defects=n_def,
            n_cal_nominal=n_nom,
            auto_pass_enabled=False,
            finite_sample_fn_bound=0.0,
        )

    q_def_low = def_scores[k_low - 1]
    # Fail closed if defects score at or below the lowest nominal sample (inverted/uninformative scorer).
    if q_def_low <= nom_scores[0]:
        return ConformalThresholds(
            alpha_fn=alpha_fn,
            alpha_fp=alpha_fp,
            tau_low=float("-inf"),
            tau_high=max(q_nom_high, q_def_low),
            n_cal_defects=n_def,
            n_cal_nominal=n_nom,
            auto_pass_enabled=False,
            finite_sample_fn_bound=0.0,
        )

    tau_low = min(q_def_low, q_nom_high)
    tau_high = max(q_def_low, q_nom_high)
    auto_pass_enabled = tau_low < tau_high
    finite_bound = min(1.0, k_low / (n_def + 1)) if auto_pass_enabled else 0.0
    return ConformalThresholds(
        alpha_fn=alpha_fn,
        alpha_fp=alpha_fp,
        tau_low=tau_low if auto_pass_enabled else float("-inf"),
        tau_high=tau_high,
        n_cal_defects=n_def,
        n_cal_nominal=n_nom,
        auto_pass_enabled=auto_pass_enabled,
        finite_sample_fn_bound=round(finite_bound, 6),
    )


def decide_triage(score: float, thresholds: ConformalThresholds) -> str:
    """Apply fail-closed 3-way NDT triage policy."""
    if not math.isfinite(score):
        return DECISION_ABSTAIN
    if score >= thresholds.tau_high:
        return DECISION_REJECT
    if thresholds.auto_pass_enabled and score <= thresholds.tau_low:
        return DECISION_PASS
    return DECISION_ABSTAIN


def evaluate_split(
    split_name: str,
    scores: Sequence[float],
    is_defect: Sequence[bool],
    thresholds: ConformalThresholds,
) -> SplitMetrics:
    """Evaluate conformal triage decisions on a scored split."""
    if len(scores) != len(is_defect) or not scores:
        raise ValueError("scores and is_defect must be non-empty and equal length")

    n_pass = n_reject = n_abstain = 0
    fn = fp = 0
    n_def = sum(1 for d in is_defect if d)
    n_nom = len(is_defect) - n_def

    for s, d in zip(scores, is_defect):
        decision = decide_triage(s, thresholds)
        if decision == DECISION_PASS:
            n_pass += 1
            if d:
                fn += 1
        elif decision == DECISION_REJECT:
            n_reject += 1
            if not d:
                fp += 1
        else:
            n_abstain += 1

    n_total = len(scores)
    fn_rate = fn / n_def if n_def else 0.0
    fp_rate = fp / n_nom if n_nom else 0.0
    abstention_rate = n_abstain / n_total
    coverage = (n_pass + n_reject) / n_total
    recall_safe = (n_def - fn) / n_def if n_def else 1.0

    return SplitMetrics(
        split=split_name,
        n_total=n_total,
        n_defects=n_def,
        n_nominal=n_nom,
        n_pass=n_pass,
        n_reject=n_reject,
        n_abstain=n_abstain,
        false_negatives=fn,
        false_positives=fp,
        fn_rate=round(fn_rate, 6),
        fn_rate_ci95=wilson_ci(fn, n_def),
        fp_rate=round(fp_rate, 6),
        fp_rate_ci95=wilson_ci(fp, n_nom),
        abstention_rate=round(abstention_rate, 6),
        auto_decision_coverage=round(coverage, 6),
        defect_recall_incl_abstain=round(recall_safe, 6),
    )
