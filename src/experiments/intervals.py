"""Split-conformal intervals: prediction +/- q, q taken from calibration residuals only."""
import numpy as np

from . import config


def halfwidth(y, p):
    r = np.sort(np.abs(y - p))
    return float(r[min(len(r) - 1, int(np.ceil((len(r) + 1) * (1 - config.ALPHA))) - 1)])


def evaluate(y, pred, categories, calibration, test):
    """Half-width from the calibration MOFs; coverage and width on the test MOFs."""
    q = halfwidth(y[calibration], pred[calibration])
    covered = np.abs(y[test] - pred[test]) <= q
    out = {"coverage_90": float(covered.mean()), "width_90_A": 2 * q}
    for c in ("nonporous", "small", "medium", "large"):
        mask = categories[test] == c
        out[f"coverage_{c}"] = float(covered[mask].mean()) if mask.any() else float("nan")
    return out
