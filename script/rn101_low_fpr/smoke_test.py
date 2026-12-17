"""Test the low-FPR rules on deterministic, artificial scores without reading user data."""

import numpy as np
from stats import empirical, fixed, boot, exact


def main():
    # At a one-FP budget the highest pair of tied negative scores must both stay out.
    positives = np.array([1.0, 0.9, 0.9, 0.6, 0.1])
    negatives = np.r_[0.9, 0.9, np.zeros(9998)]
    auc, points = empirical(positives, negatives)
    direct = (positives[:, None] > negatives).mean() + 0.5 * (
        positives[:, None] == negatives
    ).mean()
    assert np.isclose(auc, direct)
    assert [r["cap"] for r in points] == [1, 10, 100, 500, 1000]
    assert (points[0]["TP"], points[0]["FP"]) == (1, 0)
    assert (points[1]["TP"], points[1]["FP"]) == (5, 2)
    _, unresolved = empirical(positives, np.array([1.0, 0.7, 0.4, 0.1]))
    assert unresolved[0]["cap"] == 0 and np.isposinf(unresolved[0]["cut"])
    # Fixed cutoffs use a strict comparison, including when positive and calibration scores tie.
    fixed_points = fixed(positives, negatives, np.r_[0.9, 0.9, np.zeros(1998)])
    first = fixed_points[0]
    assert first["rule"] == ">" and first["cut"] == 0.9
    assert first["TP"] == 1 and first["FP"] == 0
    assert 0.0001 < first["FPRupper95"] < 0.0003
    assert exact(0, 10000)[0] == 0 and first["zeroFP_min_n"] == 29956
    limits, sd = boot(positives, negatives[:15])
    assert limits.shape == (2, 7) and sd.shape == (7,) and np.isfinite(limits).all()
    assert (limits[0] <= limits[1]).all() and (sd >= 0).all()
    print("PASS: grouped ROC ties, budgets, calibration, exact bounds and bootstrap")


if __name__ == "__main__":
    main()
