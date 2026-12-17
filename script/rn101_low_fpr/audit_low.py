"""Cross-check actual ROC points and calibrated CIs against the attached reference functions."""

import math
import numpy as np
from scipy.stats import binom, binomtest
from sklearn.metrics import roc_curve
from pool import P, Q, TAGS, digest, dump, load, save
from stats import ALPHAS, F, L, M, S, sets
import ast, zipfile, hashlib, inspect
from types import SimpleNamespace
from archive import KIT

REFERENCE_SHA256 = "69db8227443a7a5d2c79db7a8aa8375f7f61430fdd22c71990c1270ae0e134d7"


def reference():
    with zipfile.ZipFile(KIT) as f:
        src = f.read("CLIP_Low_FPR_Uncertainty_Kit/low_fpr_uncertainty.py")
    if hashlib.sha256(src).hexdigest() != REFERENCE_SHA256:
        raise ValueError(
            "Unexpected uncertainty kit source digest. Review the new reference before using it."
        )
    allow = {
        "empirical_roc_points",
        "counts_at_threshold",
        "add_fixed_threshold_intervals",
        "exact_interval",
        "one_sided_upper",
        "zero_event_minimum",
        "calibrate_threshold",
        "np_exceedance_budget",
    }
    nodes = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in allow]
    env = dict(np=np, math=math, binom=binom, binomtest=binomtest, roc_curve=roc_curve)
    assert len(nodes) == len(allow)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<kit-verified-statistics>", "exec"), env)
    return SimpleNamespace(**{k: env[k] for k in allow})


def main():
    kit = reference()

    def keys(r):
        return (r["protocol"], r["table"] + "_" + r["model"], r["attack"], float(r["target"]))

    emp = {keys(r): r for r in load(Q / "empirical.csv")}
    cal = {keys(r): r for r in load(Q / "calibrated.csv")}
    assert len(emp) == len(cal) == 280
    ids = load(Q / "image_index.csv")
    for nm in ["uid", "sha", "caption", "url", "thumb"]:
        assert len(ids) == len(set(v[nm] for v in ids))
    rows = []
    for prot, tag, a in sorted(set(k[:3] for k in emp)):
        val = (
            np.load(Q / (tag + ".npy"))[:, int(a == "WSA")]
            if prot != F
            else np.load(Q / (tag + "_refit.npy")).astype(float)
        )
        pos, neg, cv = sets(prot)
        z = val[np.r_[pos, neg]]
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        cut = kit.empirical_roc_points(y, z, ALPHAS)
        for d in cut:
            q = d["nominal_FPR"]
            e = emp[prot, tag, a, q]
            c = cal[prot, tag, a, q]
            assert float(e["cut"]) == d["threshold"]
            f = kit.calibrate_threshold(val[cv], q)
            assert f["threshold"] == float(c["cut"])
            sc = kit.add_fixed_threshold_intervals(
                kit.counts_at_threshold(y, z, f["threshold"]), 0.95
            )
            for m in ["TP", "FP", "TN", "FN"]:
                assert int(e[m]) == d[m] and int(c[m]) == sc[m]
            for m, k in [
                ("FPRlo", "FPR_CI_low"),
                ("FPRhi", "FPR_CI_high"),
                ("FPRupper95", "FPR_one_sided_upper"),
                ("TPRlo", "TPR_CI_low"),
                ("TPRhi", "TPR_CI_high"),
            ]:
                assert abs(float(c[m]) - sc[k]) < 1e-12
            rows.append(
                dict(
                    protocol=prot,
                    tag=tag,
                    attack=a,
                    FPR=q,
                    empirical_counts_match=True,
                    calibration_threshold_match=True,
                    fixed_counts_match=True,
                    intervals_match=True,
                )
            )
    dump(Q / "kit_checks.csv", rows)
    assert len(rows) == 280
    (n_boot,) = {int(r["N_boot"]) for r in emp.values()}
    audit = dict(
        kit_sha256=digest(KIT),
        n_empirical_points=len(rows),
        n_calibrated_points=len(rows),
        all_matched=True,
        master_units=len(ids),
        FPR_001_min_0FP=kit.zero_event_minimum(0.0001),
        n_boot=n_boot,
    )
    save(P / "verification.json", audit)
    print(audit)
    # Row-aligned score exports. Split labels, not per-record training certificates.
    vectors = {}
    for tag in TAGS:
        v = np.load(Q / (tag + ".npy"))
        vectors[tag + "_CSA"] = v[:, 0]
        vectors[tag + "_WSA"] = v[:, 1]
        vectors[tag + "_WSA_refit"] = np.load(Q / (tag + "_refit.npy"))
    for mode in [M, S, L]:
        p, n, c = sets(mode)
        zz = dict(positive=p, negative=n, calibration_negative=c)
        save(Q / ("index_" + mode + ".json"), {k: s.tolist() for k, s in zz.items()})
        if mode == M:
            dump(
                Q / "Official_scores.csv",
                (
                    dict(
                        sample_id=ids[j]["uid"],
                        label=int(g == "positive"),
                        pool="calibration" if g == "calibration_negative" else "test",
                        image_sha256=ids[j]["sha"],
                        **{key: float(v[j]) for key, v in vectors.items()},
                    )
                    for g, ix in zz.items()
                    for j in ix
                ),
            )


if __name__ == "__main__":
    main()
