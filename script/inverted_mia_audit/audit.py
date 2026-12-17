"""Recompute inversion using exact binary complement, score negation and a held-out policy."""

import json
import numpy as np
from settings import (
    ATT,
    SCORES_DIR,
    CLIP,
    FPRS,
    G,
    METRICS,
    MODES,
    OPEN,
    OUTPUT_DIR,
    TABLES_DIR,
    PROJECT_ROOT,
    SEEDS,
    TASKS,
    dump,
    model,
    models,
    read,
    save,
    sha,
)
import ast, time, collections
from typing import Dict
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, roc_curve, auc
from scipy.stats import t as student
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor

B = 2000


def functions(path, want):
    src = path.read_text()
    nodes = [v for v in ast.parse(src).body if isinstance(v, ast.FunctionDef) and v.name in want]
    assert len(nodes) == len(want)
    scope = dict(
        accuracy_score=accuracy_score,
        balanced_accuracy_score=balanced_accuracy_score,
        np=np,
        roc_auc_score=roc_auc_score,
        roc_curve=roc_curve,
        auc=auc,
        Dict=Dict,
    )
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return scope


def source_env():
    global kit, op, clip
    h = SCORES_DIR / "inverted_mia_eval.py"
    assert sha(h) == "fd4b23a2e1edadb334116a9e38f8f866dee05b31f59e27d4b790f023423c406a"
    sources = json.loads((OUTPUT_DIR / "sources.json").read_text())

    def get(f):
        v = next(r for n, r in sources.items() if n.endswith(str(f.relative_to(PROJECT_ROOT))))
        assert v == sha(f)
        return f

    kit = functions(h, ["evaluate", "score_metrics", "hard_metrics", "calibrate"])["evaluate"]
    op = functions(get(OPEN), ["calculate_metrics"])["calculate_metrics"]
    clip = functions(get(CLIP), ["sweep"])["sweep"]


@lru_cache(maxsize=12)
def ids(name):
    rows = read(SCORES_DIR / name)
    assert len({r["id"] for r in rows}) == len({r["sha256"] for r in rows}) == len(rows)
    n = (len(rows) - 2000) // 2
    assert n in [5000, 10000]
    y = np.array([int(r["y_true"]) for r in rows])
    assert np.array_equal(y, np.r_[np.ones(n), np.zeros(n), np.ones(1000), np.zeros(1000)])
    assert [r["split"] for r in rows] == ["test"] * (2 * n) + ["calibration"] * 2000
    return np.array([r["id"] for r in rows]), y


def count_rows(z, y, pred, sign, cut, rule):
    n = int(y.sum())
    assert len(y) == 2 * n
    s = sign * z
    tp = int(pred[:n].sum())
    fp = int(pred[n:].sum())
    fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
    p = np.rint(tpr * n).astype(int)
    q = np.rint(fpr * n).astype(int)
    orig = dict(
        MIAcc=(n + tp - fp) / (2 * n),
        AUC=float(auc(fpr, tpr)),
        BA=0.5 * (1 + tp / n - fp / n),
        FixedTPR=tp / n,
        FixedFPR=fp / n,
        Advantage=(tp - fp) / n,
        TP=tp,
        FP=fp,
        FN=n - tp,
        TN=n - fp,
        Sign=sign,
        Threshold=cut,
        Decision=rule,
    )
    for l, b in FPRS.items():
        cap = n * b // 10000
        j = q.searchsorted(cap, side="right") - 1
        assert (s[:n] >= thr[j]).sum() == p[j] and (s[n:] >= thr[j]).sum() == q[j]
        orig.update(
            {
                "TPR" + l: p[j] / n,
                "FP" + l: q[j],
                "TP" + l: p[j],
                "FPR" + l: q[j] / n,
                "Cut" + l: thr[j],
            }
        )
    return orig


def one(meta, scores):
    u, y = ids(meta["Index"])
    m = len(y) - 2000
    assert np.isfinite(scores).all() and len(scores) == len(y)
    test = dict(sample_id=u[:m], y_true=y[:m], score=scores[:m], pred=None)
    c = dict(sample_id=u[m:], y_true=y[m:], score=scores[m:], pred=None)
    out = kit(test, c, 0.5)
    policy = out["calibrated_attack"]["policy"]
    sign = int(policy["score_sign"])
    tau = float(policy["threshold"])
    y = y[:m]
    s = scores[:m]
    ori = s >= 0.5
    a = count_rows(s, y, ori, 1, 0.5, "s >= 0.5")
    b = count_rows(s, y, ~ori, -1, -0.5, "-s > -0.5")
    d = count_rows(s, y, sign * s >= tau, sign, tau, "sign*s >= cut")
    assert all(abs(a[k] + b[k] - 1) < 1e-12 for k in ["MIAcc", "BA", "AUC", "FixedTPR", "FixedFPR"])
    for r, expect, hard in [
        (a, out["original"], out["original"]),
        (b, out["inverted"], out["inverted"]),
        (
            d,
            out["calibrated_attack"]["test_score_metrics"],
            out["calibrated_attack"]["test_at_fixed_calibration_threshold"],
        ),
    ]:
        for k, k2 in [
            ("MIAcc", "accuracy"),
            ("BA", "balanced_accuracy"),
            ("FixedTPR", "tpr"),
            ("FixedFPR", "fpr"),
        ]:
            assert abs(r[k] - hard[k2]) < 1e-12
        assert abs(r["AUC"] - expect["auc"]) < 1e-12
        for j, k in [("1", "0.01"), ("0.1", "0.001")]:
            assert abs(r["TPR" + j] - expect["descriptive_roc_max_tpr_at_fpr_cap"][k]) < 1e-12
    # Diagnostic policies explicitly use test labels. Never mix these with independent calibration.
    raw = op(s, y)
    w = b if out["original"]["auc"] < 0.5 else a
    assert abs(raw["auc"] - w["AUC"]) < 1e-12
    f, t, ca, peak = clip(s, y)
    fi, ti, ci, peaki = clip(-s, y)
    assert abs(ca - a["AUC"]) < 1e-12 and abs(ci - b["AUC"]) < 1e-12
    label = dict(
        Task=meta["Task"],
        Group=meta["Group"],
        Model=meta["Model"],
        Attack=meta["Attack"],
        Arm=meta["Arm"],
        Seed=int(meta["Seed"]),
    )
    dn = dict(
        **label,
        Nin=m // 2,
        Nout=m // 2,
        CalPerClass=1000,
        TiesAtHalf=int((s == 0.5).sum()),
        OrigMIAcc=a["MIAcc"],
        InvMIAcc=b["MIAcc"],
        OrigAUC=a["AUC"],
        InvAUC=b["AUC"],
        AccStar=max(a["MIAcc"], b["MIAcc"]),
        BAStar=max(a["BA"], b["BA"]),
        AUCStar=raw["auc"],
        BA_gap=abs(a["BA"] - 0.5),
        AUC_gap=abs(a["AUC"] - 0.5),
        AccSign=-1 if a["MIAcc"] < 0.5 else 1,
        AUCSign=w["Sign"],
        MIAcc_at_AUCSign=w["MIAcc"],
        OpenLVLM_TPR5=raw["tpr_at_5fpr"],
        FullROC_TPR5=w["TPR5"],
        OrigSweepPeakBA=peak,
        InvSweepPeakBA=peaki,
        ClipStrictTPR1=t[f < 0.01][-1],
        ClipStrictInvTPR1=ti[fi < 0.01][-1],
        CalRawAUC=policy["calibration_original_auc"],
        CalSign=sign,
        CalThreshold=tau,
        SignOnlyMIAcc=(a if sign == 1 else b)["MIAcc"],
        CalMIAcc=d["MIAcc"],
        CalAUC=d["AUC"],
        CalTPR1=d["TPR1"],
        CalAdvantage=d["Advantage"],
        Source=meta["File"],
    )
    return [
        dict(**label, Mode=mode, Nin=m // 2, Nout=m // 2, **r) for mode, r in zip(MODES, (a, b, d))
    ], dn


def boot(job):
    f, attack, rows = job
    with np.load(SCORES_DIR / f) as a:
        s = a[attack][:20000].astype(float)
    n = 10000
    assert len(s) == 2 * n
    # One stratified draw per pair of directions, same draws across models.
    # Work on pooled score groups. Ties cannot be split by changing order.
    keys, g = np.unique(-s, return_inverse=True)
    k = len(keys)
    i = g[:n]
    j = g[n:]
    rng = np.random.default_rng(20261214)
    cap = np.array(list(FPRS.values()))
    vals = np.empty((3, B, len(METRICS)))
    c = rows[2]
    orient = int(c["Sign"])
    threshold = c["Threshold"]
    pa = s[:n] >= 0.5
    na = s[n:] >= 0.5
    pc = orient * s[:n] >= threshold
    nc = orient * s[n:] >= threshold
    for b in range(B):
        ii = rng.integers(n, size=n)
        jj = rng.integers(n, size=n)
        gp = np.bincount(i[ii], minlength=k)
        gn = np.bincount(j[jj], minlength=k)
        tp = gp.cumsum()
        fp = gn.cumsum()
        area = np.sum(gn * (tp - 0.5 * gp)) / (n * n)
        ix = fp.searchsorted(cap, side="right")
        z = np.where(ix == 0, 0, tp[ix - 1]) / n
        # Score inversion consumes the smallest original groups first.
        rev = fp.searchsorted(n - cap, side="left")
        zi = (n - tp[rev]) / n
        if b == 0:
            for h, xx in [(1, z), (-1, zi)]:
                fpr, tpr, _ = roc_curve(
                    np.repeat([1, 0], n), h * np.r_[s[:n][ii], s[n:][jj]], drop_intermediate=False
                )
                assert np.allclose(xx, [tpr[np.rint(fpr * n) <= lim].max() for lim in cap])
        t0 = pa[ii].mean()
        f0 = na[jj].mean()
        tc = pc[ii].mean()
        fc = nc[jj].mean()
        for a, (t, f, ar, arr) in enumerate(
            [
                (t0, f0, area, z),
                (1 - t0, 1 - f0, 1 - area, zi),
                (tc, fc, area if orient == 1 else 1 - area, z if orient == 1 else zi),
            ]
        ):
            ac = 0.5 * (1 + t - f)
            vals[a, b] = [ac, ar, *arr, t, f, ac, t - f]
    out = []
    for a, r in enumerate(rows):
        for j, m in enumerate(METRICS):
            w = vals[a, :, j]
            lo, hi = np.quantile(w, [0.025, 0.975])
            out.append(
                {
                    **{k: r[k] for k in ["Task", "Group", "Model", "Attack", "Arm", "Mode"]},
                    "Metric": m,
                    "Mean": r[m],
                    "SD": w.std(ddof=1),
                    "Lo": lo,
                    "Hi": hi,
                    "N": B,
                    "Uncertainty": "95% stratified test-image bootstrap, fixed calibration",
                }
            )
    return out


def project_summary(rows):
    groups = collections.defaultdict(list)
    fields = ["Task", "Group", "Model", "Attack", "Arm", "Mode"]
    for r in rows:
        groups[tuple(r[k] for k in fields)].append(r)
    result = []
    for key, a in groups.items():
        assert sorted(v["Seed"] for v in a) == SEEDS
        for m in METRICS:
            v = np.array([r[m] for r in a])
            avg = v.mean()
            sd = v.std(ddof=1)
            result.append(
                dict(
                    **dict(zip(fields, key)),
                    Metric=m,
                    Mean=avg,
                    SD=sd,
                    Lo=avg - sd,
                    Hi=avg + sd,
                    N=5,
                    Uncertainty="paired training seeds, mean +/- sample SD",
                )
            )
    return result


def paired_change(diags):
    items = []
    summary = []
    for task in TASKS:
        for g in G:
            for k in models(g)[1:]:
                for attack in ATT:
                    a = {
                        (z["Arm"], z["Seed"]): z
                        for z in diags
                        if z["Task"] == task
                        and z["Group"] == g
                        and z["Model"] == model(g, k)
                        and z["Attack"] == attack
                    }
                    for key in [
                        "OrigMIAcc",
                        "InvMIAcc",
                        "AccStar",
                        "OrigAUC",
                        "InvAUC",
                        "AUCStar",
                        "CalMIAcc",
                        "CalAUC",
                        "CalTPR1",
                        "CalAdvantage",
                    ]:
                        vv = np.array([[a[h, s][key] for s in SEEDS] for h in ["U", "D"]])
                        d = vv[1] - vv[0]
                        items.append(
                            dict(
                                Task=task,
                                Group=g,
                                Model=model(g, k),
                                Attack=attack,
                                Metric=key,
                                U=vv[0].mean(),
                                D=vv[1].mean(),
                                Delta=d.mean(),
                                **{"Seed" + str(s): dd for s, dd in zip(SEEDS, d)},
                            )
                        )
        for attack in ATT:
            for metric in dict.fromkeys(r["Metric"] for r in items):
                for grp in ["All"] + G:
                    a = [
                        r
                        for r in items
                        if r["Task"] == task
                        and r["Attack"] == attack
                        and r["Metric"] == metric
                        and grp in ["All", r["Group"]]
                    ]
                    ds = np.array([[r["Seed" + str(s)] for s in SEEDS] for r in a]).mean(0)
                    sd = ds.std(ddof=1)
                    width = student.ppf(0.975, 4) * sd / np.sqrt(5)
                    summary.append(
                        dict(
                            Task=task,
                            Group=grp,
                            Attack=attack,
                            Metric=metric,
                            NModels=len(a),
                            U=np.mean([r["U"] for r in a]),
                            D=np.mean([r["D"] for r in a]),
                            Delta=ds.mean(),
                            SD=sd,
                            Lo=ds.mean() - width,
                            Hi=ds.mean() + width,
                        )
                    )
    dump(TABLES_DIR / "defense_by_model.csv", items)
    dump(TABLES_DIR / "defense_by_group.csv", summary)


def main():
    start = time.time()
    source_env()
    manifest = read(SCORES_DIR / "manifest.csv")
    assert len(manifest) == 201
    results = []
    diags = []
    jobs = []
    for meta in manifest:
        file = SCORES_DIR / meta["File"]
        assert sha(file) == meta["SHA256"]
        with np.load(file) as f:
            for att in ATT:
                scored, diag = one(dict(**meta, Attack=att), f[att].astype(float))
                results += scored
                diags.append(diag)
                if meta["Arm"] == "Native":
                    jobs.append((meta["File"], att, scored))
    assert len(results) == 1206 and len(jobs) == 40
    for nm, a in [("native", ["Native"]), ("paired", ["T", "U", "D"]), ("alt_teacher", ["Ep32"])]:
        dump(TABLES_DIR / (nm + "_runs.csv"), [r for r in results if r["Arm"] in a])
        dump(TABLES_DIR / (nm + "_diagnostics.csv"), [r for r in diags if r["Arm"] in a])
    paired_change(diags)
    dump(
        TABLES_DIR / "paired_summary.csv",
        project_summary([r for r in results if r["Arm"] in "TUD"]),
    )
    print(
        "Kit, CLIP-MIA, OpenLVLM-MIA checked",
        len(diags),
        "elapsed",
        round(time.time() - start, 1),
        flush=True,
    )
    out = []
    with ProcessPoolExecutor(max_workers=7) as ex:
        for i, b in enumerate(ex.map(boot, jobs), 1):
            out.extend(b)
            if i % 10 == 0:
                print("bootstrap", i, round(time.time() - start, 1), flush=True)
    dump(TABLES_DIR / "native_summary.csv", out)
    counts = dict(
        vectors=len(diags),
        rows=len(results),
        native_bootstraps=B,
        kit=True,
        openlvlm=True,
        clip=True,
        disjoint_ids=True,
        observed_open_pruning_differences=sum(
            1 for d in diags if abs(d["OpenLVLM_TPR5"] - d["FullROC_TPR5"]) > 1e-12
        ),
        max_flip_error=max(abs(d["OrigMIAcc"] + d["InvMIAcc"] - 1) for d in diags),
        max_auc_error=max(abs(d["OrigAUC"] + d["InvAUC"] - 1) for d in diags),
    )
    save(OUTPUT_DIR / "checks.json", counts)
    print(counts)


if __name__ == "__main__":
    main()
