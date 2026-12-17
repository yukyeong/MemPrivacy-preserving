"""Independent CPU-only validation of score exports. No project or reference implementation imports.

Run from the project with python -B script/inverted_mia_audit/verify_scores.py.
Uses within-class order statistics, a Mann-Whitney U count and explicit label masks.
"""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import csv
import hashlib
import json
import math
import os
import time

for variable in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT = PROJECT_ROOT / "experiments/inverted_mia_audit"
SCRIPT_DIR = OUT / "scores"
TABLES_DIR = OUT / "tables"
AA = PROJECT_ROOT / "experiments/adaptive_mia_audit"
KD = PROJECT_ROOT / "experiments/kd_comparison"
SEEDS = ("17", "29", "43", "71", "101")
OP = ("Original", "Inverted", "Calibrated")
FPRS = {"0.01": 1, "0.1": 10, "1": 100, "5": 500, "10": 1000}
METRICS = ["MIAcc", "AUC", *["TPR" + p for p in FPRS], "FixedTPR", "FixedFPR", "BA", "Advantage"]
BY = ["Task", "Group", "Model", "Attack", "Arm"]
PATTERNS = {"native": {"Native"}, "alt_teacher": {"Ep32"}, "paired": {"T", "U", "D"}}
DELTA = [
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
]
REPS = 2000
BSEED = 20261214
COUNTS, ERR, TESTS = Counter(), defaultdict(float), Counter()


@lru_cache(None)
def sha(file):
    h = hashlib.sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def match(section, row, values, key):
    for k, value in values.items():
        if isinstance(value, str):
            assert row[k] == value, (section, key, k, row[k], value)
        else:
            reported = float(row[k])
            err = 0 if reported == value else abs(reported - value)
            tol = 0 if k.startswith("Cut") or k in ["Threshold", "CalThreshold"] else 1e-12
            assert err <= tol, (section, key, k, reported, value, err)
            ERR[section] = max(ERR[section], float(err))
        TESTS[section] += 1


def index(rows, fields):
    result = {tuple(r[k] for k in fields): r for r in rows}
    assert len(result) == len(rows)
    return result


def check_ids():
    checked, info = {}, {}
    for task in ("ImageNet", "Flickr30k", "CC3M"):
        native = task == "CC3M"
        ref = read(AA / "native/order.csv") if native else read(KD / "manifests" / (task + ".csv"))
        for seed in ("0",) if native else SEEDS:
            name = "CC3M_IDs.csv" if native else f"{task}_{seed}_IDs.csv"
            rows = read(SCRIPT_DIR / name)
            n = 10000 if native else 5000
            assert len(rows) == 2 * n + 2000
            if native:
                with np.load(AA / "native/design.npz") as z:
                    ii = np.concatenate([z["test"], z["cal"]])
                    assert not np.intersect1d(
                        ii, np.concatenate([z["bank"], z["known"], z["mixed"]])
                    ).size
                lookup = [(ref[i]["uid"], ref[i]["sha"]) for i in ii]
                assert all(
                    (rid.startswith("T") == (j < n or 2 * n <= j < 2 * n + 1000))
                    for j, (rid, _) in enumerate(lookup)
                )
            else:
                with np.load(KD / "paired/splits" / f"{task}_{seed}.npz") as z:
                    a, b = z["private"], z["negative"]
                    ii = np.concatenate([a[3000:], b[3000:], a[2000:3000], b[2000:3000]])
                    excluded = np.concatenate(
                        [a[:2000], b[:2000], z["reference"], z["known"], z["utility"]]
                    )
                    assert not np.intersect1d(ii, excluded).size
                lookup = [(str(i), ref[i]["sha256"]) for i in ii]
            assert lookup == [(r["id"], r["sha256"]) for r in rows]
            for k in ("id", "sha256"):
                assert all(r[k].strip() for r in rows)
                assert len(set(r[k] for r in rows)) == len(rows)
            test = np.array([r["split"] == "test" for r in rows])
            y = np.array([int(r["y_true"]) for r in rows])
            assert all(r["split"] == "calibration" for r in rows[2 * n :]) and test[: 2 * n].all()
            assert np.array_equal(y, np.repeat([1, 0, 1, 0], [n, n, 1000, 1000]))
            checked[name] = (test, y.astype(bool), ii)
            info[name] = dict(
                test_per_label=n,
                calibration_per_label=1000,
                id_overlap=0,
                sha256_overlap=0,
                order_confirmed=True,
                sha256=sha(SCRIPT_DIR / name),
            )
    return checked, info


def source_scores(meta, indices):
    path = PROJECT_ROOT / meta["Source"]
    assert sha(path) == meta["SourceSHA"]
    if path.suffix == ".npy":
        assert path.name == "III_ref.npy" and meta["Arm"] == "Native"
        rows = read(path.parent / "image_index.csv")
        position = {r["uid"]: i for i, r in enumerate(rows)}
        ids = read(SCRIPT_DIR / meta["Index"])
        at = [position[r["id"]] for r in ids]
        assert all(rows[i]["sha"] == r["sha256"] for i, r in zip(at, ids))
        a = np.load(path, mmap_mode="r")[at]
        return {"CSA": a[:, 0], "WSA": a[:, 1]}
    with np.load(path) as z:
        prefix = ""
        if meta["Arm"] in PATTERNS["paired"]:
            prefix = meta["Arm"] + "_"
            assert np.array_equal(z["ids"], indices)
        return {att: z[prefix + att] for att in ("CSA", "WSA")}


def mann_whitney(pos, neg):
    neg = np.sort(neg)
    # Count favorable comparisons twice and tied comparisons once.
    lo = neg.searchsorted(pos, side="left")
    hi = neg.searchsorted(pos, side="right")
    return int((lo + hi).sum()) / (2 * len(pos) * len(neg))


def calibration(pos, neg):
    # Exact integer advantage, excluding mid-tie decisions. Highest qualifying threshold wins.
    auc = mann_whitney(pos, neg)
    sign = 1 if auc >= 0.5 else -1
    p, q = np.sort(sign * pos), np.sort(sign * neg)
    cuts = np.append(np.unique(np.concatenate((p, q))), np.inf)
    margin = q.searchsorted(cuts) - p.searchsorted(cuts)
    ties = np.flatnonzero(margin == margin.max())
    COUNTS["calibration_objective_ties"] += int(len(ties) > 1)
    COUNTS["calibration_sign_minus"] += int(sign < 0)
    return auc, sign, float(cuts[ties[-1]])


def operating_points(pos, neg):
    # The (budget+1)th largest negative must be excluded, as must its complete tie group.
    n = len(neg)
    q = np.sort(neg)
    vals = np.unique(np.concatenate((pos, neg)))
    result = {}
    for text, bps in FPRS.items():
        budget = bps * n // 10000
        boundary = q[-budget - 1]
        ix = vals.searchsorted(boundary, side="right")
        cut = vals[ix] if ix < len(vals) else math.inf
        tp, fp = int((pos >= cut).sum()), int((neg >= cut).sum())
        assert fp <= budget < int((neg >= boundary).sum())
        assert tp == int((pos > boundary).sum()) and fp == int((neg > boundary).sum())
        result.update(
            {
                "TPR" + text: tp / len(pos),
                "TP" + text: tp,
                "FP" + text: fp,
                "FPR" + text: fp / n,
                "Cut" + text: cut,
            }
        )
        COUNTS["roc_points"] += 1
        COUNTS["all_negative_endpoints"] += int(np.isposinf(cut))
        COUNTS["below_fp_budget_due_to_ties"] += int(fp < budget)
        COUNTS["threshold_with_multiple_equal_scores"] += int(
            (pos == cut).sum() + (neg == cut).sum() > 1
        )
        COUNTS["zero_fp_budget"] += int(budget == 0)
    return result


def compressed_diagnostic(pos, neg):
    # Reconstruct collinear-point pruning for the auxiliary CLIP-MIA and OpenLVLM columns.
    vals = np.unique(np.concatenate([pos, neg]))[::-1]
    tp = len(pos) - np.sort(pos).searchsorted(vals)
    fp = len(neg) - np.sort(neg).searchsorted(vals)
    peak = 0.5 + 0.5 * max(0, int((tp - fp).max())) / len(pos)
    keep = np.r_[True, (np.diff(tp, 2) != 0) | (np.diff(fp, 2) != 0), True]
    return (
        peak,
        np.max(tp[keep & (fp * 100 < len(neg))], initial=0) / len(pos),
        np.max(tp[keep & (fp * 20 <= len(neg))], initial=0) / len(pos),
    )


def evaluate(scores, test, labels, filename):
    p, q = scores[test & labels], scores[test & ~labels]
    n = len(p)
    auc, sign, tau = calibration(scores[~test & labels], scores[~test & ~labels])
    rules = [(1, 0.5, "s >= 0.5"), (-1, -0.5, "-s > -0.5"), (sign, tau, "sign*s >= cut")]
    out = {}
    for mode, (orient, cut, meaning) in zip(OP, rules):
        pos, neg = orient * p, orient * q
        accept = np.greater if mode == "Inverted" else np.greater_equal
        tp, fp = int(accept(pos, cut).sum()), int(accept(neg, cut).sum())
        out[mode] = dict(
            Nin=n,
            Nout=n,
            MIAcc=(tp + n - fp) / (2 * n),
            AUC=mann_whitney(pos, neg),
            BA=(tp / n + (n - fp) / n) / 2,
            FixedTPR=tp / n,
            FixedFPR=fp / n,
            Advantage=tp / n - fp / n,
            TP=tp,
            FP=fp,
            FN=n - tp,
            TN=n - fp,
            Sign=orient,
            Threshold=cut,
            Decision=meaning,
            **operating_points(pos, neg),
        )
    a, b, c = [out[k] for k in OP]
    assert a["TP"] + b["TP"] == n and a["FP"] + b["FP"] == n
    assert abs(a["AUC"] + b["AUC"] - 1) < 1e-15 and abs(a["MIAcc"] + b["MIAcc"] - 1) < 1e-15
    prefer = a if a["AUC"] >= 0.5 else b
    peak1, strict1, op1 = compressed_diagnostic(p, q)
    peak2, strict2, op2 = compressed_diagnostic(-p, -q)
    ties = int((scores[test] == 0.5).sum())
    COUNTS["test_scores_equal_half"] += ties
    COUNTS["test_vectors_with_ties"] += int(np.unique(scores[test]).size < 2 * n)
    COUNTS["test_vs_calibration_direction_disagreements"] += int(prefer["Sign"] != sign)
    diag = dict(
        Nin=n,
        Nout=n,
        CalPerClass=1000,
        TiesAtHalf=ties,
        OrigMIAcc=a["MIAcc"],
        InvMIAcc=b["MIAcc"],
        OrigAUC=a["AUC"],
        InvAUC=b["AUC"],
        AccStar=max(a["MIAcc"], b["MIAcc"]),
        BAStar=max(a["BA"], b["BA"]),
        AUCStar=prefer["AUC"],
        BA_gap=abs(a["BA"] - 0.5),
        AUC_gap=abs(a["AUC"] - 0.5),
        AccSign=1 if a["MIAcc"] >= 0.5 else -1,
        AUCSign=prefer["Sign"],
        MIAcc_at_AUCSign=prefer["MIAcc"],
        OpenLVLM_TPR5=op1 if prefer is a else op2,
        FullROC_TPR5=prefer["TPR5"],
        OrigSweepPeakBA=peak1,
        InvSweepPeakBA=peak2,
        ClipStrictTPR1=strict1,
        ClipStrictInvTPR1=strict2,
        CalRawAUC=auc,
        CalSign=sign,
        CalThreshold=tau,
        SignOnlyMIAcc=(a if sign == 1 else b)["MIAcc"],
        CalMIAcc=c["MIAcc"],
        CalAUC=c["AUC"],
        CalTPR1=c["TPR1"],
        CalAdvantage=c["Advantage"],
        Source=filename,
    )
    return out, diag


def resample(job):
    key, p, n, sign, tau = job
    assert len(p) == len(n) == 10000
    rng = np.random.default_rng(BSEED)
    caps = np.array(list(FPRS.values()))
    draws = np.empty((REPS, 3, len(METRICS)))
    for b in range(REPS):
        pos = np.sort(rng.choice(p, size=10000, replace=True))
        neg = np.sort(rng.choice(n, size=10000, replace=True))
        # Direct rank comparisons on the newly sampled arrays, independent of score-group counts.
        area = (
            neg.searchsorted(pos, "left").sum() + neg.searchsorted(pos, "right").sum()
        ) / 200000000
        at_pos = (10000 - pos.searchsorted(neg[-1 - caps], side="right")) / 10000
        at_neg = pos.searchsorted(neg[caps], side="left") / 10000
        for j, (orient, cut) in enumerate([(1, 0.5), (-1, -0.5), (sign, tau)]):
            if j == 1:
                t, f = pos.searchsorted(0.5) / 10000, neg.searchsorted(0.5) / 10000
            elif orient == 1:
                t, f = (
                    (10000 - pos.searchsorted(cut)) / 10000,
                    (10000 - neg.searchsorted(cut)) / 10000,
                )
            else:
                t, f = (
                    pos.searchsorted(-cut, "right") / 10000,
                    neg.searchsorted(-cut, "right") / 10000,
                )
            ba = (t + (1 - f)) / 2
            draws[b, j] = [
                ba,
                area if orient > 0 else 1 - area,
                *(at_pos if orient > 0 else at_neg),
                t,
                f,
                ba,
                t - f,
            ]
    sd = np.std(draws, axis=0, ddof=1)
    draws.sort(axis=0)

    def percentile(frac):
        x = (REPS - 1) * frac
        lower = int(x)
        return draws[lower] + (x - lower) * (draws[lower + 1] - draws[lower])

    return key, sd, percentile(0.025), percentile(0.975)


def paired_checks(cells, details):
    sums = index(read(TABLES_DIR / "paired_summary.csv"), BY + ["Mode", "Metric"])
    assert len(sums) == 2376
    for key, row in sums.items():
        metric, mode = key[-1], key[-2]
        vec = np.array([cells[key[:-2] + (s,)][mode][metric] for s in SEEDS])
        mean, sd = vec.mean(), vec.std(ddof=1)
        match("paired_summary", row, dict(N=5, Mean=mean, SD=sd, Lo=mean - sd, Hi=mean + sd), key)
    by_model = index(
        read(TABLES_DIR / "defense_by_model.csv"), ["Task", "Group", "Model", "Attack", "Metric"]
    )
    by_group = index(
        read(TABLES_DIR / "defense_by_group.csv"), ["Task", "Group", "Attack", "Metric"]
    )
    assert len(by_model) == 320 and len(by_group) == 120
    for_group = defaultdict(list)
    for key, row in by_model.items():
        td, gr, model, att, metric = key
        assert metric in DELTA
        u, d = [
            np.array([details[key[:-1] + (arm, s)][metric] for s in SEEDS]) for arm in ("U", "D")
        ]
        values = dict(U=u.mean(), D=d.mean(), Delta=(d - u).mean())
        values.update({"Seed" + s: v for s, v in zip(SEEDS, d - u)})
        match("defense_by_model", row, values, key)
        for group in (gr, "All"):
            for_group[td, group, att, metric].append((u, d))
    assert set(for_group) == set(by_group)
    for key, arr in for_group.items():
        avg = np.mean(arr, axis=0)
        u, d = avg
        delta, sd = (d - u).mean(), (d - u).std(ddof=1)
        radius = 2.7764451051977987 * sd / math.sqrt(5)  # t_{0.975,4}
        match(
            "defense_by_group",
            by_group[key],
            dict(
                U=u.mean(),
                D=d.mean(),
                Delta=delta,
                NModels=len(arr),
                SD=sd,
                Lo=delta - radius,
                Hi=delta + radius,
            ),
            key,
        )


def main():
    assert __debug__, "Assertions are required. Do not use -O."
    start = time.monotonic()
    checked, info = check_ids()
    manifest = read(SCRIPT_DIR / "manifest.csv")
    assert manifest == read(TABLES_DIR / "provenance.csv") and len(manifest) == 201
    assert len({r["File"] for r in manifest}) == 201
    assert set(r["Index"] for r in manifest) == set(checked)
    runs, diags, hashes = {}, {}, {}
    for section, arms in PATTERNS.items():
        for suffix, dest in [("runs", runs), ("diagnostics", diags)]:
            path = TABLES_DIR / f"{section}_{suffix}.csv"
            data = read(path)
            assert {r["Arm"] for r in data} == arms
            dest.update(index(data, BY + ["Seed"] + (["Mode"] if suffix == "runs" else [])))
    assert len(runs) == 1206 and len(diags) == 402
    for path in [
        SCRIPT_DIR / "manifest.csv",
        TABLES_DIR / "provenance.csv",
        *TABLES_DIR.glob("*_diagnostics.csv"),
        *(TABLES_DIR / f"{s}_runs.csv" for s in PATTERNS),
        TABLES_DIR / "native_summary.csv",
        TABLES_DIR / "paired_summary.csv",
        TABLES_DIR / "defense_by_group.csv",
        TABLES_DIR / "defense_by_model.csv",
    ]:
        hashes[str(path.relative_to(OUT))] = sha(path)
    cells, details, jobs = {}, {}, []
    for meta in manifest:
        test, labels, ii = checked[meta["Index"]]
        src = source_scores(meta, ii)
        assert sha(SCRIPT_DIR / meta["File"]) == meta["SHA256"]
        with np.load(SCRIPT_DIR / meta["File"]) as z:
            assert set(z.files) == {"CSA", "WSA"}
            for attack in ("CSA", "WSA"):
                vals = z[attack]
                assert vals.shape == labels.shape and np.isfinite(vals).all()
                assert np.array_equal(vals, src[attack]) and vals.dtype == src[attack].dtype
                if attack == "WSA":
                    assert 0 <= vals.min() <= vals.max() <= 1
                raw = vals.astype(np.float64)
                key = tuple(attack if f == "Attack" else meta[f] for f in BY + ["Seed"])
                assert key not in cells
                cells[key], details[key] = evaluate(raw, test, labels, meta["File"])
                match("diagnostics", diags[key], details[key], key)
                for mode, x in cells[key].items():
                    match("runs", runs[key + (mode,)], x, key + (mode,))
                if meta["Arm"] == "Native":
                    cal = cells[key]["Calibrated"]
                    jobs.append(
                        (
                            key,
                            vals[test & labels],
                            vals[test & ~labels],
                            cal["Sign"],
                            cal["Threshold"],
                        )
                    )
                COUNTS["all_input_scores"] += len(raw)
    assert set(details) == set(diags) and len(jobs) == 40
    paired_checks(cells, details)
    print(
        "Validated scores, diagnostics, operating points and paired summaries:",
        dict(COUNTS),
        flush=True,
    )
    sums = index(read(TABLES_DIR / "native_summary.csv"), BY + ["Mode", "Metric"])
    assert len(sums) == 1320
    with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 1)) as workers:
        for i, (key, sd, lo, hi) in enumerate(workers.map(resample, jobs), 1):
            for j, mode in enumerate(OP):
                for k, metric in enumerate(METRICS):
                    ix = key[:-1] + (mode, metric)
                    v = dict(
                        Mean=cells[key][mode][metric], SD=sd[j, k], Lo=lo[j, k], Hi=hi[j, k], N=REPS
                    )
                    match("native_summary", sums[ix], v, ix)
            if i % 10 == 0:
                print("Validated 2,000 bootstrap draws per vector:", i, "/", len(jobs), flush=True)
    result = dict(
        status="PASS",
        script_sha256=sha(Path(__file__)),
        numpy=np.__version__,
        engine="CPU only, Python standard library and NumPy. No project modules or sklearn evaluation calls.",
        files=len(manifest),
        source_files=len({r["Source"] for r in manifest}),
        vectors=len(details),
        rows=len(runs),
        score_arrays_equal_to_archived_source=True,
        source_and_export_hashes_verified=True,
        test_calibration_disjoint_per_split=True,
        indices=info,
        diagnostics=dict(COUNTS),
        native_bootstrap=dict(
            seed=BSEED,
            draws_per_vector=REPS,
            vectors=len(jobs),
            all_directions=True,
            stratified_by_label=True,
            calibration_fixed=True,
            summary_rows=len(sums),
            interval="2.5% / 97.5% percentiles (linear interpolation), ddof=1 for SD",
        ),
        paired_seeds=list(map(int, SEEDS)),
        fields_checked=dict(TESTS),
        max_abs_error=dict(ERR),
        threshold_comparison="exact, including +infinity",
        other_absolute_tolerance=1e-12,
        evaluation="Pairwise U-statistic with half credit for ties. Highest BA-optimal calibration cutoff. "
        "FPR caps use the first inadmissible negative rank and exclude its whole tie block.",
        scope="Verifies arithmetic and the label split for every stored score. Different seeds may reuse images. "
        "No claim about true pretraining membership or independence of acquisition sources.",
        sha256=hashes,
    )
    (OUT / "independent_verification.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print("PASS", dict(ERR), "seconds", round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
