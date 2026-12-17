"""Summarize only the hash-deduplicated paired runs. Verify prediction files independently."""

import json, numpy as np
from collections import defaultdict
from config import GROUPS, KD_OUTPUT_DIR, STUDENTS, TASKS, dump, read, save, short
from stats_kd import PRIV, METHODS, SEEDS
from transfer import EPOCHS, PAIRED_DIR
from sklearn.metrics import roc_auc_score, roc_curve
from concurrent.futures import ProcessPoolExecutor

AUX = ["CalAcc", "CalAUC", "CalTPR1", "CalTPR5", "CalTPR10", "AUCstar", "FlipAUC", "FlipAcc"]
RES = KD_OUTPUT_DIR / "tables"


def validate(args):
    task, g, k, seed = args
    sub = PAIRED_DIR / task / short(g) / str(seed)
    records = json.loads((sub / (k + ".json")).read_text())
    y = np.arange(10000) < 5000
    audit = 0
    with np.load(sub / (k + "_scores.npz")) as f:
        for r in records:
            scores = f[r["Method"] + "_" + str(r["Epoch"])]
            assert scores.shape == (2, 12000) and np.isfinite(scores).all()
            for b, a in zip(scores.astype(float), r["attacks"]):
                test, cal = b[:10000], b[10000:]
                pred = test >= 0.5
                assert abs((pred == y).mean() - a["MIAcc"]) < 1e-10
                # AUC recomputed independently via ranks and tied pair weights.
                s = np.sort(test[5000:])
                ranks = np.searchsorted(s, test[:5000]) + np.searchsorted(
                    s, test[:5000], side="right"
                )
                assert abs(a["AUC"] - ranks.mean() / 10000) < 1e-10
                for q, m in zip([1, 5, 10], PRIV[2:]):
                    threshold = s[-q * 50 - 1]
                    assert abs((test[:5000] > threshold).mean() - a[m]) < 1e-10
                sign = 1 - 2 * a["Reversed"]
                assert abs(((sign * test >= a["CalThreshold"]) == y).mean() - a["CalAcc"]) < 1e-10
                if r["Epoch"] == 10:
                    assert (roc_auc_score(np.arange(len(cal)) < 1000, cal) < 0.5) == bool(
                        a["Reversed"]
                    ) or abs(roc_auc_score(np.arange(len(cal)) < 1000, cal) - 0.5) < 1e-10
                    assert abs(roc_auc_score(y, sign * test) - a["CalAUC"]) < 1e-10
                    fpr, tpr, _ = roc_curve(y, sign * test, drop_intermediate=False)
                    for q in (1, 5, 10):
                        assert abs(tpr[fpr <= q / 100].max() - a["CalTPR" + str(q)]) < 1e-10
                audit += 1
            assert (
                r["Task"] == task
                and r["Group"] == g
                and r["Student"] == STUDENTS[k]
                and r["Seed"] == seed
            )
            if r["Method"] == "Teacher":
                assert r["utility"]["Agree@1"] == 1 and r["utility"]["KL"] == 0
            if task == "ImageNet":
                assert r["utility"]["Top-1"] <= r["utility"]["Top-5"] <= r["utility"]["Top-10"]
            else:
                assert (
                    abs(
                        r["utility"]["mR"]
                        - np.mean([s for m, s in r["utility"].items() if "-R@" in m])
                    )
                    < 1e-6
                )
    assert audit == 98 and len({(r["Method"], r["Epoch"]) for r in records}) == 49
    return records


def main():
    audit = []
    for task in TASKS:
        files = read(KD_OUTPUT_DIR / "manifests" / (task + ".csv"))
        for seed in SEEDS:
            d = np.load(PAIRED_DIR / "splits" / f"{task}_{seed}.npz")
            keys = ["private", "reference", "negative", "known", "utility"]
            allid = np.concatenate(
                [d[k] for k in keys] + ([np.arange(29000, 30014)] if task == "Flickr30k" else [])
            )
            assert len(allid) == len(set(allid)) == len(set(files[i]["sha256"] for i in allid))
            assert (d["excluded"].sum(0) == 2).all()
            assert len(allid) == (49942 if task == "ImageNet" else 31012)
            audit.append(
                dict(
                    Task=task,
                    Seed=seed,
                    **{k: len(d[k]) for k in keys},
                    UniqueHashes=len(allid),
                    Overlap=0,
                    ExcludedPerImage=2,
                    **{"Sub" + str(i + 1): int((~a).sum()) for i, a in enumerate(d["excluded"])},
                )
            )
    dump(RES / "splits.csv", audit)
    jobs = [(t, g, k, s) for t in TASKS for g in GROUPS for k in GROUPS[g] for s in SEEDS]
    u = defaultdict(list)
    a = []
    vals = defaultdict(dict)
    with ProcessPoolExecutor(4) as ex:
        for lines in ex.map(validate, jobs):
            for item in lines:
                tags = {k: item[k] for k in ("Task", "Group", "Student", "Method", "Seed", "Epoch")}
                t, g, st, m, s, e = tags.values()
                d = item["utility"]
                u[t].append(dict(**tags, **d))
                for name, v in d.items():
                    vals[t, g, st, "Utility", name, m, e][s] = v
                for att in item["attacks"]:
                    a.append(dict(**tags, **att))
                    for name in PRIV + AUX:
                        vals[t, g, st, att["Protocol"], name, m, e][s] = att[name]
    assert len(a) == 7840
    for t in TASKS:
        dump(RES / (t + "_runs.csv"), u[t])
    dump(RES / "attack_runs.csv", a)
    means = defaultdict(list)
    for (t, g, st, pr, n, m, e), d in vals.items():
        assert list(d) == SEEDS
        means[t, g, "Group mean", pr, n, m, e].append(list(d.values()))
    for key, x in means.items():
        assert len(x) == len(GROUPS[key[1]])
        vals[key] = dict(zip(SEEDS, np.mean(x, 0)))

    def row(v):
        u = np.mean(v)
        sd = np.std(v, ddof=1)
        hw = 3 * sd
        assert np.isfinite(v).all()
        return dict(
            Mean=u,
            SD=sd,
            HalfWidth_3SD=hw,
            Lower=u - hw,
            Upper=u + hw,
            **{"Seed" + str(s): z for s, z in zip(SEEDS, v)},
        )

    long = []
    deltas = []
    for (t, g, st, pr, n, m, e), d in vals.items():
        head = dict(Task=t, Group=g, Student=st, Protocol=pr, Metric=n, Method=m, Epoch=e)
        long.append(dict(**head, **row(list(d.values()))))
        if e == 10 and m != METHODS[-1]:
            w = vals[t, g, st, pr, n, METHODS[-1], e]
            deltas.append(dict(**head, **row([w[s] - d[s] for s in SEEDS])))
    dump(RES / "all_nodes.csv", long)
    dump(RES / "final.csv", [x for x in long if x["Epoch"] == 10])
    dump(RES / "macro.csv", [x for x in long if x["Student"] == "Group mean" and x["Epoch"] == 10])
    dump(RES / "paired_ours_minus_comparator.csv", deltas)
    save(
        RES / "verification.json",
        dict(
            UniqueSplits=len(audit),
            Records=len(a) // 2,
            AttackRows=len(a),
            SummaryRows=len(long),
            RawROCchecked=len(a),
            OrientedFinalROCchecked=len(a) // 7,
            Seeds=SEEDS,
            Epochs=EPOCHS,
            Methods=METHODS,
            Passed=True,
        ),
    )
    print("Validated", len(a), "attack records and", len(long), "summary rows")


if __name__ == "__main__":
    main()
