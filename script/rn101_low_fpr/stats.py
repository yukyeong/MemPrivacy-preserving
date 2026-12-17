"""Low-FPR counts, paired image-stratified ROC bootstrap, and independent calibration."""

import numpy as np
from pool import Q, SEED, TAGS, dump, load
from scipy.stats import binomtest, binom
from sklearn.metrics import roc_curve, roc_auc_score
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import math, time, os

B = 2000
ALPHAS = (0.0001, 0.001, 0.01, 0.05, 0.10)
NAMES = ("0.01", "0.1", "1", "5", "10")
L = "Local_names"
M = "Official"
S = "Two_files"
F = "Refit"


def order(p, n):
    # Descending pooled score groups. Identical scores are always processed together.
    v, j = np.unique(-np.r_[p, n], return_inverse=True)
    return -v, j[: len(p)], j[len(p) :]


def empirical(p, n):
    m = len(p)
    b = len(n)
    keys, i, j = order(p, n)
    gp = np.bincount(i, minlength=len(keys))
    gn = np.bincount(j, minlength=len(keys))
    tp = np.r_[0, np.cumsum(gp)]
    fp = np.r_[0, np.cumsum(gn)]
    thresholds = np.r_[np.inf, keys]
    budgets = np.array([b * k // 10000 for k in (1, 10, 100, 500, 1000)])
    ix = fp.searchsorted(budgets, side="right") - 1
    auc = float(gn @ (tp[1:] - 0.5 * gp) / (m * b))
    y = np.r_[np.ones(m), np.zeros(b)]
    s = np.r_[p, n]
    fpr, tpr, cuts = roc_curve(y, s, drop_intermediate=False)
    assert np.array_equal(cuts, thresholds) and abs(roc_auc_score(y, s) - auc) < 1e-10
    out = []
    for a, cap, q in zip(ALPHAS, budgets, ix):
        k = thresholds[q]
        assert q == np.flatnonzero(np.rint(fpr * b).astype(int) <= cap)[-1]
        assert int((p >= k).sum()) == tp[q] and int((n >= k).sum()) == fp[q]
        assert abs(tp[q] / m - tpr[q]) < 1e-12 and fp[q] <= cap
        assert int((p > np.partition(n, b - int(cap) - 1)[b - int(cap) - 1]).sum()) == tp[q]
        out.append(
            dict(
                target=a,
                cap=int(cap),
                cut=float(k),
                rule=">=",
                TP=int(tp[q]),
                FP=int(fp[q]),
                FN=int(m - tp[q]),
                TN=int(b - fp[q]),
                TPR=float(tp[q] / m),
                FPR=float(fp[q] / b),
            )
        )
    return auc, out


def boot(p, n):
    m = len(p)
    b = len(n)
    keys, i, j = order(p, n)
    c = np.array([b * k // 10000 for k in (1, 10, 100, 500, 1000)])
    rng = np.random.default_rng(SEED)
    x = np.empty((B, 7))
    ng = len(keys)
    for h in range(B):
        ip = rng.integers(m, size=m)
        jn = rng.integers(b, size=b)
        gp = np.bincount(i[ip], minlength=ng)
        gn = np.bincount(j[jn], minlength=ng)
        tp = gp.cumsum()
        fp = gn.cumsum()
        x[h, 0] = (np.sum(gn * (tp - 0.5 * gp))) / (m * b)
        x[h, 1] = 0.5 * ((p[ip] >= 0.5).mean() + (n[jn] < 0.5).mean())
        # first disallowed score group, lower index for ties
        q = fp.searchsorted(c, side="right")
        x[h, 2:] = np.where(q > 0, tp[q - 1], 0) / m
    return np.quantile(x, [0.025, 0.975], axis=0), np.std(x, axis=0, ddof=1)


def exact(x, n):
    ci = binomtest(int(x), int(n)).proportion_ci(0.95, method="exact")
    return float(ci.low), float(ci.high)


def fixed(p, n, cal):
    y = []
    for a, k in zip(ALPHAS, [len(cal) * i // 10000 for i in (1, 10, 100, 500, 1000)]):
        np_min = math.ceil(math.log(0.05) / math.log1p(-a))
        cut = float(np.sort(cal)[::-1][k])
        act = int((cal > cut).sum())
        assert act <= k
        tp = int((p > cut).sum())
        fp = int((n > cut).sum())
        tl, th = exact(tp, len(p))
        fl, fh = exact(fp, len(n))
        u = float(
            binomtest(fp, len(n), alternative="less").proportion_ci(0.95, method="exact").high
        )
        y.append(
            dict(
                target=a,
                N_cal=len(cal),
                cal_allow=k,
                cal_FP=act,
                cal_FPR=act / len(cal),
                cut=cut,
                rule=">",
                TP=tp,
                FP=fp,
                TN=len(n) - fp,
                FN=len(p) - tp,
                TPR=tp / len(p),
                TPRlo=tl,
                TPRhi=th,
                FPR=fp / len(n),
                FPRlo=fl,
                FPRhi=fh,
                FPRupper95=u,
                Test_meets_nominal=int(fp / len(n) <= a),
                FPR_upper_meets_nominal=int(u <= a),
                zeroFP_min_n=np_min,
            )
        )
    return y


@lru_cache(maxsize=1)
def roles():
    return np.array([r["role"] for r in load(Q / "image_index.csv")])


def sets(mode):
    role = roles()
    group = lambda *a: np.flatnonzero(np.isin(role, a))
    csv = group("csv_test")
    train = group("train_test")
    if mode in (M, F):
        return train[:10000], group("csv_test", "extra_test"), group("official_cal")
    if mode == L:
        return csv, train, group("file_cal")
    if mode == S:
        return train, csv, group("official_cal")
    raise ValueError(mode)


def run(item):
    mode, tag, attack = item
    T, k = tag.split("_")
    s = (
        np.load(Q / (tag + ".npy"))[:, int(attack == "WSA")]
        if mode != F
        else np.load(Q / (tag + "_refit.npy")).astype(float)
    )
    pos, neg, cv = sets(mode)
    assert len(set(np.r_[pos, neg, cv])) == len(pos) + len(neg) + len(cv)
    p, n = s[pos], s[neg]
    fields = dict(
        protocol=mode, table=T, model=k, attack=attack, N_member=len(p), N_nonmember=len(n)
    )
    auc, points = empirical(p, n)
    bounds, se = boot(p, n)
    ptp = int((p >= 0.5).sum())
    pfp = int((n >= 0.5).sum())
    acc = 0.5 * (ptp / len(p) + 1 - pfp / len(n))
    base = dict(
        **fields,
        MIAcc_bal=acc,
        MIAcc_lo=bounds[0, 1],
        MIAcc_hi=bounds[1, 1],
        accuracy=(ptp + len(n) - pfp) / (len(p) + len(n)),
        AUC=auc,
        AUC_lo=bounds[0, 0],
        AUC_hi=bounds[1, 0],
        AUC_bootSD=se[0],
        threshold=0.5,
        ordinary_TP=ptp,
        ordinary_FP=pfp,
        ordinary_TN=len(n) - pfp,
        ordinary_FN=len(p) - ptp,
    )
    emp = []
    fix = []
    runs = []
    for j, (lab, v) in enumerate(zip(NAMES, points)):
        emp.append(
            dict(
                **fields,
                **v,
                TPRlo=bounds[0, j + 2],
                TPRhi=bounds[1, j + 2],
                TPR_bootSD=se[j + 2],
                AUC=auc,
                AUC_lo=bounds[0, 0],
                AUC_hi=bounds[1, 0],
                N_boot=B,
                CI="image stratified ROC bootstrap",
            )
        )
        base["TPR" + lab] = v["TPR"]
        base["SD" + lab] = se[j + 2]
    for d in fixed(p, n, s[cv]):
        fix.append(dict(**fields, **d, AUC=auc, AUC_lo=bounds[0, 0], AUC_hi=bounds[1, 0]))
    # Match the observed last-run denominator without pretending to know the historical draws.
    for seed in (17, 29, 43, 71, 101):
        rng = np.random.default_rng(seed)
        ps = rng.choice(p, 1014, replace=False)
        ns = rng.choice(n, 1014, replace=False)
        ra, rr = empirical(ps, ns)
        for r in rr:
            runs.append(
                dict(
                    protocol=mode,
                    table=T,
                    model=k,
                    attack=attack,
                    N_member=1014,
                    N_nonmember=1014,
                    resample_seed=seed,
                    AUC=ra,
                    MIAcc=0.5 * ((ps >= 0.5).mean() + (ns < 0.5).mean()),
                    **r,
                )
            )
    return base, emp, fix, runs


def main():
    st = time.time()
    work = [
        (m, t, a)
        for m in (M, S, L, F)
        for t in TAGS
        for a in (["WSA"] if m == F else ["CSA", "WSA"])
    ]
    base = []
    emp = []
    fix = []
    runs = []
    with ProcessPoolExecutor(int(os.environ.get("RN101_WORKERS", "7"))) as ex:
        for q, (z, e, f, r) in enumerate(ex.map(run, work), 1):
            base.append(z)
            emp.extend(e)
            fix.extend(f)
            runs.extend(r)
            if q % 8 == 0:
                print("finished", q, round(time.time() - st, 2), flush=True)
    assert len(base) == 56 and len(emp) == len(fix) == 280
    idx = {(r["protocol"], r["table"], r["model"], r["attack"]): r for r in base}
    for t in TAGS:
        for a in ["CSA", "WSA"]:
            tag = (*t.split("_"), a)
            for m in ["MIAcc_bal", "AUC"]:
                assert abs(idx[(L, *tag)][m] + idx[(S, *tag)][m] - 1) < 1e-10
    dump(Q / "summary.csv", base)
    dump(Q / "empirical.csv", emp)
    dump(Q / "calibrated.csv", fix)
    dump(Q / "matched_1014.csv", runs)
    out = []
    for i in range(0, len(runs), 25):
        a = runs[i : i + 25]
        d = {
            v: a[0][v] for v in ["protocol", "table", "model", "attack", "N_member", "N_nonmember"]
        }
        for j, k in enumerate(["MIAcc", "AUC"] + list(NAMES)):
            vals = np.array([r[k if j < 2 else "TPR"] for r in a[max(0, j - 2) :: 5]])
            assert len(vals) == 5
            d[k if j < 2 else "TPR" + k] = vals.mean()
            d["SD" + k] = vals.std()
        out.append(d)
    dump(Q / "matched_summary.csv", out)
    print("complete", len(base), round(time.time() - st, 1))


if __name__ == "__main__":
    main()
