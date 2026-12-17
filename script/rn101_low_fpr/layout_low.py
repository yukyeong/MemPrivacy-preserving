from pool import P, Q, load, dump

A = ("CSA", "WSA")
T = ("III", "IV")
MODELS_LIST = ["eb", "mv", "ms", "ref"]
TASK = {"III": "ImageNet-1k", "IV": "Flickr30k"}
names = ["0.01", "0.1", "1", "5", "10"]
M = "Official"
L = "Local_names"
S = "Two_files"
F = "Refit"
paper = {
    M: "Official CC3M orientation with expanded validation coverage",
    S: "Two supplied lists, official CC3M orientation",
    L: "Local filename convention, reversed CC3M labels",
    F: "Disjoint weakly supervised attack refit",
}
old = {(r["table"], r["model"], r["attack"]): r for r in load(P / "archive/summary.csv")}
hist = {(r["table"], r["model"], r["attack"]): r for r in load(P / "archive/manuscript.csv")}


def key(r):
    return (r["protocol"], r["table"], r["model"], r["attack"])


summ = {key(r): r for r in load(Q / "summary.csv")}
emp = {key(r) + (round(100 * float(r["target"]), 2),): r for r in load(Q / "empirical.csv")}
cal = {key(r) + (round(100 * float(r["target"]), 2),): r for r in load(Q / "calibrated.csv")}


def source_note():
    file = Q / "encoding_check.csv"
    if file.is_file():
        diagnostic = next((r for r in load(file) if r["indicator"] == "long_edge != 512"), None)
        if diagnostic:
            return f"Image size predicts the expanded CC3M split (AUC {float(diagnostic['AUC']):.5f}). "
    return ""


def fetch(mode, t, k, a, lev=None, fixed=False):
    h = (M if mode == F and a == "CSA" else mode, t, k, a)
    if lev is None:
        return summ[h]
    return (cal if fixed else emp)[h + (float(lev),)]


def nlabel(mode):
    row = fetch(mode, "III", "eb", "CSA")
    return f"{int(row['N_member']):,} candidate members and {int(row['N_nonmember']):,} candidate non-members"


def name(k):
    return {
        "eb": "RN101 → EfficientNet-B0",
        "mv": "RN101 → MobileNetV3",
        "ms": "RN101 → MobileViT-S",
        "ref": "RN101 ‡",
    }[k]


def short(k):
    return dict(eb="EfficientNet-B0", mv="MobileNetV3", ms="MobileViT-S", ref="RN101 ‡")[k]


def fmt(x):
    return f"{float(x):.4f}"


def ci(r, k, unit=1, places=4, withmean=True):
    values = [
        float(r[k + s]) * unit for s in (("", "lo", "hi") if k != "AUC" else ("", "_lo", "_hi"))
    ]
    m, l, u = [f"{x:.{places}f}" for x in values]
    return (m + " " if withmean else "") + f"[{l}, {u}]"


def metric(t, mode, k, a):
    if mode in ["Archive", "Print"]:
        r = (old if mode == "Archive" else hist)[t, k, a]
        return [r["MIAcc"], r["AUC"]] + [
            r["TPR" + l] + " ± " + r["TPR" + l + "_SD"] for l in names[2:]
        ]
    r = fetch(mode, t, k, a)
    rate = lambda v: format(float(v), ".5f" if mode == S else ".4f")
    return [fmt(r["MIAcc_bal"]), fmt(r["AUC"])] + [
        rate(r["TPR" + l]) + " ± " + rate(r["SD" + l]) for l in names
    ]


def block(t, mode):
    source = mode in ["Archive", "Print"]
    cols = ["bAcc ↓" if mode in [S, L] else "MIAcc ↓", "AUC ↓"] + [
        "TPR@" + l + "%FPR ↓" for l in (names[2:] if source else names)
    ]
    return ["Privacy-protected models"] + cols * 2, [
        [name(k)] + metric(t, mode, k, A[0]) + metric(t, mode, k, A[1]) for k in MODELS_LIST
    ]


def counts(t, mode):
    rows = []
    for k in MODELS_LIST:
        for a in A:
            v = [short(k), a, ci(fetch(mode, t, k, a), "AUC")]
            for l in names[:3]:
                r = fetch(mode, t, k, a, l)
                v += [r["TP"] + " / " + r["FP"], ci(r, "TPR", places=5 if mode == S else 4)]
            rows.append(v)
    return ["Model", "Attack", "AUC [95% CI]"] + ["TP / FP", "TPR [95% CI]"] * 3, rows


def save_csvs():
    for mode in ["Archive", "Print", M, S, L, F]:
        rows = []
        for t in T:
            h, rr = block(t, mode)
            for r in rr:
                keys = ["table", "model"] + [
                    a + " " + v for a in A for v in h[1 : 1 + (len(h) - 1) // 2]
                ]
                rows.append(dict(zip(keys, [t] + r)))
        dump(Q / ("Tables_III_IV_" + mode + ".csv"), rows)
    rows = []
    for z in load(Q / "calibrated.csv"):
        if float(z["target"]) > 0.010001:
            continue
        rows.append(
            dict(
                attack=z["attack"],
                defense=name(z["model"]),
                seed="20261214",
                privacy_unit="unique image",
                threshold_source="separate negative calibration",
                threshold=z["cut"],
                comparison_rule=">",
                N_calibration_nonmember=z["N_cal"],
                N_member=z["N_member"],
                N_nonmember=z["N_nonmember"],
                target_FPR_percent=100 * float(z["target"]),
                TP=z["TP"],
                FN=z["FN"],
                FP=z["FP"],
                TN=z["TN"],
                achieved_FPR_percent=100 * float(z["FPR"]),
                FPR_CI95_low_percent=100 * float(z["FPRlo"]),
                FPR_CI95_high_percent=100 * float(z["FPRhi"]),
                FPR_one_sided95_upper_percent=100 * float(z["FPRupper95"]),
                TPR_percent=100 * float(z["TPR"]),
                TPR_CI95_low_percent=100 * float(z["TPRlo"]),
                TPR_CI95_high_percent=100 * float(z["TPRhi"]),
                AUC=z["AUC"],
                AUC_CI95_low=z["AUC_lo"],
                AUC_CI95_high=z["AUC_hi"],
                CI_method="Clopper-Pearson + stratified image bootstrap for AUC",
                repeated_training_runs=1,
                notes=TASK[z["table"]] + " / " + paper[z["protocol"]] + " / split proxies",
                table=z["table"],
                protocol=z["protocol"],
            )
        )
    dump(Q / "Low_FPR_Reporting_Template_filled.csv", rows)
    rows = []
    for t in T:
        for k in MODELS_LIST:
            for a in A:
                z = fetch(M, t, k, a)
                v = dict(
                    table=t,
                    model=name(k),
                    attack=a,
                    N_member=z["N_member"],
                    N_nonmember=z["N_nonmember"],
                    AUC=ci(z, "AUC"),
                )
                for l in names[:3]:
                    r = fetch(M, t, k, a, l)
                    v["TPR@" + l + "%"] = ci(r, "TPR")
                    v["TP/FP@" + l + "%"] = r["TP"] + "/" + r["FP"]
                rows.append(v)
    dump(Q / "Main_16.csv", rows)
    rows = []
    for t in T:
        for k in MODELS_LIST:
            for a in A:
                r = fetch(S, t, k, a)
                item = dict(
                    table=t,
                    model=name(k),
                    attack=a,
                    N_member=r["N_member"],
                    N_nonmember=r["N_nonmember"],
                    AUC=ci(r, "AUC"),
                )
                for l in names[:3]:
                    z = fetch(S, t, k, a, l)
                    item["TPR@" + l + "%"] = ci(z, "TPR", places=5)
                    item["TP/FP@" + l + "%"] = z["TP"] + "/" + z["FP"]
                rows.append(item)
    dump(Q / "Two_files_16.csv", rows)


if __name__ == "__main__":
    save_csvs()
