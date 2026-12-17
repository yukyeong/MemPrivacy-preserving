"""SafetyScore_18 dimensions, source colors and rectangular frames. No synthetic values."""

import json
from config import GROUPS, KD_OUTPUT_DIR, STUDENTS, TASKS, dump, read, save, short
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
from matplotlib.lines import Line2D
from PIL import Image

mpl.rcParams.update(
    {
        "font.family": "Liberation Serif",
        "font.size": 12,
        "axes.linewidth": 0.78,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": True,
        "axes.grid": False,
    }
)
TABLES = KD_OUTPUT_DIR / "tables"
ORIGIN = KD_OUTPUT_DIR / "Origin"
PLOTS = KD_OUTPUT_DIR / "figures"
checks = json.loads((TABLES / "verification.json").read_text())
METHODS = checks["Methods"]
EP = checks["Epochs"]
pres = [
    "MIAcc",
    "AUC",
    "TPR@1%FPR",
    "TPR@5%FPR",
    "TPR@10%FPR",
    "CalAcc",
    "CalAUC",
    "CalTPR1",
    "CalTPR5",
    "CalTPR10",
]
metrics = {
    "ImageNet": ["Top-1", "Top-5", "Top-10", "NLL", "TrueCos", "Agree@1", "KL"],
    "Flickr30k": [
        "I2T-R@1",
        "I2T-R@5",
        "I2T-R@10",
        "T2I-R@1",
        "T2I-R@5",
        "T2I-R@10",
        "mR",
        "TrueCos",
        "Agree@1",
        "KL",
    ],
}
colors = ["#1f77b4", "#ff7f0e", "#8b6396", "#8694b7", "#76bcb8", "#82d485", "#f6d623"]
labels = {
    "MIAcc": "MIAcc (fixed threshold 0.5)",
    "AUC": "ROC AUC",
    "CalAcc": "MIAcc (validation threshold)",
    "CalAUC": "AUC (validation direction)",
    "CalTPR1": "TPR at 1% FPR (validation direction)",
    "CalTPR5": "TPR at 5% FPR (validation direction)",
    "CalTPR10": "TPR at 10% FPR (validation direction)",
    "TrueCos": "Matched cosine similarity",
    "Agree@1": "Top-1 agreement",
    "KL": "KL divergence (nats)",
    "mR": "Mean recall",
    "NLL": "Negative log-likelihood",
}


def title(n):
    return labels.get(
        n,
        n.replace("TPR@", "TPR at ")
        .replace("%FPR", "% FPR")
        .replace("I2T-R", "Image to text   R")
        .replace("T2I-R", "Text to image   R")
        + (" accuracy" if n.startswith("Top-") else ""),
    )


style = ["--", "--", "-", "-", "-", "-", "-"]
BOOKS = ["ScLlama1", "ScLlama2", "ScMistral", "ScAlpaca"]


def slug(x):
    return x.replace("@", "_").replace("%", "pct").replace(" ", "_")


def line(i, name=None):
    return dict(
        color=colors[i],
        ls=style[i],
        lw=1.45 if i == 6 else 1.23,
        marker="o",
        ms=4.4,
        mew=0.42,
        mec="#b09708" if i == 6 else colors[i],
        label=name or METHODS[i],
    )


def ranges(arr):
    lo, hi = min(a[0] for a in arr), max(a[1] for a in arr)
    d = max(hi - lo, 0.005)
    return (lo - 0.075 * d, hi + 0.075 * d)


def bounds(s):
    return ranges([(v[2], v[3]) for a in s.values() for v in a])


def emit(panel, s):
    for name, vs in s.items():
        for ep, (mu, hw, lo, hi) in zip(EP, vs):
            yield dict(
                Model=panel,
                Series=name,
                InverseBeta=ep,
                Mean=mu,
                HalfWidth_3SD=hw,
                Lower=lo,
                Upper=hi,
            )


def wide(s):
    for j, ep in enumerate(EP):
        r = {"Position": j + 1}
        for i, k in enumerate(["Mean", "HalfWidth_3SD"]):
            for m, vs in s.items():
                r[m + "_" + k] = vs[j][i]
        for m, vs in s.items():
            r[m + "_Upper"] = vs[j][3]
            r[m + "_Lower"] = vs[j][2]
        r.update(Epoch=ep, Tick=str(ep))
        assert len(r) == 31
        yield r


def owrite(name, heads, data, note, ylabel):
    assert len(data) == 4
    path = ORIGIN / "panels" / name
    config = {
        "id": name,
        "methods": METHODS,
        "ticks": EP,
        "header": note,
        "ylabel": ylabel,
        "panels": [],
    }
    c = []
    for wb, head, s in zip(BOOKS, heads, data):
        c.extend(emit(head, s))
        dump(path / (wb + ".csv"), wide(s))
        config["panels"].append(dict(book=wb, name=head, limits=bounds(s)))
    assert len(c) == 196
    dump(path / "SafetyScore_18.csv", c)
    save(path / "graph.json", config)


def plot(heads, data, value, caption, context, target, bundle, orig=False):
    cols = len(heads) // 2
    width = 12 if cols == 2 else 16.5
    fig, axes = plt.subplots(2, cols, figsize=(width, 9.05))
    fig.subplots_adjust(
        left=0.076 if cols == 2 else 0.057,
        right=0.978,
        bottom=0.156,
        top=0.882,
        wspace=0.17,
        hspace=0.258,
    )
    fig.text(0.5, 0.97, caption, fontsize=17.4, ha="center", va="center", weight="bold")
    fig.text(0.5, 0.937, context, ha="center", va="center", fontsize=12.1, color="#393939")
    for i, (ax, head, s) in enumerate(zip(axes.flat, heads, data)):
        for j, (name, vs) in enumerate(s.items()):
            pts = np.array(vs)
            x = np.arange(len(pts)) + 1
            c = [0, 1][j] if orig else j
            ax.fill_between(
                x,
                pts[:, 2],
                pts[:, 3],
                color=colors[c],
                alpha=0.20 if j < 2 else 0.155,
                linewidth=0,
                zorder=1,
            )
            ax.plot(x, pts[:, 0], **line(c, name), zorder=3 + j * 0.01)
        ax.set_title(head, pad=7, fontsize=15.4)
        ax.set_xlim(0.70, len(x) + 0.30)
        ax.set_xticks(
            x,
            ["EB0", "MV3", "ViT-T", "MViT-S", "RN18"][: len(x)]
            if orig and len(x) == 5
            else (["EB0", "MV3", "MViT-S"] if orig else EP),
        )
        low, high = bounds(s)
        ax.set_ylim(low, high)
        ax.yaxis.set_major_locator(MaxNLocator(5, min_n_ticks=4))
        ax.yaxis.set_major_formatter(
            FormatStrFormatter(
                "%.4f"
                if high - low < 0.01
                else ("%.3f" if high - low < 0.12 else ("%.2f" if high - low < 1.3 else "%.1f"))
            )
        )
        ax.tick_params(axis="both", labelsize=11.6, pad=3.5, direction="out", length=3.3)
        if i % cols == 0:
            ax.set_ylabel(value, fontsize=12.5 if len(value) > 30 else 14, labelpad=8)
        if i >= cols:
            ax.set_xlabel(
                "Student architecture" if orig else "Projection epoch", fontsize=14, labelpad=4
            )
    handles = [Line2D([], [], **line(i, m)) for i, m in enumerate(data[0])]
    leg = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.044),
        ncol=len(handles),
        borderpad=0.43,
        handlelength=2.4,
        columnspacing=1.25,
        handletextpad=0.37,
        frameon=True,
        fancybox=False,
        edgecolor="#b5b5b5",
        fontsize=11.65,
    )
    leg.get_frame().set_linewidth(0.7)
    note = (
        "Archive summaries   ·   Mean ± 3 logged SD   ·   Groups denote references only"
        if orig
        else "Frozen encoders   ·   Five paired seeds   ·   Mean ± 3 sample SD   ·   Teacher fixed after epoch 10   ·   Epochs equally spaced"
    )
    fig.text(0.5, 0.021, note, ha="center", fontsize=11.2, color="#393939")
    target.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(target.with_suffix(".pdf"))
    fig.savefig(target.with_suffix(".png"), dpi=176)
    if bundle is not None:
        bundle.savefig(fig)
    plt.close(fig)


def generate():
    PLOTS.mkdir(exist_ok=True)
    values = {}
    for v in read(TABLES / "all_nodes.csv"):
        key = tuple(v[n] for n in ["Group", "Student", "Task", "Protocol", "Metric", "Method"]) + (
            int(v["Epoch"]),
        )
        values[key] = tuple(float(v[n]) for n in ["Mean", "HalfWidth_3SD", "Lower", "Upper"])
    logs = {
        (v["Group"], v["Model"], v["Task"], v["Attack"], v["Metric"]): (
            float(v["Mean"]),
            float(v["HalfWidth_3SD"]),
        )
        for v in read(KD_OUTPUT_DIR / "original/logged_attacks.csv")
    }

    def lines(st, t, p, n):
        return {m: [values[g, st, t, p, n, m, ep] for ep in EP] for m in METHODS}

    for g, keys in GROUPS.items():
        gp = short(g)
        folder = PLOTS / g
        allst = [STUDENTS[k] for k in keys] + ["Group mean"]
        heads = [t + "   /   " + p for t in TASKS for p in ("CSA", "WSA")]
        csvdata = []
        arc = []
        with (
            PdfPages(PLOTS / (g + "_Summary.pdf")) as pdf,
            PdfPages(PLOTS / (g + "_ByStudent.pdf")) as supp,
            PdfPages(PLOTS / (g + "_Archive.pdf")) as old,
        ):
            for n in [
                "AUC",
                "CalAcc",
                "TPR@1%FPR",
                "MIAcc",
                "TPR@5%FPR",
                "TPR@10%FPR",
                "CalAUC",
                "CalTPR1",
                "CalTPR5",
                "CalTPR10",
            ]:
                name = slug(n)
                if n in pres[:5]:
                    arch = []
                    for t in TASKS:
                        for p in ("CSA", "WSA"):
                            d = {"Teacher reference": [], "Archived student": []}
                            for j, k in enumerate(keys):
                                for label, model in zip(d, [g, STUDENTS[k]]):
                                    mu, hw = logs[g, model, t, p, n]
                                    d[label].append((mu, hw, mu - hw, mu + hw))
                                    arc.append(
                                        dict(
                                            Model=t + " | " + p + " | " + n,
                                            Series=label,
                                            InverseBeta=j + 1,
                                            Mean=mu,
                                            HalfWidth_3SD=hw,
                                            Lower=mu - hw,
                                            Upper=mu + hw,
                                        )
                                    )
                            arch.append(d)
                    plot(
                        heads,
                        arch,
                        title(n),
                        g + "   /   Archived membership evaluations",
                        "EB0 = EfficientNet-B0     MV3 = MobileNetV3     MViT-S = MobileViT-S     ViT-T = ViT-T-16     RN18 = ResNet18",
                        folder / "Archive" / name,
                        old,
                        True,
                    )
                for k, st in zip(keys + ["macro"], allst):
                    ss = [lines(st, t, p, n) for t in TASKS for p in ("CSA", "WSA")]
                    info = (
                        g
                        + "     /     "
                        + (
                            st
                            if k != "macro"
                            else "Mean over " + str(len(keys)) + " student architectures"
                        )
                    )
                    note = "CSA = cosine similarity attack       WSA = weakly supervised attack       •       Second-stage membership"
                    path = folder / ("Overview" if k == "macro" else "ByStudent/" + k) / name
                    plot(heads, ss, title(n), info, note, path, pdf if k == "macro" else supp)
                    owrite(gp + "_" + k + "_" + name, heads, ss, info, title(n))
                    for h, s in zip(heads, ss):
                        csvdata.extend(emit(st + " | " + h + " | " + n, s))
            for t in TASKS:
                for n in metrics[t]:
                    ss = [lines(st, t, "Utility", n) for st in allst]
                    note = (
                        "Held-out evaluation   ·   "
                        + (
                            "20,942 images per seed"
                            if t == "ImageNet"
                            else "1,000 test images and 5,000 captions"
                        )
                        + "   ·   Group mean computed within seed"
                    )
                    plot(
                        allst,
                        ss,
                        title(n),
                        g + "    /    " + t + "    /    " + title(n),
                        note,
                        folder / t / slug(n),
                        pdf,
                    )
                    for h, s in zip(allst, ss):
                        csvdata.extend(emit(h + " | " + t + " | Utility | " + n, s))
            for k, st in zip(keys + ["macro"], allst):
                for name, t, ns in [
                    ("Classification", "ImageNet", ["Top-1", "Top-5", "Top-10", "Agree@1"]),
                    ("I2T", "Flickr30k", ["I2T-R@1", "I2T-R@5", "I2T-R@10", "mR"]),
                    ("T2I", "Flickr30k", ["T2I-R@1", "T2I-R@5", "T2I-R@10", "mR"]),
                    ("Alignment", "mixed", []),
                ]:
                    ts = (
                        [(t, n) for n in ns]
                        if ns
                        else [(t, n) for t in TASKS for n in ("TrueCos", "KL")]
                    )
                    owrite(
                        gp + "_" + k + "_" + name,
                        [q + "   /   " + title(n) for q, n in ts],
                        [lines(st, q, "Utility", n) for q, n in ts],
                        g + "  /  " + st,
                        "Score",
                    )
        dump(ORIGIN / (g + "_SafetyScore_18.csv"), csvdata)
        dump(ORIGIN / (g + "_Archive.csv"), arc)
        print(g, len(csvdata), flush=True)
    for g in GROUPS:
        for n in ("AUC", "CalAcc"):
            im = Image.open(PLOTS / g / "Overview" / (n + ".png"))
            im.thumbnail((1060, 810))
            im.save(PLOTS / (g + "_" + n + "_preview.png"))


if __name__ == "__main__":
    generate()
