"""Rebuild direction-comparison figures from the audit CSVs. No model or score changes."""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXP = PROJECT_ROOT / "experiments/inverted_mia_audit"
T = EXP / "tables"
OUT = EXP / "figures"
OUT.mkdir(parents=True, exist_ok=True)
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator, FixedLocator, FuncFormatter
from PIL import Image
import numpy as np

TASKS = {"ImageNet": "ImageNet-1k", "Flickr30k": "Flickr30k"}
GROUPS = {
    "ViT-B-16": [
        "ViT-B-16",
        "EfficientNet-B0",
        "MobileNetV3",
        "ViT-T-16",
        "MobileViT-S",
        "ResNet18",
    ],
    "RN101": ["RN101", "EfficientNet-B0", "MobileNetV3", "MobileViT-S"],
}
ATT = {"CSA": "Cosine similarity attack", "WSA": "Weakly supervised attack"}
MODES = ["Original", "Inverted", "Calibrated"]
METRICS = ["MIAcc", "AUC", "TPR0.01", "TPR0.1", "TPR1", "TPR5", "TPR10"]
SOURCE = {"History": "history.csv", "Native": "native_summary.csv", "Paired": "paired_summary.csv"}
UNC = {
    "History": "archived resampling SD",
    "Native": "95% image bootstrap interval",
    "Paired": "SD across five paired seeds",
}
NAMES = {
    "T": "Teacher",
    "U": "Vanilla KD",
    "D": "Ours-head",
    "Native": "Original checkpoint",
    "Archive": "Reported checkpoint",
}
INK = "#15283A"
SLATE = "#415669"
HAIR = "#A1AFBB"
RULE = "#DBE3E9"
# Solid vs dashed lines preserve the original vs inverted distinction in grayscale.
HIST = {
    ("CSA", "Original"): ("#15609D", "-", "o", 5.3, True),
    ("CSA", "Inverted"): ("#1E889A", (0, (4.0, 2.4)), "o", 6.2, False),
    ("WSA", "Original"): ("#B44C26", "-", "s", 5.0, True),
    ("WSA", "Inverted"): ("#9B4779", (0, (4.0, 2.4)), "s", 6.2, False),
}
ADAPT = {
    "Original": ("#185F9D", "-", "o", 5.0, True),
    "Inverted": ("#C55427", (0, (4.0, 2.2)), "s", 5.2, True),
    "Calibrated": ("#037C70", (0, (1, 2.3)), "D", 8.5, False),
}
mpl.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "font.size": 11,
        "pdf.fonttype": 42,
        "pdf.compression": 8,
        "svg.fonttype": "none",
        "axes.unicode_minus": True,
        "axes.linewidth": 0.7,
        "axes.edgecolor": HAIR,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "path.simplify": False,
        "svg.hashsalt": "inverted-audit-v1",
    }
)


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p, rows):
    assert len(rows) > 0
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load(setname):
    path = T / SOURCE[setname]
    rows = read(path)
    result = {}
    if setname == "History":
        assert len(rows) == 40
    for i, row in enumerate(rows, 2):
        t, g, k, a = [row[col] for col in ("Task", "Group", "Model", "Attack")]
        if t not in TASKS or g not in GROUPS or a not in ATT or k not in GROUPS[g]:
            continue

        def collect(arm, mode, metric, y, lo, hi, sd):
            key = (t, g, k, a, arm, mode, metric)
            assert key not in result, key
            assert all(map(math.isfinite, [y, lo, hi])) and 0 <= y <= 1 and lo <= hi, key
            result[key] = (y, lo, hi, sd, i)

        if setname == "History":
            for metric in METRICS[:2]:
                sd = float(row[metric + "_SD"])
                assert math.isclose(
                    float(row[metric]) + float(row["Inv" + metric]), 1.0, abs_tol=1e-12
                )
                assert math.isclose(float(row.get("Inv" + metric + "_SD", sd)), sd)
                for mode, prefix in [("Original", ""), ("Inverted", "Inv")]:
                    y = float(row[prefix + metric])
                    collect("Archive", mode, metric, y, y - sd, y + sd, sd)
        else:
            arm, mode, metric = [row[c] for c in ("Arm", "Mode", "Metric")]
            if metric not in METRICS or mode not in MODES:
                continue
            sd = row.get("SD", "")
            collect(
                arm,
                mode,
                metric,
                float(row["Mean"]),
                float(row["Lo"]),
                float(row["Hi"]),
                float(sd) if sd else "",
            )
    return result


def series(setname, metric, attack, condition, data):
    hist = setname == "History"
    combos = list(HIST) if hist else [(attack, mode) for mode in MODES]
    res = {}
    for t in TASKS:
        for group, models in GROUPS.items():
            panel = {}
            for a, mode in combos:
                points = []
                for ix, model in enumerate(models):
                    arm = (
                        "Archive"
                        if hist
                        else "Native"
                        if setname == "Native"
                        else ("T" if ix == 0 else condition)
                    )
                    key = (t, group, model, a, arm, mode, metric)
                    y, lo, hi, sd, number = data[key]
                    points.append(
                        dict(
                            Task=t,
                            Group=group,
                            Model=model,
                            Position=ix + 1,
                            Attack=a,
                            Arm=arm,
                            Mode=mode,
                            Metric=metric,
                            Mean=y,
                            SD=sd,
                            Lo=lo,
                            Hi=hi,
                            Band=UNC[setname],
                            Source=SOURCE[setname],
                            SourceLine=number,
                        )
                    )
                panel[a, mode] = points
            res[t, group] = panel
    return res


def style(v, legend=False):
    color, ls, m, size, filled = v
    return dict(
        color=color,
        lw=1.78 if filled else 1.55,
        linestyle=ls,
        marker=m,
        ms=size * (1.05 if legend else 1),
        mfc=color if filled else "none",
        mec="white" if filled else color,
        mew=0.65 if filled else 1.28,
    )


def label(m):
    if m == "MIAcc":
        return ("Membership inference accuracy", "MIAcc")
    if m == "AUC":
        return ("Area under the ROC curve", "ROC AUC")
    return ("True positive rate at " + m[3:] + "% FPR", "TPR")


def axes_scale(panels, metric, where):
    points = [p for panel in panels.values() for pp in panel.values() for p in pp]
    low = min(min(p["Lo"], p["Mean"]) for p in points)
    high = max(max(p["Hi"], p["Mean"]) for p in points)
    threshold = float(metric[3:]) / 100 if metric.startswith("TPR") else 0.5
    low = min(low, threshold)
    high = max(high, threshold)
    step = 0.0005 if metric.startswith("TPR") else 0.015
    if where == "History":
        low, high = 0.0, 1.0
    if metric.startswith("TPR"):
        low = min(low, 0)
    delta = max(high - low, step)
    if high - low < step:
        low = low if metric.startswith("TPR") else threshold - step / 2
        high = low + step
    ticks = MaxNLocator(nbins=5, steps=[1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]).tick_values(low, high)
    lowp = low - delta * 0.065
    highp = high + delta * 0.065
    ticks = np.array([n for n in ticks if max(0.0, lowp) <= n <= min(1.0, highp)])
    if where == "History":
        ticks = np.arange(0.0, 1.01, 0.2)
    dg = 1 if delta >= 0.55 else 2 if delta >= 0.065 else 3 if delta >= 0.006 else 4
    return (lowp, highp), ticks, dg, threshold


def plot_page(setname, metric, attack, arm, data, path, pdf, dpi):
    hist = setname == "History"
    native = setname == "Native"
    panels = series(setname, metric, attack, arm, data)
    scale_panels = panels.copy()
    if setname == "Paired":
        other = series(setname, metric, attack, "D" if arm == "U" else "U", data)
        scale_panels.update({("other", k): v for k, v in other.items()})
    limits, ticks, dg, ref = axes_scale(scale_panels, metric, setname)
    fig = plt.figure(figsize=(12, 7.45))
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=(6, 4),
        left=0.074,
        right=0.981,
        bottom=0.143,
        top=0.803,
        wspace=0.153,
        hspace=0.355,
    )
    title, axis = label(metric)
    top = {
        "History": "Archived evaluations",
        "Native": "CC3M proxy labels",
        "Paired": "Projection stage",
    }[setname]
    if not hist:
        title += "   /   " + ATT[attack]
    if setname == "Paired":
        top += "   ·   " + NAMES[arm]
    fig.text(0.029, 0.95, title, ha="left", va="center", size=18.2, weight="bold")
    fig.text(0.976, 0.95, top, ha="right", va="center", size=12.5, color=SLATE)
    fig.add_artist(
        Line2D([0.029, 0.976], [0.914, 0.914], color=RULE, lw=0.92, transform=fig.transFigure)
    )
    legends = []
    if hist:
        for (a, mode), sty in HIST.items():
            legends.append(Line2D([], [], label=a + "  " + mode.lower(), **style(sty, True)))
    else:
        for md, sty in ADAPT.items():
            legends.append(
                Line2D(
                    [],
                    [],
                    label="Validation-calibrated" if md == "Calibrated" else md,
                    **style(sty, True),
                )
            )
    legends.append(
        Line2D(
            [],
            [],
            ls=(0, (2.2, 2.5)),
            color="#758798",
            lw=1.0,
            label=("Diagonal ROC at FPR cap" if metric.startswith("TPR") else "Chance level"),
        )
    )
    fig.legend(
        handles=legends,
        ncol=len(legends),
        bbox_to_anchor=(0.5, 0.882),
        loc="center",
        frameon=False,
        fontsize=11.4,
        columnspacing=2.35,
        handlelength=3.1,
        handletextpad=0.65,
    )
    csvrows = []
    xs = []
    for i, ((task, group), panel) in enumerate(panels.items()):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        title = f"({'abcd'[i]})   {TASKS[task]}   /   {group} reference"
        ax.set_title(title, loc="left", fontsize=12.1, fontweight="bold", pad=8)
        labs = (
            ["Teacher", "EffNet-B0", "MobileNetV3", "ViT-T-16", "MobileViT-S", "ResNet18"]
            if group == "ViT-B-16"
            else ["Teacher", "EffNet-B0", "MobileNetV3", "MobileViT-S"]
        )
        x = np.arange(1, len(labs) + 1)
        ax.set_xticks(x, labs)
        ax.set_xlim(0.55, len(labs) + 0.48)
        ax.tick_params(axis="x", labelsize=10.25, pad=6, length=0)
        ax.tick_params(axis="y", labelsize=10.1, pad=5, length=0)
        ax.set_ylim(*limits)
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:.{dg}f}"))
        if i % 2 == 0:
            ax.set_ylabel(axis, labelpad=8, fontsize=11.4)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=RULE, lw=0.6)
        ax.axhline(ref, color="#758798", zorder=1, ls=(0, (2.2, 2.5)), lw=1.0)
        for j, ((a, md), points) in enumerate(panel.items()):
            sty = HIST[a, md] if hist else ADAPT[md]
            y, lo, hi = ([p[m] for p in points] for m in ("Mean", "Lo", "Hi"))
            assert min(lo) >= limits[0] and max(hi) <= limits[1]
            ax.fill_between(
                x,
                lo,
                hi,
                color=sty[0],
                alpha=0.235 if hist else 0.158,
                linewidth=0,
                zorder=2 + j * 0.05,
            )
            stroke = style(sty)
            if hist:
                stroke["lw"] = 1.35
                for boundary in (lo, hi):
                    ax.plot(x, boundary, color=sty[0], lw=0.48, alpha=0.34, zorder=3)
            ax.plot(x, y, zorder=4 + j * 0.05, **stroke)
            csvrows.extend([dict(Panel="abcd"[i], **row) for row in points])
        xs.append(ax)
    if hist:
        line1 = "Bands show ±1 resampling SD for fixed checkpoints. Inversion preserves the SD of both accuracy and AUC."
        line2 = "CSA uses paired cosine similarity. WSA uses a weakly supervised classifier. EffNet-B0 denotes EfficientNet-B0."
    elif native:
        line1 = "Bands show 95% image bootstrap intervals. The CC3M proxy labels identify dataset splits, with no verified training membership."
        line2 = "Held-out calibration fixes the score direction and decision threshold. EffNet-B0 denotes EfficientNet-B0."
    else:
        line1 = "Bands show ±1 sample SD across five paired seeds. Membership refers to training the added projections on frozen backbones."
        line2 = "The teacher is shared across student conditions. EffNet-B0 denotes EfficientNet-B0. Calibration uses separate images."
    if metric.startswith("TPR"):
        line2 = "The calibrated curve uses the validation-selected score direction. Each TPR comes from the empirical test ROC at the stated FPR cap."
    if metric == "TPR0.01" and setname == "Paired":
        line2 = "With 5,000 test non-members, a 0.01% cap allows zero false positives. Each curve uses the empirical test ROC."
    if metric.startswith("TPR") and setname == "Paired":
        line1 = "Bands show ±1 sample SD across five paired seeds, with no truncation at zero. Only the added projection stage is evaluated."
    fig.add_artist(
        Line2D([0.029, 0.976], [0.087, 0.087], color=RULE, lw=0.92, transform=fig.transFigure)
    )
    fig.text(0.029, 0.059, line1, ha="left", va="center", fontsize=10.5, color=SLATE)
    fig.text(0.029, 0.029, line2, ha="left", va="center", fontsize=10.5, color=SLATE)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in xs:
        bb = [obj.get_window_extent(renderer) for obj in ax.get_xticklabels()]
        assert min(b.x0 - a.x1 for a, b in zip(bb, bb[1:])) > 1, (metric, bb)
    assert all(o.get_window_extent(renderer).x1 < fig.bbox.x1 for o in fig.texts)
    assert len(csvrows) == (80 if hist else 60)
    fig.savefig(str(path) + ".pdf")
    fig.savefig(str(path) + ".svg")
    fig.savefig(str(path) + ".png", dpi=dpi, pil_kwargs={"compress_level": 4})
    pdf.savefig(fig)
    if hist:
        fig.savefig(str(path) + "_preview.png", dpi=110)
    if (native and metric == "MIAcc" and attack == "WSA") or (
        setname == "Paired" and metric == "TPR0.01" and attack == "WSA" and arm == "D"
    ):
        fig.savefig(OUT / (setname + "_preview.png"), dpi=98)
    plt.close(fig)
    dump(Path(str(path) + ".csv"), csvrows)
    return csvrows


def create_set(setname, dpi):
    data = load(setname)
    path = OUT / setname
    path.mkdir(exist_ok=True)
    book = OUT / (setname + ".pdf")
    pages = []
    combined = []
    attacks = ["both"] if setname == "History" else list(ATT)
    arms = ["U", "D"] if setname == "Paired" else ["Archive" if setname == "History" else "Native"]
    metrics = (
        METRICS[:2] if setname == "History" else [m for m in METRICS if m in {k[-1] for k in data}]
    )
    if setname != "History":
        assert {"AUC", "MIAcc", "TPR1", "TPR5", "TPR10"} <= set(metrics)
    with PdfPages(
        book,
        metadata={
            "Title": setname + " | Membership inference score directions",
            "Creator": "Matplotlib",
        },
    ) as pdf:
        for metric in metrics:
            for a in attacks:
                for arm in arms:
                    name = (
                        metric.replace(".", "p")
                        + ("_" + a if a != "both" else "")
                        + ("_" + arm if setname == "Paired" else "")
                    )
                    rows = plot_page(setname, metric, a, arm, data, path / name, pdf, dpi)
                    p = len(pages) + 1
                    combined.extend([dict(Page=p, File=name, **r) for r in rows])
                    pages.append(
                        dict(
                            Page=p,
                            File=name,
                            Metric=metric,
                            Attack=a,
                            Condition=NAMES[arm],
                            Values=len(rows),
                        )
                    )
    dump(OUT / (setname + "_data.csv"), combined)
    dump(OUT / (setname + "_pages.csv"), pages)
    print(setname, len(pages), "pages", len(combined), "plotted values", flush=True)


def check():
    sets = {}
    for name in SOURCE:
        book = OUT / (name + ".pdf")
        if not book.exists():
            continue
        pages = read(OUT / (name + "_pages.csv"))
        rows = read(OUT / (name + "_data.csv"))
        assert len(pages) == int(
            re.search(
                r"Pages:\s+(\d+)", subprocess.check_output(["pdfinfo", str(book)], text=True)
            )[1]
        )
        data = load(name)
        verified = set()
        for page in pages:
            prefix = str(OUT / name / page["File"])
            with Image.open(prefix + ".png") as im:
                assert im.width >= 3600 and im.height >= 2200
                im.verify()
            ET.parse(prefix + ".svg")
            assert Path(prefix + ".pdf").read_bytes().startswith(b"%PDF-")
            assert len(read(Path(prefix + ".csv"))) == int(page["Values"])
        for row in rows:
            key = tuple(
                row[x] for x in ("Task", "Group", "Model", "Attack", "Arm", "Mode", "Metric")
            )
            yy, lo, hi, sd, ln = data[key]
            assert float(row["Mean"]) == yy and float(row["Lo"]) == lo and float(row["Hi"]) == hi
            assert str(ln) == row["SourceLine"]
            verified.add(key)
        assert len(verified) == len(data), (name, len(verified), len(data))
        sets[name] = dict(
            pages=len(pages),
            plotted=len(rows),
            unique=len(verified),
            source=SOURCE[name],
            source_sha256=digest(T / SOURCE[name]),
            book_sha256=digest(book),
        )
    (OUT / "audit.json").write_text(json.dumps(sets, indent=2) + "\n")
    print("Checked", sets.keys(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sets", nargs="*")
    parser.add_argument("--dpi", type=int, default=400)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if not args.check_only:
        for name in args.sets or SOURCE:
            assert name in SOURCE and args.dpi >= 300
            create_set(name, args.dpi)
    check()


if __name__ == "__main__":
    main()
