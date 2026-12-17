"""Manuscript-style tables plus empirical count tables and independent-calibration supplement."""

import numpy as np
from pool import P
from layout_low import (
    A,
    F,
    L,
    M,
    MODELS_LIST,
    S,
    T,
    TASK,
    block,
    ci,
    counts,
    fetch,
    names,
    nlabel,
    paper,
    short,
    source_note,
)
from xml.sax.saxutils import escape
from zipfile import ZipFile, ZIP_DEFLATED

NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W = 18800
INK = "101A27"
GRAY = "344B5C"
TEAL = "085C63"
PINK = "FFBFBF"
BLUE = "C1C3FF"


def para(s, size=22, bold=False, align="center", b=0, a=0, line=300, col=INK, page=False):
    r = (
        f'<w:rPr><w:rFonts w:ascii="Liberation Serif" w:hAnsi="Liberation Serif" w:eastAsia="Noto Serif CJK SC"/><w:sz w:val="{size}"/><w:color w:val="{col}"/>'
        + ("<w:b/>" if bold else "")
        + "</w:rPr>"
    )
    prop = f'<w:spacing w:before="{b}" w:after="{a}" w:line="{line}" w:lineRule="exact"/><w:jc w:val="{align}"/><w:widowControl w:val="0"/>'
    if page:
        prop += "<w:pageBreakBefore/>"
    return (
        "<w:p><w:pPr>"
        + prop
        + "</w:pPr><w:r>"
        + r
        + '<w:t xml:space="preserve">'
        + escape(str(s))
        + "</w:t></w:r></w:p>"
    )


def line(s, style="single", th=7):
    return f'<w:{s} w:val="{style}" w:sz="{th}" w:color="172331"/>'


def tab(h, rows, groups, widths, size=20, hh=306, heads=18, kind="scores"):
    factor = W / sum(widths)
    widths = [round(q * factor) for q in widths]
    widths[-1] += W - sum(widths)
    assert len(widths) == len(h)
    tb = (
        f'<w:tbl><w:tblPr><w:tblW w:w="{W}" w:type="dxa"/><w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="30" w:type="dxa"/><w:right w:w="30" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid>'
        + "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
        + "</w:tblGrid>"
    )
    caps = np.cumsum([s for s, v in groups])

    def row(els, ix):
        nonlocal tb
        tb += "<w:tr><w:trPr><w:cantSplit/></w:trPr>"
        pos = 0
        for span, txt in els:
            end = pos + span
            p = f'<w:tcW w:w="{sum(widths[pos:end])}" w:type="dxa"/>'
            if span > 1:
                p += f'<w:gridSpan w:val="{span}"/>'
            borders = ""
            if ix == -2:
                borders += line("top", "single", 12)
            if ix == -1:
                borders += line("bottom", "single", 6)
            if ix == len(rows) - 1:
                borders += line("bottom", "single", 12)
            if end in caps[:-1]:
                borders += line("right", "double" if end == 1 else "single", 6)
            if (
                ix >= 0
                and ix < len(rows) - 1
                and (
                    (kind == "scores" and ix == 2)
                    or (kind == "counts" and ix % 2 == 1)
                    or (kind == "fix" and ix % 3 == 2)
                )
            ):
                borders += line("bottom", "single", 4)
            if borders:
                p += "<w:tcBorders>" + borders + "</w:tcBorders>"
            if ix == -1 and pos:
                color = (
                    "E3EDF2"
                    if kind != "scores"
                    else (BLUE if txt.startswith("AUC") or "10%FPR" in txt else PINK)
                )
                p += f'<w:shd w:fill="{color}"/>'
            if ix == -2 and kind != "scores":
                p += '<w:shd w:fill="F1F6F8"/>'
            p += '<w:noWrap/><w:vAlign w:val="center"/>'
            fs = size + 2 if ix == -2 else (heads if ix == -1 and pos > 0 else size)
            tx = para(
                txt,
                fs,
                ix == -2 or (ix >= 0 and kind == "counts" and pos == 1),
                "left" if pos == 0 else "center",
                line=hh + (28 if ix < 0 else 0),
            )
            tb += "<w:tc><w:tcPr>" + p + "</w:tcPr>" + tx + "</w:tc>"
            pos = end
        assert end == len(h)
        tb += "</w:tr>"

    row(groups, -2)
    row([(1, w) for w in h], -1)
    for j, r in enumerate(rows):
        row([(1, z) for z in r], j)
    return tb + "</w:tbl>"


def write(name, pages, height=14800):
    sec = f'<w:sectPr><w:pgSz w:w="{W + 1200}" w:h="{height}" w:orient="landscape"/><w:pgMar w:top="550" w:bottom="460" w:left="600" w:right="600" w:header="180" w:footer="180" w:gutter="0"/></w:sectPr>'
    with ZipFile(P / (name + ".docx"), "w", ZIP_DEFLATED) as f:
        f.writestr(
            "[Content_Types].xml",
            """<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>""",
        )
        f.writestr(
            "_rels/.rels",
            """<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>""",
        )
        f.writestr(
            "word/document.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="'
            + NS
            + '"><w:body>'
            + "".join(pages)
            + sec
            + "</w:body></w:document>",
        )


def title(t, label, br):
    return para(
        "TABLE " + t + "     •     " + TASK[t].upper() + " CHECKPOINTS",
        28,
        True,
        b=10,
        a=52,
        line=400,
        page=br,
    ) + para(label, 32, True, a=86, line=460)


def desc(s):
    return para(s, 22, False, "left", b=72, line=298, col=GRAY)


def hd(s):
    return para(s, 24, True, "left", b=143, a=58, line=346, col=TEAL)


def scores(t, mode):
    h, rows = block(t, mode)
    if mode == S:
        rows = [[v.replace(" ± ", "±") for v in row] for row in rows]
    z = (len(h) - 1) // 2
    w = [890, 860] + [1480] * (z - 2)
    if mode == S:
        w = [825, 805] + [1550] * 5
    return tab(
        h,
        rows,
        [(1, ""), (z, "Cosine Similarity Attack"), (z, "Weakly Supervised Attack")],
        [2590] + 2 * w,
        17 if mode == S else (19 if z == 7 else 21),
        311,
        16 if z == 7 else 19,
    )


def counter(t, mode):
    h, rows = counts(t, mode)
    return tab(
        h,
        rows,
        [(3, "Evaluation"), (2, "FPR ≤ 0.01%"), (2, "FPR ≤ 0.1%"), (2, "FPR ≤ 1%")],
        [1700, 825, 2480] + 3 * [1230, 2590],
        18 if mode == S else 20,
        324,
        19,
        "counts",
    )


def mainpage(t, mode, br):
    m = fetch(mode, t, "ref", "CSA")
    z = title(t, "Membership inference with RN101 and its three student architectures", br)
    z += hd("A    Archived results from the original evaluation")
    z += scores(t, "Archive")
    z += desc(
        "The last logged draw contains 1,014 members and 1,014 non-members. The original logs report averages and resampling SDs. MobileNetV3 values follow the matched RN101 log. The averages do not identify the missing low-FPR counts."
    )
    z += hd("B    Low-FPR re-evaluation    /    " + nlabel(mode))
    z += scores(t, mode)
    z += desc(
        "Fixed target and attack checkpoints. Official CC3M split membership is a proxy for pretraining exposure. No per-example inclusion ledger was available. Overlap with panel A is unknown."
    )
    z += hd("C    Empirical ROC counts and uncertainty for panel B")
    z += counter(t, mode)
    z += desc(
        "The empirical point is the last observed ROC point within each false-positive budget. TP and FP are counts. Accuracy, AUC and rates are fractions. The decision threshold for accuracy is 0.5."
    )
    n = int(fetch(S, t, "ref", "CSA")["N_nonmember"])
    if mode == S:
        z += desc(
            f"Both test pools come from the two supplied lists. bAcc weights the two classes equally. With {n:,} negatives, the three budgets are {n // 10000}, {n // 1000} and {n // 100} FP. The first column reports the zero-FP operating point."
        )
    else:
        z += desc(
            f"The negative set combines {n:,} unique images from the supplied CSV with {10000 - n:,} other official validation images. The three FP budgets are 1, 10 and 100."
        )
    z += desc(
        "Panel B reports TPR ± bootstrap SD. Panel C gives pointwise 95% percentile intervals from 2,000 stratified image resamples. The threshold is reselected in each resample. Extreme-tail intervals can be unstable."
    )
    z += desc(
        "‡ RN101 is the task-specific reference. CSA denotes the cosine similarity attack and WSA the weakly supervised attack. All scores retain their original direction."
    )
    z += desc(
        source_note()
        + "Original WSA training IDs are unavailable. Source differences can confound estimates of membership leakage."
    )
    return z


def supplementary(t, mode, br):
    z = title(t, paper[mode], br)
    z += desc(
        "Test population    /    "
        + nlabel(mode)
        + ".   Each image contributes one image–caption pair. All values are conditional on the selected checkpoints."
    )
    z += hd("A    Empirical estimates    /    TPR ± bootstrap SD") + scores(t, mode)
    z += hd("B    Counts and pointwise 95% bootstrap intervals") + counter(t, mode)
    if mode == L:
        z += desc(
            "Filename diagnostic only. The local CSV is treated as positive and the local val TSV as negative. Their official CC3M identities are reversed. This panel must not be used to claim protection."
        )
    if mode == S:
        z += desc(
            "Only the two requested lists enter this test. The official training pool is positive. The CSV is the validation subset. The 0.01% budget permits no false positives, so the attainable point has zero empirical FP."
        )
    if mode == F:
        z += desc(
            "The eight WSA classifiers are refitted on disjoint images. CSA is reused for comparison. The target checkpoints are unchanged. The split labels remain proxies for pretraining inclusion."
        )
    z += desc(
        "bAcc gives equal weight to the two classes at the 0.5 decision threshold. AUC values below 0.5 may carry a signal in the reverse direction. This page applies no test-set sign change."
    )
    z += hd("C    Independent calibration    /    Observed FP counts for the three nominal levels")
    a = [["Model", "Attack", "0.01%", "0.1%", "1%", "Model", "Attack", "0.01%", "0.1%", "1%"]]
    for k in MODELS_LIST:
        row = []
        for attk in A:
            row.extend(
                [short(k), attk] + [fetch(mode, t, k, attk, l, True)["FP"] for l in names[:3]]
            )
        a.append(row)
    z += tab(
        a[0],
        a[1:],
        [(5, "Cosine Similarity Attack"), (5, "Weakly Supervised Attack")],
        [2, 1, 1, 1, 1] * 2,
        19,
        283,
        18,
        "compact",
    )
    z += desc(
        "Calibration fixes thresholds before test scores are examined. Achieved FPR can exceed the nominal target. The complete operating points, threshold values and exact intervals are in the workbook."
    )
    return z


def calibrated(t, br):
    z = title(t, "Held-out evaluation of independently calibrated thresholds", br)
    z += desc(
        "For each target and attack, 2,000 separate CC3M validation images set the thresholds. Each test uses 10,000 candidate members and 10,000 candidate non-members. No score is flipped."
    )
    z += hd(
        "Observed rates and exact 95% intervals    /    Test rule: score strictly greater than threshold".replace(
            "Test rule: score strictly greater than threshold",
            "Test scores must exceed the threshold",
        )
    )
    h = [
        "Model",
        "Attack",
        "Target FPR",
        "Threshold",
        "TP",
        "FP",
        "TPR [95% CI]",
        "Achieved FPR [95% CI]",
        "FPR upper 95%",
    ]
    rows = []
    for k in MODELS_LIST:
        for a in A:
            for l in names[:3]:
                r = fetch(M, t, k, a, l, True)
                rows.append(
                    [
                        short(k),
                        a,
                        l + "%",
                        f"{float(r['cut']):.8f}",
                        r["TP"],
                        r["FP"],
                        ci(r, "TPR", 100, 3),
                        ci(r, "FPR", 100, 3),
                        f"{float(r['FPRupper95']) * 100:.4f}",
                    ]
                )
    z += tab(
        h,
        rows,
        [
            (2, "Frozen checkpoint"),
            (2, "Calibration"),
            (2, "Counts"),
            (3, "Rates and confidence limits in percent"),
        ],
        [1820, 980, 1330, 1790, 870, 840, 3480, 3480, 1850],
        21,
        350,
        20,
        "fix",
    )
    z += desc(
        "The calibration images come from the non-CSV part of the validation pool. The calibration FP budgets are 0, 2 and 20. For each nominal target, the cutoff is the next highest negative score after the allowed exceedances. Equal scores are excluded. Calibration is empirical and gives no population-FPR guarantee."
    )
    z += desc(
        "The two-sided Clopper–Pearson intervals and one-sided FPR upper bounds condition on the chosen thresholds. With zero false positives in 10,000 tests, the one-sided 95% upper limit is 0.02995%."
    )
    z += desc(
        "A zero-FP test needs at least 29,956 independent negative images for a one-sided 95% upper bound no greater than 0.01%. The available CC3M validation pool is smaller. The actual operating FPR can exceed its target."
    )
    return z


def main():
    write("Tables_III_IV", [mainpage(t, M, i > 0) for i, t in enumerate(T)], 15100)
    write("Tables_III_IV_two_files", [mainpage(t, S, i > 0) for i, t in enumerate(T)], 15800)
    write("Calibration", [calibrated(t, i > 0) for i, t in enumerate(T)], 14200)
    write(
        "Supplement",
        [
            supplementary(t, mode, i > 0)
            for i, (mode, t) in enumerate((m, t) for m in [S, L, F] for t in T)
        ],
        14900,
    )


if __name__ == "__main__":
    main()
