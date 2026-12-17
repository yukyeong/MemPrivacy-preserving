"""Make a manuscript working copy with linked summary tables and detailed appendices."""

import pymupdf as fitz
from pathlib import Path
import json
from pool import P, digest
from layout_low import A, MODELS_LIST, S, T, TASK, metric, short, fetch, nlabel
from archive import PDF
import sys

src = Path(sys.argv[1]) if len(sys.argv) > 1 else PDF
assert digest(src) == json.loads((P / "archive/verification.json").read_text())["sha256"]
doc = fitz.open(src)
assert len(doc) == 15
toc = doc.get_toc()
for file, caption in [
    ("Tables_III_IV_two_files", "Tables III and IV with counts and uncertainty"),
    ("Tables_III_IV", "Expanded CC3M evaluation"),
    ("Calibration", "Held-out calibration"),
]:
    i = len(doc)
    with fitz.open(P / (file + ".pdf")) as extra:
        assert len(extra) == 2
        doc.insert_pdf(extra)
    toc.extend(
        [
            [1, caption, i + 1],
            [2, "Table III   /   ImageNet-1k checkpoints", i + 1],
            [2, "Table IV   /   Flickr30k checkpoints", i + 2],
        ]
    )
doc.set_toc(toc)
p = doc[10]
zones = [(309, 49, 573, 254), (309, 431.8, 573, 642)]
for r in zones:
    p.add_redact_annot(fitz.Rect(r), fill=(1, 1, 1), cross_out=False)
p.apply_redactions(images=0, graphics=1, text=0)
black = (0.04, 0.075, 0.12)
teal = (0.035, 0.295, 0.36)
pink = (1, 0.789, 0.789)
blue = (0.8, 0.811, 1)
l = 312.0
w = 251.0


def put(x, y, text, sz=6.5, f="tiro", col=black, wide=None):
    u = fitz.get_text_length(text, fontname=f, fontsize=sz)
    if wide:
        assert u <= wide + 0.05, (text, sz, u, wide)
        x += (wide - u) / 2
    assert x + u < 564, (text, u)
    p.insert_text((x, y), text, fontname=f, fontsize=sz, color=col)


def line(x, y, x1, y1, weight=0.35):
    p.draw_line((x, y), (x1, y1), color=black, width=weight)


def goto(r, n):
    p.insert_link(
        {"kind": fitz.LINK_GOTO, "from": fitz.Rect(*r), "page": n - 1, "to": fitz.Point(0, 0)}
    )


def table(t, y, n):
    put(l, y, "TABLE " + t + "     /     " + TASK[t].upper() + " CHECKPOINTS", 7.8, "tibo", wide=w)
    put(l, y + 8.5, "CC3M split proxies    /    " + nlabel(S), 6.65, "tiro", wide=w)
    widths = [46, 21, 22, 22, 28, 28, 28, 28, 28]
    assert sum(widths) == w
    heads = ["RN101 group", "Attack", "bAcc", "AUC", "0.01%", "0.1%", "1%", "5%", "10%"]
    y += 12
    for i, h in enumerate(heads):
        x = l + sum(widths[:i])
        if i >= 2:
            p.draw_rect(
                fitz.Rect(x, y, x + widths[i], y + 7),
                color=None,
                fill=blue if i in (3, 8) else pink,
            )
        put(x, y + 5.45, h, 6.1, "tibo", wide=widths[i])
    line(l, y, l + w, y, 0.58)
    line(l, y + 7, l + w, y + 7)
    y += 7
    for j, k in enumerate(MODELS_LIST):
        for i, a in enumerate(A):
            row = metric(t, S, k, a)
            data = [short(k) if k != "ref" else "RN101", a] + [v.split(" ± ")[0] for v in row]
            if j % 2 == 1:
                p.draw_rect(fitz.Rect(l, y, l + w, y + 6.68), color=None, fill=(0.95, 0.965, 0.975))
            for q, s in enumerate(data):
                put(
                    l + sum(widths[:q]),
                    y + 5.17,
                    s,
                    6.03 if q == 0 else 6.28,
                    "tibo" if q == 1 else "tiro",
                    wide=widths[q],
                )
            y += 6.68
        line(l, y, l + w, y, 0.5 if j == 3 else 0.18)
    for i in (1, 2, 4):
        line(l + sum(widths[:i]), y - 60.44, l + sum(widths[:i]), y, 0.26)
    put(
        l,
        y + 6.65,
        "The five rates are TPR at the indicated FPR ceilings. The first ceiling permits zero FP.",
        6.33,
    )
    put(
        l,
        y + 13.75,
        "See p. "
        + str(n)
        + " for the archived comparison, TP and FP counts, and 95% confidence intervals.",
        6.3,
        "tibo",
        teal,
    )
    goto((l, y + 7.3, l + w, y + 15), n)


table("III", 55.5, 16)
table("IV", 155.5, 17)
teacher = fetch(S, "III", "ref", "CSA", "0.01")
student = fetch(S, "III", "eb", "CSA", "0.01")
nneg = int(teacher["N_nonmember"])
paras = [
    "such attacks.",
    "Tables III and IV revisit the RN101 teacher and its three students using the cosine similarity attack (CSA) and the weakly supervised attack (WSA). We report balanced accuracy (bAcc), AUC and true positive rates (TPR) on CC3M. Training and validation splits provide proxies for membership. Original training IDs were unavailable.",
    f"For the ImageNet-1k checkpoints, CSA AUC was {float(teacher['AUC']):.4f} for RN101 and {float(student['AUC']):.4f} for EfficientNet-B0. At zero false positives, CSA identified {student['TP']} candidate members for this student and {teacher['TP']} for the teacher. With {nneg:,} negatives, one false positive gives an FPR of {100 / nneg:.4f}%. The 0.01% column therefore describes only the zero-FP point.",
    "The expanded comparison and independent calibration on pp. 18-21 show substantial uncertainty at this operating point. Image dimensions may differ across splits. These results cannot isolate membership leakage from source effects.",
]


def wrap(txt, size, initial):
    a = []
    s = ""
    x = initial
    for word in txt.split():
        if fitz.get_text_length((s + " " + word).strip(), fontname="tiro", fontsize=size) > w - x:
            a.append((s, x))
            s = word
            x = 0
        else:
            s = (s + " " + word).strip()
    return a + [(s, x)]


for size in [9.95, 9.8, 9.65, 9.5, 9.35, 9.2, 9.05, 8.9]:
    chunks = [wrap(txt, size, 9 if i else 0) for i, txt in enumerate(paras)]
    total = sum(map(len, chunks))
    if total <= 18:
        break
print("font", size, "lines", total)
assert total <= 18
dy = min(12.05, 193 / (total - 1))
y = 441.1
for lines in chunks:
    for idx, (s, x) in enumerate(lines):
        if idx == len(lines) - 1:
            put(l + x, y, s, size, "tiro", (0, 0, 0))
        else:
            words = s.split()
            lengths = [fitz.get_text_length(v, fontname="tiro", fontsize=size) for v in words]
            space = (w - x - sum(lengths)) / (len(words) - 1)
            for v, b in zip(words, lengths):
                put(l + x, y, v, size, "tiro", (0, 0, 0))
                x += space + b
        y += dy
name = P / "Manuscript_12.13_Tables_III_IV_draft.pdf"
doc.save(name, garbage=3, deflate=True)
doc.close()
with fitz.open(name) as rev, fitz.open(src) as old:
    assert len(rev) == 21
    for i in range(15):
        if i != 10:
            assert old[i].get_text() == rev[i].get_text()
    for r in [(0, 0, 306, 792), (309, 256, 600, 430), (309, 644, 600, 792)]:
        assert (
            old[10].get_pixmap(clip=fitz.Rect(*r)).samples
            == rev[10].get_pixmap(clip=fitz.Rect(*r)).samples
        )
    for i in [15, 16]:
        assert any(z.get("page") == i for z in rev[10].get_links())
    assert "0.0144 ± 0.0023" not in rev[10].get_text()
    from collections import Counter
    import re

    seen = Counter(re.findall(r"\d+\.\d{4,5}", rev[10].get_text(clip=fitz.Rect(*zones[0]))))
    want = Counter(
        v.split(" ± ")[0] for t in T for k in MODELS_LIST for a in A for v in metric(t, S, k, a)
    )
    assert seen == want, (seen - want, want - seen)
    rev[10].get_pixmap(matrix=fitz.Matrix(2.2, 2.2)).save(P / "Revised_p11.png")
print(name)
