"""An editable, single-page reviewer response."""

import os
from pathlib import Path
import paper_low as doc
from zipfile import ZipFile, ZIP_DEFLATED
import shutil
from layout_low import M, S, fetch, cal, old, hist, source_note

p = Path(__file__).resolve().parent
shutil.copyfile(p.parents[1] / "README.md", doc.P / "README.md")
two = fetch(S, "III", "ref", "CSA")
n_pos = int(two["N_member"])
n_neg = int(two["N_nonmember"])
teacher = fetch(M, "III", "ref", "CSA", "0.01")
student = fetch(M, "III", "eb", "CSA", "0.01")
n_exp = int(teacher["N_nonmember"])
fixed = [r for r in cal.values() if r["protocol"] == M and float(r["target"]) == 0.0001]
assert len(fixed) == 16 and 0 < n_neg < 10000
TEMPLATE_DIR = (
    Path(os.environ.get("MEMP_ASSETS_DIR", p.parents[1] / "local_inputs")).expanduser()
    / "rn101_low_fpr"
)

template = (TEMPLATE_DIR / "Reviewer_response_EN.md").read_text(encoding="utf-8")
text = template.format(
    n_pos=n_pos,
    n_neg=n_neg,
    cap0=n_neg // 10000,
    cap1=n_neg // 1000,
    cap2=n_neg // 100,
    resolution=100 / n_neg,
    n_exp=n_exp,
    extra=n_exp - n_neg,
    teacher_auc=float(teacher["AUC"]),
    student_auc=float(student["AUC"]),
    teacher_tp=teacher["TP"],
    teacher_fp=teacher["FP"],
    student_tp=student["TP"],
    student_fp=student["FP"],
    n_cal=int(fixed[0]["N_cal"]),
    pass_observed=sum(int(r["Test_meets_nominal"]) for r in fixed),
    pass_upper=sum(int(r["FPR_upper_meets_nominal"]) for r in fixed),
    source=source_note(),
    corrected=old["III", "mv", "CSA"]["AUC"],
    printed=hist["III", "mv", "CSA"]["AUC"],
)
(doc.P / "Reviewer_response_EN.md").write_text(text, encoding="utf-8")
text = text.strip().split("\n\n")
body = []
for fragment in text:
    if fragment.startswith("# "):
        body.append(doc.para(fragment[2:], 31, True, "left", a=95, line=415))
    elif fragment.startswith("## "):
        body.append(doc.para(fragment[3:], 24, True, "left", b=70, a=45, line=320, col=doc.TEAL))
    else:
        body.append(doc.para(fragment, 21, False, "both", a=75, line=255))
doc.W = 10010
doc.write("Reviewer_response_EN", body, 16838)
out = doc.P / "Reviewer_response_EN.docx"
with ZipFile(out) as z:
    parts = {n: z.read(n) for n in z.namelist()}
parts["word/document.xml"] = (
    parts["word/document.xml"]
    .replace(b'w:orient="landscape"', b'w:orient="portrait"')
    .replace(b'w:w="11210"', b'w:w="11906"')
    .replace(b'w:left="600" w:right="600"', b'w:left="948" w:right="948"')
    .replace(b'w:top="550"', b'w:top="880"')
)
with ZipFile(out, "w", ZIP_DEFLATED) as z:
    for n, b in parts.items():
        z.writestr(n, b)
