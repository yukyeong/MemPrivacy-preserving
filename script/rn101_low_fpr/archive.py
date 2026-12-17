"""Read Table III/IV on p.11 of the supplied PDF and audit the archived RN101 logs."""

from pathlib import Path
from fractions import Fraction
import argparse
import os
import csv
import hashlib
import json
import re
import subprocess
import xml.etree.ElementTree as ET

ROOT = (
    Path(os.environ.get("PROJECT_ROOT") or Path(__file__).resolve().parents[2])
    .expanduser()
    .resolve()
)


def input_path(name, default):
    value = Path(os.environ.get(name) or default).expanduser()
    return value if value.is_absolute() else ROOT / value


ASSETS = input_path("MEMP_ASSETS_DIR", ROOT / "local_inputs")
KIT = ASSETS / "CLIP_Low_FPR_Uncertainty_Kit.zip"
ATTACK_SOURCE = ROOT / "CLIP-MIA/train_attackmodel.py"
if not ATTACK_SOURCE.is_file():
    ATTACK_SOURCE = ROOT / "mia_attacks_tools/train_attackmodel.py"

LOG = ROOT / "results/mia_results"
OUT = ROOT / "experiments/rn101_low_fpr/archive"
PDF = input_path("PAPER_PDF", ASSETS / "12.13论文手稿.pdf")
MODELS = {
    "III": dict(
        eb="Efficientnet_b0_imagenet_rn101_kd",
        mv="Mobilenetv3_small_100_imagenet_rn101_kd",
        ms="Mobilevit_s_imagenet_rn101_kd",
        ref="RN101_cc3m_12m_imagenet_ep16",
    ),
    "IV": dict(
        eb="Efficientnet_b0_flickr30k_rn101_kd",
        mv="MobileNetV3_small_100_flickr30k_rn101_kd",
        ms="MobileViT_S_flickr30k_rn101_kd",
        ref="RN101_cc3m_12m_flickr30k_ep50",
    ),
}
LABELS = {
    "eb": "RN101 → Efficientnet b0",
    "mv": "RN101 → Mobilenetv3",
    "ms": "RN101 → MobileViT S",
    "ref": "RN101",
}
AT = ("CSA", "WSA")
FIELDS = ("MIAcc", "AUC", "TPR1", "TPR5", "TPR10")
PRINTED = ("MIAcc", "AUC", "TPR1", "TPR1_SD", "TPR5", "TPR5_SD", "TPR10", "TPR10_SD")
LEVELS = ("0.01", "0.1", "1", "5", "10")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(name, rows):
    with (OUT / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def table_cells(path):
    # pdftotext -layout interleaves two rows of Table IV with Fig. 5 on the left.
    page = ET.fromstring(
        subprocess.check_output(["pdftotext", "-bbox", "-f", "11", "-l", "11", str(path), "-"])
    )
    words = sorted(
        (float(w.get("xMin")), float(w.get("yMin")), w.text)
        for w in page.iter()
        if w.tag.endswith("word")
    )
    data = {}
    for table in MODELS:
        (top,) = [y for x, y, s in words if s == table and x > 440 and y < 190]
        anchors = sorted(
            y for x, y, s in words if 320 < x < 325 and s == "RN101" and top + 55 < y < top + 85
        )
        assert len(anchors) == 4, (table, anchors)
        for key, y in zip(LABELS, anchors):
            line = [(x, s) for x, b, s in words if x > 320 and abs(y - b) < 0.32]
            assert " ".join(s for x, s in line if x < 360) == LABELS[key]
            nums = [(x, s) for x, s in line if re.fullmatch(r"[01]\.[0-9]{4}", s)]
            assert len(nums) == 16 and sum(v == "±" for _, v in line) == 6
            for j, attack in enumerate(AT):
                data[table, key, attack] = (y, dict(zip(PRINTED, nums[j * 8 : j * 8 + 8])))
    return data


def filepath(table, stem):
    return LOG / ("mia_attack_" + ("ret_" if table == "IV" else "") + stem + "_metrics.txt")


def parse(path):
    raw = re.sub(r"\x1b\[[0-9;]*m", "", path.read_text())
    summary = {a: {} for a in AT}
    last = {a: {} for a in AT}
    matrices = {}
    for number, line in enumerate(raw.splitlines(), 1):
        c = re.fullmatch(
            r"\[(CSA|WSA)\]\s+Confusion Matrix: TP=(\d+), TN=(\d+), FP=(\d+), FN=(\d+)", line
        )
        if c:
            a, *v = c.groups()
            assert a not in matrices
            matrices[a] = (number, *map(int, v))
        m = re.fullmatch(
            r"\[(CSA|WSA)\]\s+(ACC|AUC|TPR@\d+%FPR)(?: \([^)]+\))?: ([0-9.]+)(?: ± ([0-9.]+))?",
            line,
        )
        if not m:
            continue
        a, k, v, sd = m.groups()
        k = k.replace("ACC", "MIAcc").replace("@", "").replace("%FPR", "")
        assert k in FIELDS
        section = summary[a] if sd else last[a]
        assert k not in section
        section[k] = (v, number)
        if sd:
            section[k + "_SD"] = (sd, number)
    for a in AT:
        assert len(summary[a]) == 10 and len(last[a]) == 5 and a in matrices
        for z in [summary[a], last[a]]:
            tpr = [float(z[f][0]) for f in FIELDS[2:]]
            assert tpr == sorted(tpr)
    return summary, last, matrices


def candidates(tpr, n):
    # Enumerate compatible integer counts at the precision in the log.
    return [i for i in range(n + 1) if format(i / n, ".4f") == tpr]


def counted_rows(key, last, mat, relpath):
    line, tp, tn, fp, fn = mat
    pos, neg = tp + fn, tn + fp
    assert f"{(tp + tn) / (pos + neg):.4f}" == last["MIAcc"][0]
    base = dict(**key, N_member_last=pos, N_nonmember_last=neg)
    row = dict(
        **base,
        **{k: v for k, (v, _) in last.items()},
        decision_TP=tp,
        decision_TN=tn,
        decision_FP=fp,
        decision_FN=fn,
        log=relpath,
        confusion_line=line,
    )
    # Per-level monotonicity and integer granularity, without score interpolation.
    known = {level: candidates(last["TPR" + level][0], pos) for level in LEVELS[2:]}
    assert all(known.values())
    bounds = []
    for level in LEVELS:
        q = Fraction(level) / 100
        cap = int(q * neg)
        allowed = known.get(level)
        if allowed:
            lo, hi = min(allowed), max(allowed)
            value, line_no = last["TPR" + level]
            status = (
                "unique TP from rounded last TPR" if lo == hi else "rounded TPR gives TP bounds"
            )
        else:
            lo, hi = 0, max(known["1"])
            value, line_no = "", ""
            status = "outer bounds only from monotonicity and FPR budget"
        bounds.append(
            dict(
                **base,
                FPR_target_percent=level,
                FP_cap=cap,
                FPR_cap_percent=100 * cap / neg,
                TP_min=lo,
                TP_max=hi,
                TPR_min=lo / pos,
                TPR_max=hi / pos,
                TP=lo if lo == hi else "",
                TPR_last_logged=value,
                FP=0 if cap == 0 else "",
                FP_source="forced by budget" if cap == 0 else "not logged",
                threshold="",
                status=status,
                log=relpath,
                metric_line=line_no,
            )
        )
    return row, bounds


def main(pdf):
    if not pdf.is_file():
        raise FileNotFoundError(
            f"Missing original 15-page manuscript {pdf}. Set PAPER_PDF or use --pdf."
        )
    OUT.mkdir(parents=True, exist_ok=True)
    data = table_cells(pdf)
    raw, summary, checks, lastrows, bounds, source = [], [], [], [], [], []
    wrong = filepath("IV", "MobileNetV3_small_100_flickr30k_kd")
    alternate = parse(wrong)[0]
    for t, models in MODELS.items():
        for model, stem in models.items():
            path = filepath(t, stem)
            av, last, mat = parse(path)
            rel = str(path.relative_to(ROOT))
            source.append(
                dict(
                    table=t,
                    model=model,
                    log=rel,
                    sha256=sha(path),
                    purpose="RN101 reference or student",
                )
            )
            for a in AT:
                head = dict(table=t, model=model, attack=a)
                y, line = data[t, model, a]
                row = {k: line[k][1] for k in PRINTED}
                raw.append(dict(**head, **row, pdf_p=11, pdf_y=y))
                lastrow, limits = counted_rows(head, last[a], mat[a], rel)
                lastrows.append(lastrow)
                bounds.extend(limits)
                vals = {k: av[a][k][0] for k in FIELDS + tuple(k + "_SD" for k in FIELDS)}
                mismatch = [k for k in PRINTED if row[k] != vals[k]]
                if mismatch:
                    if t == "IV" and model == "mv":
                        assert all(row[k] == alternate[a][k][0] for k in PRINTED)
                    elif t == "III" and model == "mv" and a == "CSA":
                        assert mismatch == ["AUC"] and row["AUC"] == vals["TPR5"]
                    else:
                        raise ValueError((t, model, a, mismatch))
                summary.append(
                    dict(
                        **head,
                        **vals,
                        N_member_last=lastrow["N_member_last"],
                        N_nonmember_last=lastrow["N_nonmember_last"],
                        log=rel,
                        source_first_line=av[a]["MIAcc"][1],
                        source_last_line=av[a]["TPR10"][1],
                        n_corrected_fields=len(mismatch),
                    )
                )
                for k in PRINTED:
                    issue = ""
                    if k in mismatch:
                        issue = (
                            "matches non-RN101 MobileNetV3 log in every displayed field"
                            if t == "IV"
                            else "manuscript AUC duplicates TPR at 5% FPR"
                        )
                    checks.append(
                        dict(
                            **head,
                            field=k,
                            manuscript=row[k],
                            correct_log=vals[k],
                            match=int(k not in mismatch),
                            page=11,
                            bbox_x=line[k][0],
                            bbox_y=y,
                            log=rel,
                            metric_line=av[a][k][1],
                            issue=issue,
                            alternative_log=str(wrong.relative_to(ROOT))
                            if issue and t == "IV"
                            else "",
                        )
                    )
    source.append(
        dict(
            table="IV",
            model="mv",
            log=str(wrong.relative_to(ROOT)),
            sha256=sha(wrong),
            purpose="only to identify the incorrect manuscript row",
        )
    )
    diffs = [z for z in checks if not z["match"]]
    assert len(checks) == 128 and len(diffs) == 17
    assert len(raw) == len(summary) == len(lastrows) == 16 and len(bounds) == 80
    save("summary", summary)
    save("manuscript", raw)
    save("field_check", checks)
    save("differences", diffs)
    save("last_evaluation", lastrows)
    save("last_counts", bounds)
    save("sources", source)
    info = dict(
        manuscript=pdf.name,
        sha256=sha(pdf),
        page=11,
        checked=len(checks),
        different=len(diffs),
        summary_rows=len(summary),
        last_evaluation_rows=len(lastrows),
        unique_last_TP_1_5_10=sum(r["TP"] != "" and r["TPR_last_logged"] != "" for r in bounds),
        N_member_last=sorted(set(r["N_member_last"] for r in lastrows)),
        N_nonmember_last=sorted(set(r["N_nonmember_last"] for r in lastrows)),
    )
    (OUT / "verification.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
    (OUT / "README.md").write_text(
        """# Tables III and IV · archived results

The supplied manuscript is read on page 11 using PDF text coordinates. All values are proportions except fields explicitly ending in percent. The identifiers eb, mv, ms and ref stand for EfficientNet-B0, MobileNetV3, MobileViT-S and the task-specific RN101 reference.

- manuscript.csv transcribes the original 16 attack rows, before correction.
- summary.csv uses the corresponding RN101 logs. Their ± values describe repeated sampling of an existing model. No additional training runs or confidence intervals are asserted. The group sizes labelled last are verified only for the last evaluation.
- field_check.csv compares each printed number with its intended log. differences.csv retains the 17 discrepancies. The Table III MobileNetV3 cosine AUC equals the adjacent 5% TPR in the manuscript. Both Table IV MobileNetV3 attack rows exactly match the other teacher group's log.
- last_evaluation.csv contains the separately logged final evaluation. The confusion counts in this file use the ordinary decision rule, not a low-FPR threshold.
- last_counts.csv enumerates TP compatible with the rounded final 1%, 5%, 10% TPR and the observed denominator. FP_cap is an upper bound, never an observed count. For the missing 0.01% and 0.1% levels, the table gives only outer bounds under the empirical ROC rule. An FP value of 0 at the first level is forced by the integer budget, not evidence of a particular measured threshold. Exact TP, achieved FP and score thresholds are left empty whenever unknown. Bounding rates are not confidence intervals.
- sources.csv identifies the input logs and their SHA-256 hashes. verification.json identifies the manuscript by its SHA-256 hash.

The paper labels the Table III WSA column ToP@1%FPR. Its source is TPR@1%FPR. The references are identified by the matching task-specific log names ep16 and ep50. This does not establish that the same checkpoint was used to train all students.
""",
        encoding="utf-8",
    )
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=PDF)
    main(parser.parse_args().pdf)
