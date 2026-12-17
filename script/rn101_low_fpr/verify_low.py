"""Verify paper values, counts and score identities. Build reproducibility bundles."""

from pathlib import Path
import json
import numpy as np
from pool import P, Q, R, TAGS, digest, dump, load, save
from layout_low import A, L, M, S, block, cal, emp, fetch, names
from openpyxl import load_workbook
from zipfile import ZipFile, ZIP_DEFLATED
import subprocess, re, shutil
from collections import Counter
from xml.etree import ElementTree as ET

D = Path(__file__).resolve().parent


def pdftext(name):
    return subprocess.check_output(["pdftotext", "-raw", str(P / (name + ".pdf")), "-"]).decode()


def verify():
    report = {}
    for name, n in [
        ("Tables_III_IV_two_files", 2),
        ("Tables_III_IV", 2),
        ("Supplement", 6),
        ("Calibration", 2),
        ("Reviewer_response_EN", 1),
    ]:
        txt = pdftext(name)
        assert txt.count("\f") == n, (name, txt.count("\f"))
        with ZipFile(P / (name + ".docx")) as z:
            root = ET.fromstring(z.read("word/document.xml"))
            raw = " ".join(
                a.text or ""
                for a in root.iter(
                    "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"
                )
            )

        def nums(x):
            return Counter(re.findall(r"\d+\.\d{4,8}", x))

        assert nums(raw) == nums(txt), (name, nums(raw) - nums(txt), nums(txt) - nums(raw))
        if name.startswith("Tables") or name == "Supplement":

            def counts_in(x):
                return Counter(re.findall(r"\b(\d+) / (\d+)\b", x))

            assert counts_in(txt) == counts_in(raw) and sum(counts_in(txt).values()) == 24 * n
        report[name] = dict(pages=n, checked_decimals=sum(nums(raw).values()))
    full = pdftext("Manuscript_12.13_Tables_III_IV_draft").split("\f")
    assert len(full) == 22
    for i, n in enumerate(["Tables_III_IV_two_files", "Tables_III_IV", "Calibration"]):
        pages = pdftext(n).split("\f")[:2]
        for j, pg in enumerate(pages):
            assert nums(pg) == nums(full[15 + i * 2 + j])
    report["manuscript"] = dict(pages=21, updated_page=11, appended=[16, 17, 18, 19, 20, 21])
    z = load_workbook(P / "Tables_III_IV.xlsx", read_only=True)
    expected = 17 + sum((Q / name).is_file() for name in ["new_wsa.csv", "encoding_check.csv"])
    assert len(z.sheetnames) == expected and z.sheetnames[0] == "仅两份指定清单"
    for sheet, src in [("经验ROC", "empirical"), ("独立校准", "calibrated")]:
        w = z[sheet]
        assert w.max_row == 282
        x = list(w.values)
        headers = [str(c) for c in x[1]]
        for row, a in zip(load(Q / (src + ".csv")), x[2:], strict=True):
            for k in [
                "TP",
                "FP",
                "FN",
                "TN",
                "N_member",
                "N_nonmember",
                "TPR",
                "FPR",
                "AUC",
                "target",
                "TPRlo",
                "TPRhi",
            ]:
                assert abs(float(row[k]) - float(a[headers.index(k)])) < 1e-11
            assert int(row["TP"]) + int(row["FN"]) == int(row["N_member"])
            assert int(row["FP"]) + int(row["TN"]) == int(row["N_nonmember"])
    for t, offset in [("III", 7), ("IV", 16)]:
        for j, rr in enumerate(block(t, S)[1]):
            for col, v in enumerate(rr, 1):
                val = z.worksheets[0].cell(offset + j, col).value
                if isinstance(val, (float, int)):
                    assert abs(val - float(v)) < 1e-9
                else:
                    assert val == v, (val, v)
    report["xlsx"] = dict(sheets=len(z.sheetnames), checked_empirical=280, checked_fixed=280)
    z.close()
    for mode in [S, M, L]:
        rows = [x for x in cal.values() if x["protocol"] == mode and float(x["target"]) == 0.0001]
        assert len(rows) == 16
        fp = [int(x["FP"]) for x in rows]
        report[mode] = dict(
            empirical_FPs_at_3_limits=[
                sorted(
                    {
                        int(v["FP"])
                        for v in emp.values()
                        if v["protocol"] == mode and float(v["target"]) == level
                    }
                )
                for level in [0.0001, 0.001, 0.01]
            ],
            fixed_001_FP_range=[min(fp), max(fp)],
            fixed_001_observed_pass=sum(int(x["Test_meets_nominal"]) for x in rows),
            fixed_001_upper_pass=sum(int(x["FPR_upper_meets_nominal"]) for x in rows),
        )
    # Recovered images may change. Validate the counts against the held-out decisions.
    for mode in (S, M):
        observed = [
            r for r in cal.values() if r["protocol"] == mode and float(r["target"]) == 0.0001
        ]
        assert report[mode]["fixed_001_observed_pass"] == sum(
            int(r["FP"]) * 10000 <= int(r["N_nonmember"]) for r in observed
        )
    report["kit"] = json.loads((P / "verification.json").read_text())
    report["archive"] = json.loads((P / "archive/verification.json").read_text())
    assert report["kit"]["all_matched"]
    report["csv_sha256"] = "bee12c3ca85900d650ef22272101aede91a45ff99a13862e6862d7a421f65e26"
    if (R / "datasets/cc3m_train.csv").exists():
        assert digest(R / "datasets/cc3m_train.csv") == report["csv_sha256"]
    for log in load(P / "archive/sources.csv"):
        if (R / log["log"]).is_file():
            assert digest(R / log["log"]) == log["sha256"]
    return report


def scores():
    idx = json.loads((Q / "index_Two_files.json").read_text())
    ids = load(Q / "image_index.csv")
    pos = idx["positive"]
    neg = idx["negative"]
    assert len(pos) == 50000 and len(neg) == int(fetch(S, "III", "ref", "CSA")["N_nonmember"])
    assert all(ids[i]["role"] == "train_test" for i in pos) and all(
        ids[i]["role"] == "csv_test" for i in neg
    )
    v = {}
    for tag in TAGS:
        a = np.load(Q / (tag + ".npy"))
        assert a.shape == (len(ids), 2)
        for j, att in enumerate(A):
            s = v[tag + "_" + att] = a[:, j]
            for l in names:
                r = fetch(S, *tag.split("_"), att, l)
                assert (s[pos] >= float(r["cut"])).sum() == int(r["TP"]) and (
                    s[neg] >= float(r["cut"])
                ).sum() == int(r["FP"])
    dump(
        Q / "Two_files_scores.csv",
        (
            dict(
                sample_id=ids[i]["uid"],
                candidate_member=int(ids[i]["role"] == "train_test"),
                local_tsv_row0=ids[i]["local_tsv_row0"],
                local_csv_row0=ids[i]["local_csv_row0"],
                image_sha256=ids[i]["sha"],
                **{k: float(s[i]) for k, s in v.items()},
            )
            for i in pos + neg
        ),
    )


def pack(name, files):
    dest = P / name
    with ZipFile(dest, "w", ZIP_DEFLATED, compresslevel=4) as z:
        for src in sorted(files):
            assert src.exists() and src.is_file()
            if src.is_symlink():
                raise ValueError(f"Cannot bundle symlink {src}")
            z.write(src, src.relative_to(R))
        z.writestr(
            "SHA256SUMS.txt",
            "".join(digest(f) + "  " + str(f.relative_to(R)) + "\n" for f in sorted(files)),
        )
    with ZipFile(dest) as z:
        assert z.testzip() is None
    print(name, len(files), dest.stat().st_size, flush=True)


if __name__ == "__main__":
    info = verify()
    print(info, flush=True)
    scores()
    save(P / "release.json", info)
    docs = [
        "Tables_III_IV_two_files",
        "Tables_III_IV",
        "Supplement",
        "Calibration",
        "Reviewer_response_EN",
    ]
    a = {P / (name + ext) for name in docs for ext in (".docx", ".pdf")}
    a.update(
        P / name
        for name in (
            "README.md",
            "Reviewer_response_EN.md",
            "release.json",
            "Tables_III_IV.xlsx",
            "Manuscript_12.13_Tables_III_IV_draft.pdf",
        )
    )
    a.update(
        f for f in P.glob("*.png") if f.stem in docs + ["Revised_p11", "Table_IV", "Two_files_IV"]
    )
    a.update(f for f in (P / "archive").iterdir() if f.is_file())
    a.update(
        f for f in D.iterdir() if f.suffix in {".py", ".md", ".sh"} and f.name != "hash_index.py"
    )
    dep = R / "experiments/reviewer_revision/tableII_fig5/recheck/evaluate.py"
    for module in (dep, dep.parent.parent / "paths.py"):
        if module.is_file():
            a.add(module)
    b = {
        P / n
        for n in [
            "README.md",
            "models.json",
            "pool.json",
            "verification.json",
            "release.json",
            "official_audit.json",
        ]
    }
    for f in Q.iterdir():
        if f.suffix in [".json", ".npy"] or f.name in [
            "image_index.csv",
            "Official_scores.csv",
            "Two_files_scores.csv",
            "duplicate_exclusions.csv",
            "csv_coverage.csv",
        ]:
            b.add(f)
        elif f.suffix == ".csv":
            a.add(f)
    b.update(f for f in (P / "sensitivity/data").glob("*") if f.suffix in {".npy", ".csv"})
    pack("RN101_Tables_III_IV.zip", a)
    pack("RN101_scores.zip", b)
