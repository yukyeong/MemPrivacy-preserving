"""Bind the manuscript supplement, validate numeric content, and verify an isolated CPU replay."""

from pathlib import Path
import hashlib
import json
from settings import (
    SCORES_DIR,
    CLIP,
    OPEN,
    OUTPUT_DIR,
    TABLES_DIR,
    PROJECT_ROOT,
    SCRIPT_DIR,
    save,
    sha,
)
from zipfile import ZipFile, ZIP_DEFLATED
from xml.etree import ElementTree as ET
from collections import Counter
import os, re, subprocess, tempfile, shutil
from openpyxl import load_workbook
import pymupdf as pdf


def table_check():
    counts = {}
    for name, npages in [
        ("Inverted_MIA_Tables", 10),
        ("Response_EN", 1),
        ("Manuscript_changes_EN", 2),
    ]:
        with ZipFile(OUTPUT_DIR / (name + ".docx")) as f:
            w = ET.fromstring(f.read("word/document.xml"))
            raw = " ".join(
                x.text or ""
                for x in w.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t")
            )
        text = subprocess.check_output(
            ["pdftotext", "-raw", OUTPUT_DIR / (name + ".pdf"), "-"]
        ).decode()

        def num(txt):
            return Counter(re.findall(r"\d+\.\d{2,6}", txt))

        assert text.count("\f") == npages, (name, text.count("\f"))
        assert num(raw) == num(text), (name, num(raw) - num(text), num(text) - num(raw))
        counts[name] = dict(pages=npages, numbers=sum(num(text).values()))
    wb = load_workbook(OUTPUT_DIR / "Inverted_MIA.xlsx", read_only=True)
    counts["Excel sheets"] = len(wb.sheetnames)
    assert len(wb.sheetnames) == 29
    wb.close()
    a = json.loads((OUTPUT_DIR / "independent_verification.json").read_text())
    assert a["status"] == "PASS" and a["vectors"] == 402 and a["rows"] == 1206
    g = json.loads((OUTPUT_DIR / "figures/audit.json").read_text())
    for n, r in g.items():
        assert r["book_sha256"] == sha(OUTPUT_DIR / "figures" / (n + ".pdf")) and r[
            "source_sha256"
        ] == sha(TABLES_DIR / r["source"])
    return counts


def combine():
    doc = pdf.open()
    for n in ["Inverted_MIA_Tables.pdf", "figures/History.pdf"]:
        with pdf.open(OUTPUT_DIR / n) as piece:
            doc.insert_pdf(piece)
    titles = [
        "Summary",
        "Inversion and calibration",
        "ImageNet historical results",
        "Flickr30k historical results",
        "Impact on Table II",
        "ImageNet checkpoint scores",
        "Flickr30k checkpoint scores",
        "ImageNet projection membership",
        "Flickr30k projection membership",
        "Paired effects and C2ST",
        "MIAcc with resampling bands",
        "AUC with resampling bands",
    ]
    assert len(doc) == len(titles)
    doc.set_toc([[1, t, i + 1] for i, t in enumerate(titles)])
    doc.set_metadata(
        dict(title="Inverted membership inference for distilled vision-language models")
    )
    doc.save(OUTPUT_DIR / "Inverted_MIA_Study.pdf", garbage=3, deflate=True)
    doc.close()
    with pdf.open(OUTPUT_DIR / "Inverted_MIA_Study.pdf") as d:
        assert len(d) == 12 and len(d.get_toc()) == 12


def writezip(n, paths):
    path = OUTPUT_DIR / (n + ".zip")
    unique = sorted(set(paths))
    with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=5) as z:
        for f in unique:
            z.write(f, f.relative_to(PROJECT_ROOT))
        z.writestr(
            n + "_SHA256SUMS.txt",
            "".join(sha(f) + "  " + str(f.relative_to(PROJECT_ROOT)) + "\n" for f in unique),
        )
    with ZipFile(path) as z:
        assert z.testzip() is None
        for f in unique:
            with z.open(str(f.relative_to(PROJECT_ROOT))) as h:
                assert hashlib.file_digest(h, "sha256").hexdigest() == sha(f)
    print(n, len(unique), path.stat().st_size, flush=True)
    return path


def replay(zipfile):
    with tempfile.TemporaryDirectory(prefix="inverted_cpu_") as t:
        d = Path(t)
        with ZipFile(zipfile) as f:
            assert all(
                not Path(n).is_absolute() and ".." not in Path(n).parts for n in f.namelist()
            )
            f.extractall(d)
        subprocess.run(
            ["bash", "script/inverted_mia_audit/run.sh", "scores"],
            cwd=d,
            check=True,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
        )
        files = list((d / TABLES_DIR.relative_to(PROJECT_ROOT)).glob("*.csv"))
        assert len(files) == 10
        for f in files:
            assert sha(f) == sha(TABLES_DIR / f.name), f
        return sorted(f.name for f in files)


if __name__ == "__main__":
    shutil.copyfile(PROJECT_ROOT / "README.md", OUTPUT_DIR / "README.md")
    info = table_check()
    combine()
    items = [
        f for f in SCRIPT_DIR.iterdir() if f.is_file() and f.suffix in [".md", ".tex", ".py", ".sh"]
    ]
    items.extend(
        f
        for f in OUTPUT_DIR.iterdir()
        if f.is_file()
        and f.suffix in [".md", ".pdf", ".xlsx", ".docx", ".tex", ".json"]
        and f.name != "release_check.json"
    )
    for folder in [TABLES_DIR, OUTPUT_DIR / "history", OUTPUT_DIR / "figures"]:
        items.extend(f for f in folder.rglob("*") if f.is_file())
    items.append(SCRIPT_DIR.parent / "rn101_low_fpr/archive.py")
    items.extend([SCRIPT_DIR.parent / "kd_comparison/config.py"])
    detail = [f for f in SCORES_DIR.iterdir() if f.is_file()]
    detail.extend(f for f in (OUTPUT_DIR / "c2st").rglob("*.npz"))
    detail.extend(
        [
            CLIP,
            OPEN,
            CLIP.parent / "LICENSE",
            OPEN.parent / "LICENSE",
            OUTPUT_DIR / "sources.json",
            OUTPUT_DIR / "README.md",
            SCRIPT_DIR / "settings.py",
            SCRIPT_DIR / "run.sh",
            SCRIPT_DIR / "audit.py",
        ]
    )
    docs = writezip("Inverted_MIA_release", items)
    samples = writezip("Inverted_MIA_scores", detail)
    info.update(identical_tables=replay(samples), sha256={n.name: sha(n) for n in (docs, samples)})
    save(OUTPUT_DIR / "release_check.json", info)
    print(info)
