"""Verify the complete reporting set and package published comparisons, excluding caches."""

from config import GROUPS, KD_OUTPUT_DIR, FIG5_DIR, PROJECT_ROOT, KD_SCRIPT_DIR, read, sha
import shutil, zipfile, subprocess, sys
from PIL import Image
from openpyxl import load_workbook

O = KD_OUTPUT_DIR / "Origin"


def tree(p):
    return [f for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts]


def zip_checked(name, pairs):
    dest = KD_OUTPUT_DIR / name
    tmp = dest.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path, s in sorted(pairs):
            z.write(path, s)
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(set(z.namelist())) == len(pairs)
    tmp.replace(dest)
    print(dest.name, len(pairs), round(dest.stat().st_size / 1048576, 2), "MiB")


def count(p):
    t = subprocess.check_output(["pdfinfo", str(p)], text=True)
    return int(next(z.split()[-1] for z in t.splitlines() if z.startswith("Pages:")))


def main():
    shutil.copyfile(PROJECT_ROOT / "README.md", O / "README.md")
    shutil.copyfile(KD_SCRIPT_DIR / "Build_Origin.py", O / "Build_Origin.py")
    shutil.copyfile(PROJECT_ROOT / "README.md", KD_OUTPUT_DIR / "README.md")
    subprocess.run([sys.executable, str(O / "Build_Origin.py"), "--verify"], check=True)
    assert count(KD_OUTPUT_DIR / "KD_report.pdf") == 5
    assert len(load_workbook(KD_OUTPUT_DIR / "KD_comparison.xlsx", read_only=True).sheetnames) == 11
    assert len(read(KD_OUTPUT_DIR / "original/logged_attacks.csv")) == 200
    assert len(read(KD_OUTPUT_DIR / "tables/attack_runs.csv")) == 7840
    assert len(read(KD_OUTPUT_DIR / "tables/replay_audit.csv")) == 560
    for g in GROUPS:
        assert count(KD_OUTPUT_DIR / "figures" / (g + "_Summary.pdf")) == 27
        assert count(KD_OUTPUT_DIR / "figures" / (g + "_ByStudent.pdf")) == len(GROUPS[g]) * 10
        assert count(KD_OUTPUT_DIR / "figures" / (g + "_Archive.pdf")) == 5
        v = read(O / (g + "_SafetyScore_18.csv"))
        assert len(v) == (len(GROUPS[g]) + 1) * 57 * 49
        for r in v:
            a, b, l, u = (float(r[n]) for n in ("Mean", "HalfWidth_3SD", "Lower", "Upper"))
            assert a + b == u and a - b == l and b >= 0
    for f in (KD_OUTPUT_DIR / "figures").rglob("*.png"):
        with Image.open(f) as im:
            im.verify()
    for r in read(KD_OUTPUT_DIR / "original/checkpoints.csv"):
        assert sha(PROJECT_ROOT / r["Checkpoint"]) == r["SHA"]
    for p, h in set(
        (v["Log"], v["sha256"]) for v in read(KD_OUTPUT_DIR / "original/logged_attacks.csv")
    ):
        assert sha(PROJECT_ROOT / p) == h
    from provenance import record_sources

    record_sources(require_references=True)
    dep = [FIG5_DIR / f for f in ("recheck/evaluate.py", "extract.py", "inspect_weights.py")]
    orig = tree(O)
    zip_checked("SafetyScore_18_Origin.zip", [(p, p.relative_to(KD_OUTPUT_DIR)) for p in orig])
    docs = (
        orig
        + tree(KD_OUTPUT_DIR / "figures")
        + tree(KD_OUTPUT_DIR / "original")
        + tree(KD_OUTPUT_DIR / "tables")
        + tree(KD_OUTPUT_DIR / "manifests")
    )
    docs += (
        list((KD_OUTPUT_DIR / "paired").rglob("*.json"))
        + tree(KD_OUTPUT_DIR / "paired/splits")
        + list((KD_OUTPUT_DIR / "features").glob("*/*.json"))
    )
    docs += [
        p
        for p in KD_OUTPUT_DIR.iterdir()
        if p.is_file() and p.suffix in (".pdf", ".md", ".docx", ".xlsx", ".log")
    ]
    files = docs + tree(KD_SCRIPT_DIR) + dep
    assert not any(p.name.endswith("_scores.npz") or "controlled" in p.parts for p in files)
    manifest = KD_OUTPUT_DIR / "SHA256SUMS.txt"
    manifest.write_text(
        "".join(sha(f) + "  " + str(f.relative_to(PROJECT_ROOT)) + "\n" for f in sorted(files))
    )
    zip_checked(
        "KD_comparison_release.zip", [(f, f.relative_to(PROJECT_ROOT)) for f in files + [manifest]]
    )
    print(
        "OK",
        len(docs),
        "report files",
        len(list((KD_OUTPUT_DIR / "figures").rglob("*.png"))),
        "PNG files",
    )


if __name__ == "__main__":
    main()
