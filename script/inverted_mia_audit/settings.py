"""Shared paths and reading conventions. All scores use member=1."""

from pathlib import Path
import os, csv, hashlib, json

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
OUTPUT_DIR = PROJECT_ROOT / "experiments/inverted_mia_audit"
TABLES_DIR = OUTPUT_DIR / "tables"
SCORES_DIR = OUTPUT_DIR / "scores"
for f in (OUTPUT_DIR, TABLES_DIR, SCORES_DIR):
    f.mkdir(exist_ok=True, parents=True)
BASE = PROJECT_ROOT / "experiments/adaptive_mia_audit"
KD = PROJECT_ROOT / "experiments/kd_comparison"
LOW = PROJECT_ROOT / "experiments/rn101_low_fpr"
ASSETS_DIR = Path(os.getenv("MEMP_ASSETS_DIR", PROJECT_ROOT / "local_inputs")).expanduser()
KIT = Path(
    os.getenv("INVERTED_MIA_KIT", ASSETS_DIR / "Inverted_MIA_Reproduction_Kit.zip")
).expanduser()
CLIP = PROJECT_ROOT / "Additional-experiments/CLIP-MIA/main.py"
OPEN = PROJECT_ROOT / "Additional-experiments/openlvlm-mia/main.py"
TASKS = ["ImageNet", "Flickr30k"]
G = ["ViT-B-16", "RN101"]
keys = ["eb", "mv", "vt", "ms", "rn"]
names = ["EfficientNet-B0", "MobileNetV3", "ViT-T-16", "MobileViT-S", "ResNet18"]
ARCH = dict(zip(keys, names))
SEEDS = [17, 29, 43, 71, 101]
MODES = ["Original", "Inverted", "Calibrated"]
ATT = ["CSA", "WSA"]
FPRS = {"0.01": 1, "0.1": 10, "1": 100, "5": 500, "10": 1000}
METRICS = ["MIAcc", "AUC"] + ["TPR" + k for k in FPRS] + ["FixedTPR", "FixedFPR", "BA", "Advantage"]


def sha(f):
    with Path(f).open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def read(f):
    with Path(f).open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


def dump(f, rows):
    a = list(rows)
    assert a, f
    with Path(f).open("w", encoding="utf-8-sig", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(dict.fromkeys(n for r in a for n in r)))
        w.writeheader()
        w.writerows(a)


def save(f, data):
    f.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def tag(g):
    return "vit" if g == G[0] else "rn101"


def models(g):
    return ["ref"] + (keys if g == G[0] else ["eb", "mv", "ms"])


def model(g, k):
    return g if k == "ref" else ARCH[k]
