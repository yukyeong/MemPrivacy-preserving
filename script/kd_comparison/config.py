"""Canonical model IDs, paired split, provenance and output layout."""

import csv, hashlib, json
from pathlib import Path

KD_SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = KD_SCRIPT_DIR.parents[1]
FIG5_DIR = PROJECT_ROOT / "experiments/reviewer_revision/tableII_fig5"
KD_OUTPUT_DIR = PROJECT_ROOT / "experiments/kd_comparison"
FEATURES_DIR = KD_OUTPUT_DIR / "features"
V, R = "ViT-B-16", "RN101"
STUDENTS = {
    "eb": "EfficientNet-B0",
    "mv": "MobileNetV3",
    "vt": "ViT-T-16",
    "ms": "MobileViT-S",
    "rn": "ResNet18",
}
GROUPS = {V: ["eb", "mv", "vt", "ms", "rn"], R: ["eb", "mv", "ms"]}
TASKS = ["ImageNet", "Flickr30k"]
ARCH = {
    "eb": "timm-efficientnet-b0",
    "mv": "timm_mobilenetv3_small_100",
    "ms": "timm-mobilevit_s",
    "vt": "ViT-T-16",
    "rn": "timm_resnet18",
    V: V,
    R: R,
}


def short(g):
    return "vit" if g == V else "rn101"


def ident(g, k):
    return short(g) + "_" + k


def spec(task):
    p = Path("pretrained_models")
    base = Path("results/defense_results/unimodal_student_models")
    kd = Path("results/defense_results/privacy-protected_student_models")
    fl = task == "Flickr30k"
    for g, students in GROUPS.items():
        tg = "ViT_B_16" if g == V else "RN101"
        path = (
            base / (tg + "_cc3m_12m_flickr30k_ep50.pt")
            if fl
            else (
                base / "ViT_B_16_cc3m_12m_imagenet_ep35.pt"
                if g == V
                else p / "RN101_cc3m_12m_ep32.pt"
            )
        )
        yield g, "ref", ARCH[g], path
        for k in students:
            name = {
                "eb": "Efficientnet_b0",
                "mv": "MobileNetV3_small_100"
                if fl
                else ("Mobilenetv3" if g == V else "Mobilenetv3_small_100"),
                "ms": "Mobilevit_s" if not fl and g == R else "MobileViT_S",
                "vt": "ViT_T_16",
                "rn": "RN18",
            }[k]
            yield (
                g,
                k,
                ARCH[k],
                kd / (name + "_" + task.lower() + ("_rn101" if g == R else "") + "_kd.pt"),
            )


def read(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def dump(p, rows):
    rows = iter(rows)
    first = next(rows)
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".partial")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(first))
        w.writeheader()
        w.writerow(first)
        w.writerows(rows)
    tmp.replace(p)


def save(p, data):
    p = Path(p)
    tmp = p.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(p)


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
