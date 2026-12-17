"""Record the exact code used in the paired run before refitting the heads."""

from config import KD_OUTPUT_DIR, FIG5_DIR, PROJECT_ROOT, KD_SCRIPT_DIR, dump, sha


def record_sources(require_references=False):
    a = PROJECT_ROOT / "Additional-experiments"
    codes = [
        a / s
        for s in (
            "AAAI21-MIA-Defense/purchase/purchase_distillation.py",
            "AAAI21-MIA-Defense/purchase/DMP-blackbox-MIA.ipynb",
            "MIAdefenseSELENA/cifar100/SELENA/Distillation/train.py",
            "MIAdefenseSELENA/cifar100/SELENA/Split_AI/train.py",
            "PromptKD/trainers/promptkd.py",
            "PromptKD/train.py",
            "TinyCLIP/src/open_clip/clip_soft_loss.py",
            "TinyCLIP/src/open_clip/loss.py",
        )
    ]
    codes += [
        PROJECT_ROOT / s
        for s in (
            "CLIP-MIA/train_attackmodel.py",
            "CLIP-MIA/main.py",
            "script/eval/mia_eval.py",
            "src/open_clip/loss.py",
            "src/training/train.py",
            "src/training/zero_shot.py",
            "src/training/imagenet_zeroshot_data.py",
        )
    ]
    dep = [FIG5_DIR / f for f in ("recheck/evaluate.py", "extract.py", "inspect_weights.py")]
    files = [
        path
        for path in codes
        if require_references or path.exists() or "TinyCLIP" in path.parts or a not in path.parents
    ]
    files += dep + sorted(
        path for path in KD_SCRIPT_DIR.rglob("*") if path.suffix in {".py", ".md", ".sh"}
    )

    dump(
        KD_OUTPUT_DIR / "tables/source_sha256.csv",
        [dict(File=str(f.relative_to(PROJECT_ROOT)), SHA256=sha(f)) for f in files],
    )


if __name__ == "__main__":
    record_sources()
