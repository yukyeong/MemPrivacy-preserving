"""Published utilities only, keyed to the supplied PDF pages. Reported percentages."""

from config import KD_OUTPUT_DIR, dump

v = []


def add(key, page, data, arch, scores, note):
    for n, s in scores.items():
        v.append(
            dict(Paper=key, Source=page, Dataset=data, Model=arch, Metric=n, Percent=s, Notes=note)
        )


for d, a, y in [
    ("Purchase", "FC", 74.1),
    ("Texas", "FC", 48.6),
    ("CIFAR100", "AlexNet", 35.7),
    ("CIFAR100", "DenseNet-12", 63.1),
    ("CIFAR100", "DenseNet-19", 65.3),
    ("CIFAR10", "AlexNet", 65.0),
]:
    add("DMP", "p. 7, Table 3", d, a, {"Test accuracy": y}, "Original classification protocol")
for d, x, y in [("Purchase100", 82.7, 79.3), ("Texas100", 58.8, 52.6), ("CIFAR100", 78.1, 74.6)]:
    add(
        "SELENA",
        "p. 10, Table 2",
        d,
        "SELENA",
        {"Train accuracy": x, "Test accuracy": y},
        "Original classification protocol",
    )
for arch, z, i, t, src in [
    ("ViT-8M/16", 41.1, 62.3, 42.3, "YFCC-15M"),
    ("ViT-39M/16", 63.5, 84.4, 66.7, "YFCC-15M"),
    ("ViT-22M/32", 53.7, 71.3, 52.0, "LAION-400M, auto"),
]:
    add("TinyCLIP", "p. 6, Table 1", "ImageNet-1K", arch, {"Zero-shot Top-1": z}, src)
    add("TinyCLIP", "p. 6, Table 1", "Flickr30k", arch, {"I2T-R@1": i, "T2I-R@1": t}, src)
for loc, d, a, b, h in [
    ("a", "Mean of 11 datasets", 86.96, 80.73, 83.73),
    ("b", "ImageNet", 80.83, 74.66, 77.62),
]:
    add(
        "PromptKD",
        "p. 6, Table 1(" + loc + ")",
        d,
        "ViT-B/16",
        {"Base": a, "Novel": b, "Harmonic mean": h},
        "Base-to-novel evaluation",
    )
dump(KD_OUTPUT_DIR / "tables/literature.csv", v)
