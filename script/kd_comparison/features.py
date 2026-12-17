"""Strict-load original checkpoints; cache unit features, class prototypes and captions."""

import sys, pickle, time, gc
from functools import lru_cache
from pathlib import Path
import json
from config import FEATURES_DIR, FIG5_DIR, PROJECT_ROOT, TASKS, dump, ident, save, sha, spec

sys.path.insert(0, str(FIG5_DIR / "recheck"))
import evaluate as ev
import torch
import numpy as np
from types import SimpleNamespace
from evaluate import ImageFolder, DataLoader, build, open_clip, zs, normalize
from PIL import Image

ev.log = print


class Plain(pickle.Unpickler):
    def find_class(self, *args):
        raise ValueError(args)


class Flickr:
    def __init__(self, trans):
        self.trans = trans
        base = PROJECT_ROOT / "datasets/Flickr30k"
        with open(base / "dataset_k_split.pkl", "rb") as f:
            d = Plain(f).load()
        self.rows = []
        self.texts = []
        self.files = []
        for split in ("train", "val", "test"):
            group = {}
            for path, text in d[split]:
                group.setdefault(Path(path).name, []).append(text)
            assert all(len(v) == 5 for v in group.values())
            for name, text in group.items():
                self.files.append(base / "flickr30k-images" / name)
                n = 5 if split == "test" else 1
                self.rows.append(dict(file=name, split=split, first_text=len(self.texts), count=n))
                self.texts.extend(text[:n])
        assert len(self.files) == len(set(self.files)) == 31014

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with Image.open(self.files[i]) as img:
            return self.trans(img.convert("RGB")), i


@torch.inference_mode()
def run(task):
    t = time.time()

    @lru_cache(maxsize=1000)
    def tok(texts):
        return open_clip.get_tokenizer("ViT-B-16")(list(texts))

    zs.get_tokenizer = lambda name: lambda texts: tok(tuple(texts))
    zs.tqdm = lambda a, **kw: a
    out = FEATURES_DIR / task
    out.mkdir(exist_ok=True, parents=True)
    pre = None
    mm = {}
    meta = {}
    for g, k, arch, path in spec(task):
        key = ident(g, k)
        if (out / (key + ".json")).exists():
            assert json.loads((out / (key + ".json")).read_text())["sha"] == sha(
                PROJECT_ROOT / path
            )
            continue
        try:
            m, tr, name, ep = build(arch, path)
            if pre is None:
                pre = tr
            assert repr(tr) == repr(pre)
            assert open_clip.get_tokenizer(arch) is open_clip.get_tokenizer("ViT-B-16")
        except Exception as error:
            raise RuntimeError(f"Could not load {key} from {path}") from error
        mm[key] = m
        meta[key] = dict(
            task=task,
            ref=g,
            key=k,
            arch=arch,
            checkpoint=str(path),
            name=name,
            epoch=ep,
            sha=sha(PROJECT_ROOT / path),
            visual_params=sum(p.numel() for p in m.visual.parameters()),
            transform=repr(tr),
            torch=torch.__version__,
        )
        print(task, key, "ready", name)
    if not mm:
        return
    if task == "ImageNet":
        ds = ImageFolder(ev.DATA, transform=pre)
        rows = [dict(file=Path(path).name, split="val", label=y) for path, y in ds.samples]
        assert len(rows) == len(set(x["file"] for x in rows)) == 50000 and np.array_equal(
            ds.targets, np.arange(50000) // 50
        )
        assert (
            ev.sha("\n".join(f"{Path(f).name},{y}" for f, y in ds.samples).encode())
            == "b1db9f5b1678a3e4cbb1c919fb79ea5ce606f6f9d2350617fe099652b38fb76a"
        )
    else:
        ds = Flickr(pre)
        rows = ds.rows
        tokens = open_clip.get_tokenizer("ViT-B-16")(ds.texts)
    dump(out / "order.csv", rows)
    for key, m in mm.items():
        if task == "ImageNet":
            args = SimpleNamespace(
                model=meta[key]["arch"], device="cuda", distributed=False, horovod=False
            )
            text = zs.zero_shot_classifier(
                m, zs.imagenet_classnames, zs.openai_imagenet_template, args
            ).T
        else:
            text = torch.cat(
                [normalize(m.encode_text(z.cuda()), dim=-1).cpu() for z in tokens.split(256)]
            )
        assert torch.isfinite(text).all()
        np.save(out / (key + "_text.npy"), text.float().cpu().numpy())
        print(key, "text", text.shape, round(time.time() - t, 1))
    ims = {key: [] for key in mm}
    loader = DataLoader(
        ds, batch_size=32, shuffle=False, num_workers=6, pin_memory=True, drop_last=False
    )
    for i, (images, _) in enumerate(loader):
        images = images.cuda(non_blocking=True)
        for key, m in mm.items():
            with torch.autocast("cuda"):
                feat = normalize(m.encode_image(images), dim=-1)
            ims[key].append(feat)
        if i % 200 == 0:
            print(task, "image batch", i, len(loader), round(time.time() - t, 1))
    for key in mm:
        x = torch.cat(ims[key]).float().cpu().numpy()
        assert np.isfinite(x).all() and len(x) == len(rows)
        np.save(out / (key + "_image.npy"), x)
        meta[key].update(n=len(x), dimension=x.shape[-1], manifest=sha(out / "order.csv"), batch=32)
        save(out / (key + ".json"), meta[key])
    print(task, "saved", len(mm), round(time.time() - t, 1))


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(0)
    for task in sys.argv[1:] or TASKS:
        run(task)
        gc.collect()
        torch.cuda.empty_cache()
