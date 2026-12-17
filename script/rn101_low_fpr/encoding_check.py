"""Paired compression sensitivity check on the same 10,000+10,000 and identical refit split."""

import infer as ix
import refit
from pathlib import Path
import collections
import numpy as np
from pool import P, Q, TAGS, dump, load
from PIL import Image
import io, tarfile, torch, sys
from sklearn.metrics import roc_auc_score
from torchvision.transforms import Compose

D = P / "sensitivity"
D.mkdir(exist_ok=True)
U = D / "data"
U.mkdir(exist_ok=True)
base = ix.Dataset


class Uniform(base):
    def __getitem__(self, i):
        raw, cap, meta = self.rows[i]
        with Image.open(io.BytesIO(raw)) as im:
            im = im.convert("RGB")
            im.thumbnail((512, 512), Image.Resampling.BICUBIC)
            im = Compose(self.pre.transforms[:2])(im)
            assert im.size == (224, 224)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=75, subsampling=2)
        with Image.open(io.BytesIO(buf.getvalue())) as im:
            imgs = Compose(self.pre.transforms[2:])(im.convert("RGB"))
        return imgs, cap, i, meta["thumb"]


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    allrows = load(Q / "image_index.csv")
    sel = []
    a = 0
    for i, v in enumerate(allrows):
        if v["role"] == "file_cal":
            continue
        if v["role"] == "train_test":
            a += 1
            if a > 10000:
                continue
        sel.append(i)
    rows = [dict(allrows[j]) for j in sel]
    assert len(rows) == 28000
    lookup = collections.defaultdict(dict)
    for i, r in enumerate(rows):
        lookup[r["source"]][r["key"]] = i
    ix.out = D / "parts"
    ix.Dataset = Uniform
    mm, tr = ix.models()
    for fn, where in lookup.items():
        dest = ix.out / Path(fn).stem
        if not (dest / "done.json").exists():
            records = []
            pieces = collections.defaultdict(dict)
            with tarfile.open(ix.C / fn) as tf:
                for m in tf:
                    if not m.isfile() or m.size > 20_000_000:
                        continue
                    k, e = Path(m.name).name.rsplit(".", 1)
                    if k not in where or e not in ("jpg", "txt"):
                        continue
                    pieces[k][e] = tf.extractfile(m).read()
            for k, i in where.items():
                r = rows[i]
                raw = pieces[k]["jpg"]
                cap = pieces[k]["txt"].decode()
                assert ix.h(raw) == r["sha"]
                with Image.open(io.BytesIO(raw)) as im:
                    r["long_edge"] = max(im.size)
                    r["quant0"] = getattr(im, "quantization", {}).get(0, [-1])[0]
                records.append((raw, cap, r))
            ix.run(records, tr, mm, ix.C / fn, collections.Counter())
        files = load(dest / "images.csv")
        assert len(files) == len(where)
        for j, f in enumerate(files):
            r = rows[where[f["key"]]]
            r.update(long_edge=int(f["long_edge"]), quant0=int(f["quant0"]), within_file=j)
        print(fn, len(where), flush=True)
    dump(U / "image_index.csv", rows)
    tags = np.array([r["role"] for r in rows])
    mask = np.isin(tags, ["train_test", "csv_test", "extra_test"])
    y = (tags[mask] == "train_test").astype(int)
    assert y.sum() == 10000 and len(y) == 20000
    tests = []

    def record(name, z, source):
        tests.append(
            dict(
                indicator=name,
                stage=source,
                AUC=roc_auc_score(y, z),
                TP=int(z[y == 1].sum()) if z.dtype == bool else "",
                FP=int(z[y == 0].sum()) if z.dtype == bool else "",
            )
        )

    record(
        "long_edge != 512",
        np.array([r["long_edge"] for r in rows])[mask] != 512,
        "source file only",
    )
    record("quant0 != 2", np.array([r["quant0"] for r in rows])[mask] != 2, "source file only")
    for tag in TAGS:
        arr = np.empty((len(rows), 2))
        for fn, where in lookup.items():
            scores = np.load(ix.out / Path(fn).stem / (tag + ".npy"))
            for k, j in where.items():
                arr[j] = scores[rows[j]["within_file"]]
        np.save(U / (tag + ".npy"), arr)
    del mm
    torch.cuda.empty_cache()
    refit.Q = U
    refit.P = D
    refit.main()
    for tag in TAGS:
        for path, stage, ind in [(Q, "primary", sel), (U, "uniform JPEG", np.arange(len(rows)))]:
            s = np.column_stack(
                (np.load(path / (tag + ".npy")), np.load(path / (tag + "_refit.npy")))
            )[ind][mask]
            for j, n in enumerate(["CSA", "WSA", "refit"]):
                record(tag + "_" + n, s[:, j], stage)
    dump(Q / "encoding_check.csv", tests)
    print(tests[:8])


if __name__ == "__main__":
    main()
