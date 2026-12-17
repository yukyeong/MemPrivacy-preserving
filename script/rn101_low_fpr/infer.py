"""Strict frozen RN101 table checkpoints and archived WSA classifiers, score verified local CC3M rows only."""

import ast, sys, os, csv, io, time, tarfile, hashlib, json, collections, gc, math
from pathlib import Path
from PIL import Image, ImageFile
from recover import P, R, C
from archive import MODELS, ATTACK_SOURCE

sys.path.insert(0, str(R / "experiments/reviewer_revision/tableII_fig5/recheck"))
import evaluate as ev
from evaluate import torch, np, DataLoader, open_clip, build
from torch import nn
from torch.nn import functional as F
from numpy._core.multiarray import scalar
from functools import lru_cache

ARCH = {
    "ref": "RN101",
    "eb": "timm-efficientnet-b0",
    "mv": "timm_mobilenetv3_small_100",
    "ms": "timm-mobilevit_s",
}
out = P / "parts"
ev.log = print


def h(b):
    return hashlib.sha256(b).hexdigest()


def fhash(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def attack_class():
    path = ATTACK_SOURCE
    node = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "Attack_M"
    )
    env = {"torch": torch, "nn": nn, "F": F}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), env)
    return env["Attack_M"]


def models():
    mm = []
    log = []
    pre = None
    atype = attack_class()
    for table, rows in MODELS.items():
        for k, stem in rows.items():
            a = (
                R
                / "results/defense_results"
                / ("unimodal_student_models" if k == "ref" else "privacy-protected_student_models")
                / (stem + ".pt")
            )
            b = (
                R
                / "results/attack_results"
                / (stem + ("_mia.pt" if table == "III" else "_mia_ret.pt"))
            )
            m, tr, name, ep = build(ARCH[k], a)
            if pre is None:
                pre = tr
            assert str(pre) == str(tr)
            with torch.serialization.safe_globals(
                [
                    np.dtype,
                    scalar,
                    (scalar, "numpy.core.multiarray.scalar"),
                    type(np.dtype("float64")),
                    type(np.dtype("float32")),
                    type(np.dtype("int64")),
                ]
            ):
                ck = torch.load(b, weights_only=True, map_location="cpu")
            wsa = atype(1024)
            wsa.load_state_dict(ck["attack_model_state_dict"], strict=True)
            assert "rn101" in stem.lower()
            mm.append((table + "_" + k, m, wsa.eval().cuda()))
            d = dict(
                table=table,
                key=k,
                target=str(a.relative_to(R)),
                arch=ARCH[k],
                target_sha256=fhash(a),
                wsa=str(b.relative_to(R)),
                wsa_sha256=fhash(b),
                stored_name=str(ck["model_name"]),
                hyper_lambda=float(ck["hyper_lambda"]),
                train_threshold=float(ck["train_threshold"]),
                n_aux=int(ck["nontrain_length"]),
                n_candidates=int(ck["length_train"]),
                epoch=ep,
                name=name,
                strict=True,
            )
            if table == "III" and k == "ref":
                left = ev.load(a)[0]
                right = ev.load(R / "pretrained_models/RN101_cc3m_12m_ep32.pt")[0]
                assert left.keys() == right.keys()
                d["tensors_equal_to_ep32"] = sum(int(torch.equal(left[q], right[q])) for q in left)
                d["n_tensors"] = len(left)
            log.append(d)
            print(table, k, a.name, ck["model_name"], ck["train_threshold"])
    (P / "models.json").write_text(json.dumps(log, indent=2, ensure_ascii=False, default=str))
    return mm, pre


def index():
    train = R / "datasets/cc3m_train.csv"
    tsv = R / "datasets/cc3m_train.tsv"
    val = R / "datasets/cc3m_val.tsv"
    small = [tuple(x.split("\t")) for x in tsv.read_text().splitlines()]
    assert len(small) == 15840
    ids = {}
    for j, item in enumerate(csv.DictReader(train.open(), delimiter="\t")):
        i = int(Path(item["filepath"]).stem)
        assert item["filepath"] == f"train/{i % 1000}/{i}.jpg" and small[i][0] == item["title"]
        ids[i] = j
    assert len(ids) == 4179
    big = {}
    # Hash the complete caption + URL. A caption alone is not a unique join key.
    with val.open("rb") as g:
        for i, s in enumerate(g):
            big.setdefault(hashlib.sha256(s.rstrip(b"\r\n")).digest(), i)
    assert i + 1 == 3318333
    return small, ids, big


def read_shard(path, join, extra):
    small, ids, big = join
    rows = []
    skips = collections.Counter()

    def append(k, d):
        if not k:
            return
        key = int(k)
        if extra is not None and key not in extra:
            return
        if "txt" not in d or "jpg" not in d:
            skips["no_cap_image"] += 1
            return
        cap = d["txt"].decode("utf-8")
        if "train-" in path.name:
            url = json.loads(d["json"])["url"]
            idx = big.get(hashlib.sha256((cap + "\t" + url).encode()).digest())
            if idx is None:
                skips["join_failed"] += 1
                return
            split = "official_train"
            uid = "T" + str(idx)
            entry = -1
        else:
            if not (0 <= key < len(small)) or small[key][0] != cap:
                skips["join_failed"] += 1
                return
            url = small[key][1]
            idx = key
            if extra is not None and json.loads(d["json"])["url"] != url:
                skips["url_changed"] += 1
                return
            split = "official_val"
            uid = "V" + str(idx)
            entry = ids.get(idx, -1)
        raw = d["jpg"]
        rows.append(
            (
                raw,
                cap,
                dict(
                    uid=uid,
                    split=split,
                    local_tsv_row0=idx,
                    local_csv_row0=entry,
                    source=path.name,
                    key=k,
                    sha=h(raw),
                    url=h(url.encode()),
                    caption=h(" ".join(cap.lower().split()).encode()),
                ),
            )
        )

    prev = None
    d = {}
    with tarfile.open(path) as f:
        for m in f:
            if not m.isfile() or m.size > 20_000_000:
                continue
            k, e = Path(m.name).name.rsplit(".", 1)
            if k != prev:
                append(prev, d)
                prev = k
                d = {}
            if e in ["txt", "jpg", "json"]:
                d[e] = f.extractfile(m).read()
        append(prev, d)
    return rows, skips


class Dataset:
    def __init__(self, rows, pre):
        self.rows = rows
        self.pre = pre

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        raw, c, meta = self.rows[i]
        try:
            with Image.open(io.BytesIO(raw)) as im:
                im = im.convert("RGB")
                # Match gather_cc preprocessing without re-encoding JPEG a second time.
                if min(im.size) * 3 < max(im.size):
                    return None
                im.thumbnail((512, 512), Image.Resampling.BICUBIC)
                thumb = im.convert("L").resize((16, 16), Image.Resampling.BILINEAR)
                return self.pre(im), c, i, h(thumb.tobytes())
        except (ValueError, Image.DecompressionBombError, OSError, OverflowError):
            return None


def collate(batch):
    a = [v for v in batch if v is not None]
    if not a:
        return None
    im, c, i, s = zip(*a)
    return torch.stack(im), open_clip.tokenize(c), i, s


@torch.inference_mode()
def run(rows, pre, mm, path, skips):
    dest = out / path.stem
    dest.mkdir(exist_ok=True, parents=True)
    if not rows:
        (dest / "done.json").write_text(json.dumps(dict(rows=0, skips=skips)))
        return
    loader = DataLoader(
        Dataset(rows, pre),
        batch_size=32,
        pin_memory=True,
        num_workers=4,
        collate_fn=collate,
        drop_last=False,
    )
    data = []
    arrays = {k: [] for k, _, __ in mm}
    features = {k: [] for k, _, __ in mm}
    for batch in loader:
        if batch is None:
            continue
        images, txt, idx, thumbs = batch
        img = images.cuda(non_blocking=True)
        text = txt.cuda(non_blocking=True)
        for i, th in zip(idx, thumbs):
            data.append(dict(rows[i][2], thumb=th))
        for tag, m, wsa in mm:
            with torch.autocast("cuda"):
                a, b, _ = m(img, text)
            z = torch.cat([a, b], 1).float()
            sim = torch.diagonal(a.float() @ b.float().T)
            prob = wsa(z)[:, 1].sigmoid()
            arrays[tag].append(torch.stack([sim, prob], 1).cpu().numpy())
            features[tag].append(z.cpu().numpy())
    skips["decode_or_aspect"] = len(rows) - len(data)
    if data:
        with (dest / "images.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
        for tag, _, __ in mm:
            a = np.concatenate(arrays[tag])
            z = np.concatenate(features[tag])
            assert a.shape == (len(data), 2) and np.isfinite(a).all() and np.isfinite(z).all()
            np.save(dest / (tag + ".npy"), a)
            np.save(dest / (tag + "_feat.npy"), z)
    (dest / "done.json").write_text(json.dumps(dict(rows=len(data), skips=skips)))


def main():
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    print("torch", torch.__version__, torch.cuda.get_device_name(0))
    plan = json.loads((P / "shards.json").read_text())["names"]
    info = json.loads((P / "archive_inventory.json").read_text())
    models_list, pre = models()
    join = index()
    print("local TSV and CSV index ready")
    st = time.time()
    wait = None
    while True:
        extra = {}
        if (P / "extra.json").is_file():
            for item in json.loads((P / "extra.json").read_text()):
                if item["ids"]:
                    extra[item["file"]] = set(item["ids"])
                    info[item["file"]] = {"lfs": {"sha256": item["sha256"]}}
        if any(Path(n).name != n or not n.endswith(".tar") for n in list(plan) + list(extra)):
            raise ValueError("Unexpected shard name")
        pending = [
            n for n in list(plan) + list(extra) if not (out / Path(n).stem / "done.json").exists()
        ]
        ready = [n for n in pending if (C / n).exists()]
        if not ready:
            if not pending:
                break
            if wait is None:
                wait = time.time()
                print("waiting for", len(pending), "shards")
            if time.time() - wait > float(os.environ.get("RN101_SHARD_WAIT", "0")):
                raise FileNotFoundError(f"Missing shard files in {C}: {pending}")
            time.sleep(4)
            continue
        wait = None
        path = C / ready[0]
        assert fhash(path) == info[path.name]["lfs"]["sha256"]
        rows, skips = read_shard(path, join, extra.get(path.name))
        run(rows, pre, models_list, path, skips)
        print(
            path.name,
            "matched",
            len(rows),
            "skips",
            dict(skips),
            "elapsed",
            round(time.time() - st, 1),
            flush=True,
        )
        del rows
        gc.collect()


if __name__ == "__main__":
    main()
