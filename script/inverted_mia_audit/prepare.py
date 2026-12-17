"""Freeze aligned, test/calibration-separated score tables, without retraining the targets."""

from pathlib import Path
import hashlib
import json
import numpy as np
from settings import (
    ATT,
    BASE,
    SCORES_DIR,
    CLIP,
    G,
    KD,
    KIT,
    LOW,
    OPEN,
    OUTPUT_DIR,
    TABLES_DIR,
    PROJECT_ROOT,
    SEEDS,
    TASKS,
    dump,
    model,
    models,
    read,
    save,
    sha,
    tag,
)
import shutil, zipfile


def prep():
    main = BASE / "native"
    with np.load(main / "design.npz") as h:
        ids = np.r_[h["test"], h["cal"]]
        assert len(set(ids) & set(np.r_[h["mixed"], h["known"], h["bank"]])) == 0
    index = read(main / "order.csv")
    native = [index[i] for i in ids]
    assert len(set(r["uid"] for r in native)) == len(set(r["sha"] for r in native)) == 22000
    for j, r in enumerate(native):
        assert (r["uid"][0] == "T") == (j < 10000 or 20000 <= j < 21000)
    y = lambda n: np.r_[np.ones(n), np.zeros(n), np.ones(1000), np.zeros(1000)].astype("int8")
    dump(
        SCORES_DIR / "CC3M_IDs.csv",
        [
            dict(
                id=r["uid"],
                sha256=r["sha"],
                split="test" if j < 20000 else "calibration",
                y_true=int(b),
            )
            for j, (r, b) in enumerate(zip(native, y(10000)))
        ],
    )
    # RN101 ep16 is the Table III reference. Retain the ep32 attack as a separate check.
    full = read(LOW / "data/image_index.csv")
    byid = {r["uid"]: j for j, r in enumerate(full)}
    ix = [byid[r["uid"]] for r in native]
    assert all(full[j]["sha"] == r["sha"] for j, r in zip(ix, native))
    rn = np.load(LOW / "data/III_ref.npy")[ix]
    rnmeta = next(
        v
        for v in json.loads((LOW / "models.json").read_text())
        if v["table"] == "III" and v["key"] == "ref"
    )
    assert rnmeta["n_tensors"] == rnmeta["tensors_equal_to_ep32"] == 795
    records = []
    refdata = read(BASE / "input_check.csv")
    srcmeta = {(r["task"], r["group"], r["model"]): r for r in refdata}
    for t in TASKS:
        manifest = read(KD / "manifests" / (t + ".csv"))
        for sd in SEEDS:
            with np.load(KD / "paired/splits" / f"{t}_{sd}.npz") as h:
                p, n = h["private"], h["negative"]
                idx = np.r_[p[3000:], n[3000:], p[2000:3000], n[2000:3000]]
                assert (
                    len(set(idx)) == 12000
                    and len(
                        set(idx)
                        & set(np.r_[p[:2000], n[:2000], h["known"], h["utility"], h["reference"]])
                    )
                    == 0
                )
            assert len({manifest[i]["sha256"] for i in idx}) == 12000
            dump(
                SCORES_DIR / f"{t}_{sd}_IDs.csv",
                [
                    dict(
                        id=i,
                        sha256=manifest[i]["sha256"],
                        split="test" if j < 10000 else "calibration",
                        y_true=int(b),
                    )
                    for j, (i, b) in enumerate(zip(idx, y(5000)))
                ],
            )
        for g in G:
            for k in models(g):
                nm = t + "_" + tag(g) + "_" + k
                path = main / (nm + ".npz")
                a = json.loads((BASE / "native_cache" / (nm + ".json")).read_text())
                assert (
                    sha(PROJECT_ROOT / a["target"]) == a["target_sha256"]
                    and sha(PROJECT_ROOT / a["wsa"]) == a["wsa_sha256"]
                )
                assert sha(BASE / "native_cache" / (nm + ".npz")) == a["npz_sha256"]
                with np.load(path) as n:
                    raw = {att: n[att] for att in ATT}
                with np.load(BASE / "native_cache" / (nm + ".npz")) as f:
                    assert abs(raw["CSA"] - (f["x"][ids] * f["t"][ids]).sum(1)).max() < 1e-6
                    assert np.array_equal(raw["WSA"], f["wsa"][ids])

                def emit(arm, seed, data, idxname, src, meta, extra=""):
                    file = nm + "_" + arm + "_" + str(seed) + ".npz"
                    np.savez_compressed(SCORES_DIR / file, **data)
                    records.append(
                        dict(
                            Task=t,
                            Group=g,
                            Model=model(g, k),
                            Arm=arm,
                            Seed=seed,
                            File=file,
                            Index=idxname,
                            SHA256=sha(SCORES_DIR / file),
                            Source=str(src.relative_to(PROJECT_ROOT)),
                            SourceSHA=sha(src),
                            Base=meta["target"],
                            BaseSHA=meta["target_sha256"],
                            AttackWeights=meta.get("wsa", ""),
                            AttackSHA=meta.get("wsa_sha256", ""),
                            HeadBundleSHA=extra,
                        )
                    )

                if nm == "ImageNet_rn101_ref":
                    emit("Ep32", 0, raw, "CC3M_IDs.csv", path, a)
                    assert abs(raw["CSA"] - rn[:, 0]).max() < 1e-5
                    for field in ("target", "wsa"):
                        assert sha(PROJECT_ROOT / rnmeta[field]) == rnmeta[field + "_sha256"]
                    emit(
                        "Native",
                        0,
                        dict(CSA=rn[:, 0], WSA=rn[:, 1]),
                        "CC3M_IDs.csv",
                        LOW / "data/III_ref.npy",
                        rnmeta,
                    )
                else:
                    emit("Native", 0, raw, "CC3M_IDs.csv", path, a)
                for sd in SEEDS:
                    name = f"{t}_{sd}_IDs.csv"
                    idx = np.array([int(r["id"]) for r in read(SCORES_DIR / name)])
                    file = BASE / "scores" / t / tag(g) / str(sd) / (k + ".npz")
                    m = json.loads(file.with_suffix(".json").read_text())
                    heads = (
                        KD
                        / "paired"
                        / t
                        / tag(g)
                        / str(sd)
                        / (("eb" if k == "ref" else k) + "_heads.pt")
                    )
                    assert sha(heads) == m["heads_sha"]
                    with np.load(file) as data:
                        assert np.array_equal(data["ids"], idx)
                        for arm in ["T"] if k == "ref" else ["U", "D"]:
                            assert m[arm]["max_replay_error"] < 1e-6
                            h = srcmeta[t, g, k]
                            assert h["weight_sha256"] == a["target_sha256"]
                            emit(
                                arm,
                                sd,
                                {at: data[arm + "_" + at] for at in ATT},
                                name,
                                file,
                                {"target": h["path"], "target_sha256": h["weight_sha256"]},
                                m["heads_sha"],
                            )
                print(nm, "done", flush=True)
    assert len(records) == 201
    dump(SCORES_DIR / "manifest.csv", records)
    dump(TABLES_DIR / "provenance.csv", records)
    for f in ["native_utility", "utility_runs", "utility_ImageNet", "utility_Flickr30k"]:
        shutil.copyfile(BASE / "tables" / (f + ".csv"), TABLES_DIR / (f + ".csv"))
    # Only the explicitly reviewed local scoring functions are loaded by audit.py.
    bundled = Path(__file__).parent / "reference/inverted_mia_eval.py"
    scorer_source = KIT if KIT.is_file() else bundled
    if scorer_source == KIT:
        with zipfile.ZipFile(KIT) as archive:
            src = archive.read("Inverted_MIA_Reproduction_Kit/inverted_mia_eval.py")
    else:
        src = bundled.read_bytes()
    if (
        hashlib.sha256(src).hexdigest()
        != "fd4b23a2e1edadb334116a9e38f8f866dee05b31f59e27d4b790f023423c406a"
    ):
        raise ValueError("Unexpected inverted_mia_eval.py digest")
    (SCORES_DIR / "inverted_mia_eval.py").write_bytes(src)
    save(
        OUTPUT_DIR / "sources.json",
        {
            (
                f.relative_to(PROJECT_ROOT).as_posix() if f.is_relative_to(PROJECT_ROOT) else f.name
            ): sha(f)
            for f in [
                scorer_source,
                OPEN,
                CLIP,
                PROJECT_ROOT / "script/eval/mia_eval.py",
                SCORES_DIR / "inverted_mia_eval.py",
                SCORES_DIR / "manifest.csv",
                BASE / "independent_check.json",
            ]
        },
    )
    print("PASS", len(records))


if __name__ == "__main__":
    prep()
