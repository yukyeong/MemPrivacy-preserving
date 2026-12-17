"""Image-only source audit. Run after prepare.py using the archived, pre-head features."""

import os

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
import json, warnings
import numpy as np
import sklearn
from scipy.stats import rankdata
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from settings import (
    BASE,
    KD,
    LOW,
    OUTPUT_DIR,
    TABLES_DIR,
    SCORES_DIR,
    PROJECT_ROOT,
    TASKS,
    G,
    SEEDS,
    tag,
    sha,
    read,
    dump,
)

SAVE = OUTPUT_DIR / "c2st"
NF, NPERM, CVSEED = 5, 1000, 61731
warnings.simplefilter("error", ConvergenceWarning)


def heldout_p(y, s, strata, rng):
    """Conditional one-sided rank test on just this held-out fold. Never pool dependent folds."""
    ranks = rankdata(s)
    observed = ranks[y == 1].sum()
    m = int(y.sum())
    assert len(y) == 2 * m
    if strata is not None:  # one positive and one negative per ImageNet class
        pairs = np.argsort(strata, kind="stable").reshape(-1, 2)
        assert len(pairs) == 1000 and np.all(y[pairs].sum(1) == 1)
        assert np.all(strata[pairs[:, 0]] == strata[pairs[:, 1]])
        a, b = ranks[pairs].T
        null = a.sum() + rng.integers(2, size=(NPERM, m), dtype=np.int8) @ (b - a)
    else:
        null = rng.permuted(np.broadcast_to(ranks, (NPERM, len(y))), axis=1)[:, :m].sum(1)
    return (1 + np.count_nonzero(null >= observed)) / (1 + NPERM)


def probe(x, y, seed, strata):
    x = np.array(x, dtype=np.float64, order="C", copy=True)
    assert np.isfinite(x).all() and x.shape == (len(y), 512)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    assert np.max(abs(norms - 1)) < 0.01
    x /= norms
    folds = np.full(len(y), -1, np.int8)
    score = np.full(len(y), np.nan)
    split = StratifiedKFold(n_splits=NF, shuffle=True, random_state=CVSEED + seed)
    stratum = y if strata is None else 2 * strata + y
    p = []
    auc = []
    for k, (tr, va) in enumerate(split.split(x, stratum)):
        assert (folds[va] == -1).all() and not np.intersect1d(tr, va).size
        assert 2 * int(y[va].sum()) == len(va) and NF * len(va) == len(y)
        lr = LogisticRegression(
            penalty="l2", solver="lbfgs", SCORES_DIR=1.0, max_iter=1000, tol=1e-8
        )
        lr.fit(x[tr], y[tr])
        folds[va] = k
        score[va] = lr.predict_proba(x[va])[:, 1]
        auc.append(roc_auc_score(y[va], score[va]))
        p.append(
            heldout_p(
                y[va],
                score[va],
                None if strata is None else strata[va],
                np.random.default_rng(CVSEED + 10 * seed + k),
            )
        )
    assert (folds >= 0).all() and np.isfinite(score).all()
    stats = dict(
        CVseed=CVSEED + seed,
        FoldMeanAUC=np.mean(auc),
        FoldSDAUC=np.std(auc, ddof=1),
        AUC_p_Bonf5=min(1.0, NF * min(p)),
    )
    for k in range(NF):
        stats["AUC_fold" + str(k + 1)] = auc[k]
        stats["p_fold" + str(k + 1)] = p[k]
    return folds, score, stats


def evaluate(arm, task, group, seed, kind, ids, y, x, source, checkpoint="", strata=None):
    dataset = "CC3M" if arm == "Native" else task
    file = SAVE / f"{arm}_{task}_{group}_{seed}_{kind}.npz"
    if kind == "FrozenImageLR":
        folds, s, stats = probe(x, y, seed, strata)
    else:
        folds = np.full(len(y), -1, np.int8)
        s = x.astype(float)
        stats = {}
    fpr, tpr, cuts = roc_curve(y, s, drop_intermediate=False)
    a = roc_auc_score(y, s)
    m = int(y.sum())
    n = len(y) - m
    j = np.flatnonzero(np.rint(fpr * n).astype(int) <= n // 20)[-1]
    pred = s >= cuts[j]
    tp = int(y[pred].sum())
    fp = int(pred.sum()) - tp
    assert tp / m == tpr[j] and fp / n == fpr[j] and fp <= n // 20
    np.savez_compressed(file, ids=ids, y=y, fold=folds, score=s)
    with np.load(file) as z:
        assert np.array_equal(z["ids"], ids) and roc_auc_score(z["y"], z["score"]) == a
    print(arm, task, group, seed, kind, f"{a:.6f}", tp, fp, flush=True)
    return dict(
        Arm=arm,
        Dataset=dataset,
        Task=task,
        Group=group,
        Seed=seed,
        Probe=kind,
        Npos=m,
        Nneg=n,
        AUC=a,
        pAUROC05_std=roc_auc_score(y, s, max_fpr=0.05),
        TPR5=tp / m,
        FPR5=fp / n,
        TP5=tp,
        FP5=fp,
        Threshold5=cuts[j],
        **stats,
        File=str(file.relative_to(OUTPUT_DIR)),
        SHA256=sha(file),
        Input=str(source.relative_to(PROJECT_ROOT)),
        InputSHA256=sha(source),
        CheckpointSHA256=checkpoint,
    )


def verify_test(name, ids, digests):
    rows = read(SCORES_DIR / name)
    assert len(rows) == len(ids) + 2000
    assert len({r["sha256"] for r in rows}) == len(rows) == len({r["id"] for r in rows})
    n = len(ids) // 2
    for i, r in enumerate(rows[: 2 * n]):
        assert (str(ids[i]), digests[i], "test", int(i < n)) == (
            r["id"],
            r["sha256"],
            r["split"],
            int(r["y_true"]),
        )
    assert all(r["split"] == "calibration" for r in rows[2 * n :])
    return np.repeat(np.array([1, 0], dtype=np.int8), n)


def run():
    SAVE.mkdir(exist_ok=True)
    index = LOW / "sensitivity/data/image_index.csv"
    rows = read(index)
    with np.load(BASE / "native/design.npz") as z:
        test = z["test"]
        assert len(test) == 20000 and not np.intersect1d(test, z["cal"]).size
    ids = np.array([rows[i]["uid"] for i in test])
    y = verify_test("CC3M_IDs.csv", ids, [rows[i]["sha"] for i in test])
    assert np.array_equal(y, np.array([rows[i]["role"] == "train_test" for i in test]))
    lengths = np.array([int(rows[i]["long_edge"]) for i in test])
    results = [
        evaluate("Native", "All", "All", 0, kind, ids, y, v, index)
        for kind, v in [("LongEdge_ne_512", lengths != 512), ("LongEdge_px", lengths)]
    ]
    assert abs(results[0]["AUC"] - 0.98125) < 1e-12
    proofs = {
        (r["task"], r["group"]): r for r in read(BASE / "input_check.csv") if r["model"] == "ref"
    }
    for task in TASKS:
        manifest = KD / "manifests" / f"{task}.csv"
        lookup = read(manifest)
        order = KD / "features" / task / "order.csv"
        original = read(order)
        assert len(original) == len(lookup)
        assert all(all(lookup[i][k] == v for k, v in r.items()) for i, r in enumerate(original))
        samples = {}
        for seed in SEEDS:
            with np.load(KD / "paired/splits" / f"{task}_{seed}.npz") as d:
                idx = np.r_[d["private"][3000:], d["negative"][3000:]]
            assert len(idx) == 10000 and all(int(lookup[i]["Index"]) == i for i in idx)
            lab = verify_test(f"{task}_{seed}_IDs.csv", idx, [lookup[i]["sha256"] for i in idx])
            cls = np.array([int(lookup[i]["label"]) for i in idx]) if task == "ImageNet" else None
            samples[seed] = (idx, lab, cls)
        for group in G:
            native = BASE / "native_cache" / f"{task}_{tag(group)}_ref.npz"
            meta = json.loads(native.with_suffix(".json").read_text())
            path = KD / "features" / task / f"{tag(group)}_ref_image.npy"
            cache = json.loads(path.with_name(tag(group) + "_ref.json").read_text())
            proof = proofs[task, group]
            ck = meta["target_sha256"]
            assert meta["index_sha256"] == sha(index) and meta["npz_sha256"] == sha(native)
            assert ck == proof["weight_sha256"] == cache["sha"]
            assert cache["manifest"] == sha(order) and sha(path) == proof["image_features_sha256"]
            with np.load(native) as z:
                results.append(
                    evaluate(
                        "Native", task, group, 0, "FrozenImageLR", ids, y, z["x"][test], native, ck
                    )
                )
            images = np.load(path, mmap_mode="r")
            for seed, (idx, lab, cls) in samples.items():
                results.append(
                    evaluate(
                        "Paired",
                        task,
                        group,
                        seed,
                        "FrozenImageLR",
                        idx,
                        lab,
                        images[idx],
                        path,
                        ck,
                        cls,
                    )
                )
    assert len(results) == 26
    results.sort(key=lambda r: (r["Arm"], r["Task"], r["Group"], r["Seed"], r["Probe"]))
    dump(TABLES_DIR / "c2st.csv", results)
    notes(results)


def notes(results):
    lines = [
        "# 仅凭图像能否识别数据来源或分组？",
        "",
        "采用用户提供的 OpenLVLM-MIA 第 5 页 §6.1.1 的分类器双样本检验（C2ST）思路。原文使用 DINOv2-base。此处改用任务对应的冻结 CLIP 教师图像特征，教师可能在预训练或微调时接触过候选样本，尤其是 CC3M。因此这些特征独立于本次新增的蒸馏投影，但未必独立于原模型的训练经历。长边规则无需查询模型。",
        "",
        "## 主要结果",
        "",
        "| 参考权重所属任务 | 冻结教师 | CC3M 来源 AUC | CC3M TPR@5% | 受控分组 AUC，五种子均值 ± SD | 受控 TPR@5%，五种子均值 ± SD |",
        "|---|---|---:|---:|---:|---:|",
    ]

    def ms(vals):
        return f"{np.mean(vals):.5f} ± {np.std(vals, ddof=1):.5f}"

    for t in TASKS:
        for g in G:
            a, *b = [r for r in results if r["Task"] == t and r["Group"] == g]
            assert a["Arm"] == "Native" and len(b) == 5
            lines.append(
                f"| {t} | {g} | {a['AUC']:.5f} | {a['TPR5']:.5f} | "
                + ms([v["AUC"] for v in b])
                + " | "
                + ms([v["TPR5"] for v in b])
                + " |"
            )
    long = next(r for r in results if r["Probe"] == "LongEdge_px")
    flag = next(r for r in results if r["Probe"] == "LongEdge_ne_512")
    lines.extend(
        [
            "",
            f"原始 JPEG 长边不等于 512 像素的图像在 CC3M 训练来源有 {flag['TP5']:,}/10,000 张，在验证来源有 {flag['FP5']:,}/10,000 张。该二值规则的 AUC 为 {flag['AUC']:.5f}。直接以长边像素数排序的 AUC 为 {long['AUC']:.5f}。两项都是对既有数据的描述性检查，没有交叉验证或显著性检验。该规则揭示了图像处理或数据来源差异，无法据此判定哪些样本被模型训练使用。",
            "",
            "## 样本和计算口径",
            "",
            "- Native 使用 adaptive_mia_audit/native/design.npz 的 test。四个参考权重共享同一批 10,000 个训练来源样本和 10,000 个验证来源样本。Task 只表示冻结教师的任务。Seed=0 是固定组标识。LongEdge 两行中 All 代表共用一次的元数据对照。",
            "- Paired 使用 kd_comparison/paired/splits 的 private[3000:] 和 negative[3000:] 各 5,000 张，标签表示是否纳入受控投影训练。不同种子的测试图像可重叠。标准差描述五次划分的波动，不是五次骨干重训的置信区间。",
            "- 每组均与 scores 下对应的 IDs 清单逐条验证图像 ID、SHA-256、标签及顺序，排除校准样本。复核归档文件和预先记录的教师权重哈希。Native 只读取 native_cache 的 x，Paired 只读取 kd_comparison/features 中的 *_ref_image.npy，不使用文本、攻击分数或新增投影输出。",
            f"- 每个 512 维向量单独做 L2 归一化。用 scikit-learn {sklearn.__version__} 的 L2 逻辑回归（C=1，lbfgs，tol=1e-8）在 4 折拟合，在留出折预测正类概率。分层五折随机数种子为 {CVSEED}+Seed，同一批样本共享折号。受控 ImageNet 按类别与标签联合分层，每个类别每折正负各一例。其他组按二元标签分层。每张图恰有一个折外预测。此分类器使用其余四折的真实分组标签，仅作输入可分性诊断，不能作为无标签攻击成绩。",
            "- AUC 为全部折外概率的 AUROC，不做事后反转。pAUROC05_std 为 sklearn 的标准化部分 AUC（max_fpr=0.05，随机基线 0.5）。TPR5 采用实际 FPR 不超过 5% 的最宽松阈值，包含全部同分样本，不插值。FPR5、TP5、FP5、Threshold5 分别是对应实际 FPR、计数及阈值。FoldSDAUC 是五个折内 AUC 的样本标准差。",
            "- 原文没有详述其 1,000 次检验的实现。这里对每个已留出的验证折固定其预测，随机置换该折标签 1,000 次，保持正负样本数，受控 ImageNet 只在同类两张图中交换。单侧 p 为 (1 + 置换 AUC ≥ 该折观测 AUC 的次数)/1001。AUC_p_Bonf5 为 min(1, 5 × 最小折内 p)，只对本行五折校正。该辅助检验要求原假设下组内标签可交换，未对模型、任务和种子作联合校正，不是对汇总折外 AUC 的全流程重拟合检验。",
            "- c2st.csv 的 File 指向逐图文件，路径相对于 experiments/inverted_mia_audit。ids 对应 scores 的测试 ID，y 为正类标签，fold 为 0 至 4 的留出折索引（元数据规则取 -1），score 为折外概率或直接规则值。CSV 的折序号从 1 开始。",
            "",
        ]
    )
    (TABLES_DIR / "c2st_notes.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    run()
