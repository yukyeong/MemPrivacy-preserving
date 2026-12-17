"""Tie-correct empirical ROC, fixed thresholds, and paired utility measurements."""

import numpy as np
import torch
import torch.nn.functional as F
from config import (
    FEATURES_DIR,
    GROUPS as GROUPS,
    KD_OUTPUT_DIR as KD_OUTPUT_DIR,
    FIG5_DIR as FIG5_DIR,
    PROJECT_ROOT as PROJECT_ROOT,
    STUDENTS as STUDENTS,
    TASKS as TASKS,
    V as V,
    dump as dump,
    ident,
    json as json,
    read as read,
    save as save,
    sha as sha,
    short as short,
    spec as spec,
)

PRIV = ["MIAcc", "AUC", "TPR@1%FPR", "TPR@5%FPR", "TPR@10%FPR"]
METHODS = [
    "Teacher",
    "Vanilla KD",
    "DMP-ref",
    "SELENA-OOF",
    "TinyCLIP-AM",
    "PromptKD-KL",
    "Ours-head",
]
SEEDS = [17, 29, 43, 71, 101]


def roc(scores, th):
    a = np.asarray(scores, dtype=float)
    assert len(a) % 2 == 0 and np.isfinite(a).all()
    n = len(a) // 2
    order = (-a).argsort(kind="stable")
    keep = np.where(np.r_[a[order][:-1] != a[order][1:], True])[0]
    tp = np.r_[0, (order < n).cumsum()[keep]]
    fp = np.r_[0, keep + 1] - tp
    auc = float(np.trapezoid(tp / n, fp / n))
    acc = float(((a[:n] >= th).sum() + (a[n:] < th).sum()) / (2 * n))
    return [acc, auc] + [float(tp[fp * 100 <= i * n].max() / n) for i in (1, 5, 10)]


def scores(q, th):
    base = roc(q, th)
    r = dict(zip(PRIV, base))
    r.update(
        FlipAcc=1 - base[0], FlipAUC=1 - base[1], AUCstar=max(base[1], 1 - base[1]), Threshold=th
    )
    return r


def features(task, g, k):
    p = FEATURES_DIR / task / ident(g, k)
    return [
        F.normalize(torch.from_numpy(np.load(str(p) + "_" + s + ".npy")).cuda(), dim=-1)
        for s in ["image", "text"]
    ]


def rank(logits):
    ix = logits.topk(10, dim=1).indices
    i = torch.arange(len(ix), device=ix.device)
    return ix, i


def utility(task, x, t, y, ref=None):
    if task == "ImageNet":
        a = 100 * (x @ t.T)
        ix, i = rank(a)
        metrics = {"Top-" + str(k): (ix[:, :k] == y[:, None]).any(1).float() for k in (1, 5, 10)}
        metrics["NLL"] = F.cross_entropy(a, y, reduction="none")
        metrics["TrueCos"] = a[i, y] / 100
        if ref is not None:
            b = 100 * (ref[0] @ ref[1].T)
            metrics["Agree@1"] = (ix[:, 0] == b.topk(10, dim=1).indices[:, 0]).float()
            metrics["KL"] = F.kl_div(a.log_softmax(1), b.softmax(1), reduction="none").sum(1)
    else:
        assert len(x) == 1000 and len(t) == 5000
        a = 100 * (x @ t.T)
        ix, i = rank(a)
        jx, j = rank(a.T)
        metrics = {
            "I2T-R@" + str(k): (ix[:, :k] // 5 == i[:, None]).any(1).float() for k in (1, 5, 10)
        }
        metrics.update(
            {
                "T2I-R@" + str(k): (jx[:, :k] == j[:, None] // 5).any(1).float().view(-1, 5).mean(1)
                for k in (1, 5, 10)
            }
        )
        metrics["mR"] = torch.stack(list(metrics.values())).mean(0)
        metrics["TrueCos"] = a[j // 5, j].view(-1, 5).mean(1) / 100
        if ref is not None:
            b = 100 * (ref[0] @ ref[1].T)
            metrics["Agree@1"] = (ix[:, 0] == b.topk(10, dim=1).indices[:, 0]).float()
            kl = lambda s, q: F.kl_div(s.log_softmax(1), q.softmax(1), reduction="none").sum(1)
            metrics["KL"] = (kl(a, b) + kl(a.T, b.T).view(-1, 5).mean(1)) / 2
    return metrics


def means(metrics):
    return {k: float(v.double().mean()) for k, v in metrics.items()}
