"""Paired second-stage transfer experiment. No backbone weight updates."""

import ast, importlib.util, sys, time
import torch.nn.functional as F
import numpy as np
import torch
from stats_kd import (
    GROUPS,
    METHODS,
    KD_OUTPUT_DIR,
    PROJECT_ROOT,
    SEEDS,
    STUDENTS,
    TASKS,
    features,
    means,
    read,
    roc,
    save,
    scores,
    short,
    utility,
)
from torch import nn
from types import SimpleNamespace

PAIRED_DIR = KD_OUTPUT_DIR / "paired"
BATCH = 256
EPOCHS = (1, 2, 3, 4, 6, 8, 10)


def official():
    # Import actual local losses without executing unrelated package training entry points.
    def module(path, name):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    tiny = PROJECT_ROOT / "Additional-experiments/TinyCLIP/src/open_clip"
    sys.modules["open_clip.loss"] = module(tiny / "loss.py", "tiny_loss")
    clip = module(tiny / "clip_soft_loss.py", "tiny_soft").ClipSoftLoss(
        local_loss=True, rank=0, world_size=1
    )
    # Single GPU. gather_feature() in the checkout always expects a distributed process group.
    clip.gather_feature = lambda z: z
    ks = module(PROJECT_ROOT / "src/open_clip/loss.py", "cross_kd")
    args = SimpleNamespace(
        t_embed_dim=512,
        s_embed_dim=512,
        alpha_afd_loss=0.0,
        alpha_gd_loss=0.0,
        alpha_fd_loss=0.0,
        alpha_clastask_loss=1.0,
        alpha_ckd_loss=1.0,
        alpha_icl_loss=1.0,
        alpha_cross_kd_loss=0.0,
    )
    kd = ks.KDClipLoss(args).cuda().requires_grad_(False)
    p = PROJECT_ROOT / "CLIP-MIA/train_attackmodel.py"
    node = next(
        n
        for n in ast.parse(p.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "Attack_M"
    )
    scope = dict(torch=torch, nn=nn, F=F)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(p), "exec"), scope)
    return clip, kd, scope["Attack_M"]


def split(task, seed):
    rng = np.random.default_rng(seed)
    from collections import Counter

    manifest = read(KD_OUTPUT_DIR / "manifests" / (task + ".csv"))
    digest = [row["sha256"] for row in manifest]
    count = Counter(digest)
    keep = np.array([count[k] == 1 for k in digest])
    if task == "ImageNet":
        a = np.arange(50000).reshape(1000, 50)
        ix = rng.permuted(a, axis=1)
        ids = np.take_along_axis(ix, np.argsort(~keep[ix], axis=1, kind="stable"), axis=1).T.ravel()
        ids = ids[keep[ids]]
        assert len(ids) == 49942
        for block in ids[:29000].reshape(29, -1):
            assert len(set(block // 50)) == 1000
    else:
        ids = rng.permutation(np.where(keep[:29000])[0])
        assert len(ids) == 28998 and keep[29000:].all()
    p, r, n, aux, val = np.split(ids, [8000, 16000, 24000, min(len(ids), 29000)])
    if task == "Flickr30k":
        val = np.arange(30014, 31014)
    masks = np.zeros((5, len(p)), bool)
    for j in range(len(p)):
        masks[rng.choice(5, 2, replace=False), j] = True
    assert (masks.sum(0) == 2).all()
    d = dict(private=p, reference=r, negative=n, known=aux, utility=val, excluded=masks)
    fn = PAIRED_DIR / "splits" / f"{task}_{seed}.npz"
    fn.parent.mkdir(exist_ok=True, parents=True)
    if not fn.exists():
        np.savez(fn, **d)
    with np.load(fn) as saved:
        assert all(np.array_equal(saved[k], v) for k, v in d.items())
    return [torch.from_numpy(x).cuda() for x in d.values()]


def project(x, w):
    return F.normalize(x @ w, dim=1)


def initial(st, tt):
    # Orthogonal text-space alignment using public anchors only, identical for all student arms.
    u, _, vh = torch.linalg.svd((st.T @ tt).double(), full_matrices=False)
    return (u @ vh).float()


def hard(z, txt):
    a = 100.0 * (z @ txt.T)
    i = torch.arange(len(z), device=z.device)
    return (F.cross_entropy(a, i) + F.cross_entropy(a.T, i)) / 2


def fit(seed, init, x, idx, loss, keep=False):
    w = nn.Parameter(init.clone())
    opt = torch.optim.AdamW([w], lr=0.001, weight_decay=0.1, fused=True)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    saved = {}
    for ep in range(1, 11):
        for ix in torch.randperm(len(idx), device="cuda", generator=rng).split(BATCH):
            b = idx[ix]
            cost = loss(project(x[b], w), b, ix)
            opt.zero_grad(set_to_none=True)
            cost.backward()
            opt.step()
        if (keep and ep in EPOCHS) or ep == 10:
            saved[ep] = w.detach().clone()
    assert torch.isfinite(w).all()
    return saved


def selena(seed, init, x, p, mask, t, bank):
    target = torch.zeros((len(p), len(bank)), device="cuda")
    for j, exc in enumerate(mask):
        train = p[~exc]
        w = fit(seed + 100 + j, init, x, train, lambda z, b, i: hard(z, t[b]))[10]
        target[exc] += (100 * (project(x[p[exc]], w) @ bank.T)).softmax(1) / 2
    assert torch.allclose(target.sum(1), torch.ones(len(p), device="cuda"), atol=1e-5)
    return target


def student(method, seed, init, x, p, r, mask, t, bank, teacher):
    ids = r if method == "DMP-ref" else p
    if method == "SELENA-OOF":
        soft = selena(seed, init, x, p, mask, t, bank)
    elif method in ("Vanilla KD", "DMP-ref", "PromptKD-KL"):
        soft = (100 * (teacher[ids] @ bank.T)).softmax(1)

    def loss(z, b, i):
        if method == "DMP-ref" or method == "SELENA-OOF":
            return F.cross_entropy(100 * (z @ bank.T), soft[i])
        if method in ("Vanilla KD", "PromptKD-KL"):
            logits = 100 * (z @ bank.T)
            if method == "PromptKD-KL":
                return F.kl_div(logits.log_softmax(1), soft[i], reduction="sum") / logits.numel()
            return 0.5 * hard(z, t[b]) + 0.5 * F.kl_div(
                logits.log_softmax(1), soft[i], reduction="batchmean"
            )
        if method == "TinyCLIP-AM":
            return tiny(z, t[b], 100.0, teacher[b], t[b], 100.0)
        if method == "Ours-head":
            tasks, ckd, _, _, _, _, _, kl = ours(z, t[b], 100.0, teacher[b], t[b], 100.0)
            return tasks + ckd + kl
        raise ValueError(method)

    return fit(seed, init, x, ids, loss, True)


def interp(cal, a):
    n = len(cal) // 2
    rev = roc(cal, 0.5)[1] < 0.5
    b = -cal if rev else cal
    ix = np.argsort(-b, kind="stable")
    last = np.where(np.r_[b[ix][:-1] != b[ix][1:], True])[0]
    gap = np.r_[0, np.cumsum(np.where(ix < n, 1, -1))[last]]
    best = np.argmax(gap)
    tau = b[ix[last[best - 1]]] if best else np.nextafter(float(b.max()), np.inf)
    vals = roc(-a if rev else a, tau)
    return dict(
        CalAcc=vals[0],
        CalAUC=vals[1],
        CalTPR1=vals[2],
        CalTPR5=vals[3],
        CalTPR10=vals[4],
        Reversed=int(rev),
        CalThreshold=float(tau),
    )


def audit(x, t, p, n, aux, seed):
    # P and N are always disjoint. Only the first 2000 from each enter the unlabeled pool.
    cs = (x[: len(t)] * t).sum(1)
    both = torch.cat([p[:2000], n[:2000]])
    threshold = cs[aux].mean() + 0.5 * cs[aux].std(correction=0)
    pseudo = both[cs[both] >= threshold]
    test = torch.cat([p[3000:], n[3000:]])
    cal = torch.cat([p[2000:3000], n[2000:3000]])
    z = torch.cat([x[: len(t)], t], dim=1)
    torch.manual_seed(seed + 800)
    m = Attack(z.size(1)).cuda()
    opt = torch.optim.Adam(m.parameters(), lr=0.001, fused=True)
    m.train()
    l = len(pseudo)
    assert 1 < l <= len(aux)
    train = torch.cat([pseudo, aux[torch.randperm(len(aux), device="cuda")[:l]]])
    labels = (torch.arange(2 * l, device="cuda") < l).long()
    for _ in range(8):
        for ii in torch.randperm(2 * l, device="cuda").split(512):
            pred = m(z[train[ii]])
            loss = F.cross_entropy(pred, labels[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        idx = torch.cat([test, cal])
        all_s = torch.stack([cs[idx], m(z[idx])[:, 1].sigmoid()]).cpu().double().numpy()
    rows = []
    for attack, b in zip(("CSA", "WSA"), all_s):
        sc, va = b[:10000], b[10000:]
        d = scores(sc, 0.5)
        d.update(interp(va, sc))
        d.update(Protocol=attack, PseudoN=l, PseudoCut=float(threshold))
        rows.append(d)
    return rows, all_s.astype("float32")


def execute(task, g, seed):
    start = time.time()
    p, r, n, aux, v, mask = split(task, seed)
    tx, tt = features(task, g, "ref")
    im = task == "ImageNet"
    bank = tt if im else tt[29000:30014]
    y = v // 50 if im else None
    t = tt[torch.arange(50000, device="cuda") // 50] if im else tt[:29000]
    utext = tt if im else tt[30014:]
    folder = PAIRED_DIR / task / short(g) / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    tw = fit(seed, torch.eye(512, device="cuda"), tx, p, lambda z, b, i: hard(z, t[b]))[10]
    teacher = project(tx, tw)
    ref = (teacher[v], utext)

    def evaluate(z):
        util = means(utility(task, z[v], utext, y, ref))
        attack, pairs = audit(z, t, p, n, aux, seed)
        return (util, attack, pairs)

    baseline = evaluate(teacher)
    baseline[0]["KL"] = 0.0
    for key in GROUPS[g]:
        dest = folder / (key + ".json")
        if dest.exists():
            continue
        x, st = features(task, g, key)
        init = initial(st if im else st[29000:30014], bank)
        runs = []
        predictions = {}
        heads = {"teacher": tw.cpu(), "initial": init.cpu()}
        for method in METHODS:
            if method != "Teacher":
                heads_m = student(method, seed, init, x, p, r, mask, t, bank, teacher)
                heads[method] = heads_m[10].cpu()
            for ep in EPOCHS:
                util, at, pairs = (
                    baseline if method == "Teacher" else evaluate(project(x, heads_m[ep]))
                )
                tag = dict(
                    Task=task, Group=g, Student=STUDENTS[key], Method=method, Seed=seed, Epoch=ep
                )
                runs.append(dict(**tag, utility=util, attacks=at))
                predictions[method + "_" + str(ep)] = pairs
        np.savez(folder / (key + "_scores.npz"), **predictions)
        torch.save(heads, folder / (key + "_heads.pt"))
        save(dest, runs)
        print(task, g, seed, key, len(runs), "elapsed", round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    tiny, ours, Attack = official()
    for seed in SEEDS:
        for task in TASKS:
            for g in GROUPS:
                execute(task, g, seed)
