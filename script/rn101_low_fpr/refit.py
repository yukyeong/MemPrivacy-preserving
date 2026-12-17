"""Sensitivity audit using disjoint attack training for each frozen target."""

import ast, copy, sys, json, os
from pathlib import Path
import collections
import numpy as np
from pool import P, Q, TAGS, dump, load
from archive import ATTACK_SOURCE
import torch
from torch import nn
import torch.nn.functional as F


def definitions():
    file = ATTACK_SOURCE
    nodes = [
        n
        for n in ast.parse(file.read_text()).body
        if isinstance(n, (ast.ClassDef, ast.FunctionDef))
        and n.name in ("Attack_M", "weight_orthogonality_regularizer")
    ]
    scope = dict(torch=torch, nn=nn, F=F)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(file), "exec"), scope)
    return scope["Attack_M"], scope["weight_orthogonality_regularizer"]


def matrix(rows, tag):
    z = np.empty((len(rows), 1024), dtype="float32")
    groups = collections.defaultdict(list)
    for i, r in enumerate(rows):
        groups[Path(r["source"]).stem].append((i, int(r["within_file"])))
    for s, g in groups.items():
        h = np.load(P / "parts" / s / (tag + "_feat.npy"), mmap_mode="r")
        i, j = zip(*g)
        z[list(i)] = h[list(j)]
    assert np.isfinite(z).all()
    return torch.as_tensor(z, device="cuda")


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, ortho = definitions()
    rows = load(Q / "image_index.csv")
    roles = np.array([a["role"] for a in rows])
    results = []
    for tag in TAGS:
        seed = 20261214
        torch.manual_seed(seed)
        x = matrix(rows, tag)
        cs = np.load(Q / (tag + ".npy"))[:, 0]
        known = np.flatnonzero(roles == "wsa_neg")
        tau = np.mean(cs[known]) + 0.5 * cs[known].std(ddof=0)
        high = np.flatnonzero((roles == "wsa_pool") & (cs >= tau))
        n = min(len(high), len(known))
        assert len(known) == 1000 and n > 20
        rng = np.random.default_rng(seed)
        ix = np.r_[rng.choice(high, n, replace=False), rng.choice(known, n, replace=False)]
        assert set(roles[ix]) == {"wsa_pool", "wsa_neg"}
        xx = x[ix]
        y = (torch.arange(2 * n, device="cuda") < n).long()
        order = torch.randperm(2 * n, device="cuda")
        tr, hold = order[: int(1.8 * n)], order[int(1.8 * n) :]
        head = model(1024).cuda()
        opt = torch.optim.Adam(head.parameters(), lr=0.001)
        best = 1e10
        stale = 0
        for ep in range(1, 16):
            head.train()
            for b in tr[torch.randperm(len(tr), device="cuda")].split(32):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(head(xx[b]), y[b]) + ortho(head, 0.01)
                loss.backward()
                opt.step()
            head.eval()
            with torch.no_grad():
                cost = F.cross_entropy(head(xx[hold]), y[hold]).item()
            if cost < best:
                best = cost
                bestep = ep
                stale = 0
                state = copy.deepcopy(head.state_dict())
            else:
                stale += 1
            if stale >= 3:
                break
        head.load_state_dict(state)
        head.eval()
        with torch.no_grad():
            out = torch.cat([head(a)[:, 1].sigmoid() for a in x.split(1024)]).cpu().numpy()
        assert np.isfinite(out).all()
        folder = P / "new_wsa"
        folder.mkdir(exist_ok=True)
        torch.save(
            dict(
                weights={k: v.cpu() for k, v in state.items()},
                train_rows=ix[tr.cpu().numpy()].tolist(),
                internal_holdout_rows=ix[hold.cpu().numpy()].tolist(),
            ),
            folder / (tag + ".pt"),
        )
        np.save(Q / (tag + "_refit.npy"), out)
        results.append(
            dict(
                tag=tag,
                seed=seed,
                known=len(known),
                candidates=5000,
                cut=tau,
                pass_count=len(high),
                per_class=n,
                train=len(tr),
                holdout=len(hold),
                selected_epoch=bestep,
                stopped=ep,
                holdout_loss=best,
            )
        )
        print(results[-1], flush=True)
    dump(Q / "new_wsa.csv", results)


if __name__ == "__main__":
    main()
