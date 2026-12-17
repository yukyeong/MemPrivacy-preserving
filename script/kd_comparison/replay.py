"""Verify epoch-10 utility, both attacks and fixed-checkpoint provenance from saved heads."""

import json
import numpy as np
import torch
from stats_kd import (
    GROUPS,
    METHODS,
    KD_OUTPUT_DIR,
    SEEDS,
    STUDENTS,
    TASKS,
    dump,
    features,
    means,
    short,
    utility,
)
from transfer import project, official, split, PAIRED_DIR
import transfer


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    transfer.tiny, transfer.ours, transfer.Attack = official()
    trace = []
    for task in TASKS:
        for g in GROUPS:
            tx, t = features(task, g, "ref")
            im = task == "ImageNet"
            utext = t if im else t[30014:]
            atttext = t[torch.arange(50000, device="cuda") // 50] if im else t[:29000]
            for k in GROUPS[g]:
                x, _ = features(task, g, k)
                for seed in SEEDS:
                    p, r, n, aux, v, exc = split(task, seed)
                    d = PAIRED_DIR / task / short(g) / str(seed)
                    data = {
                        a["Method"]: a
                        for a in json.loads((d / (k + ".json")).read_text())
                        if a["Epoch"] == 10
                    }
                    params = torch.load(
                        d / (k + "_heads.pt"), map_location="cuda", weights_only=True
                    )
                    assert len(params) == 8 and all(w.shape == (512, 512) for w in params.values())
                    teacher = project(tx, params["teacher"])
                    with np.load(d / (k + "_scores.npz")) as f:
                        for method in METHODS:
                            z = teacher if method == "Teacher" else project(x, params[method])
                            row = data[method]
                            u = means(
                                utility(
                                    task, z[v], utext, v // 50 if im else None, (teacher[v], utext)
                                )
                            )
                            rows, scores = transfer.audit(z, atttext, p, n, aux, seed)
                            err = max(abs(u[m] - row["utility"][m]) for m in u)
                            aerr = float(np.max(np.abs(scores - f[method + "_10"])))
                            assert err < 1e-6 and aerr < 1e-6, (task, g, k, seed, method, err, aerr)
                            trace.append(
                                dict(
                                    Task=task,
                                    Group=g,
                                    Student=STUDENTS[k],
                                    Seed=seed,
                                    Method=method,
                                    UtilityMaxDiff=err,
                                    AttackMaxDiff=aerr,
                                )
                            )
    assert len(trace) == 560
    dump(KD_OUTPUT_DIR / "tables/replay_audit.csv", trace)
    print(
        "Replayed",
        len(trace),
        max(r["UtilityMaxDiff"] for r in trace),
        max(r["AttackMaxDiff"] for r in trace),
    )


if __name__ == "__main__":
    main()
