"""Original CLIP weights and actual log summaries. No simulated baselines."""

import json
import numpy as np
import torch
from stats_kd import (
    FEATURES_DIR,
    KD_OUTPUT_DIR,
    FIG5_DIR,
    PROJECT_ROOT,
    STUDENTS,
    TASKS,
    dump,
    features,
    ident,
    means,
    sha,
    spec,
    utility,
)
import sys, re

sys.path.insert(0, str(FIG5_DIR))
from extract import parse_log, logpath, ATT, MET


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    archive = []
    meas = []
    mias = []
    pts = KD_OUTPUT_DIR / "original"
    pts.mkdir(exist_ok=True)
    for j, task in enumerate(TASKS):
        for g, k, arch, path in spec(task):
            id = ident(g, k)
            meta = json.loads((FEATURES_DIR / task / (id + ".json")).read_text())
            assert meta["sha"] == sha(PROJECT_ROOT / path)
            model = STUDENTS.get(k, g)
            job = str(meta["name"])
            src = re.search(r"t_model_(.+?)-s_model", job)
            info = dict(
                Task=task,
                Group=g,
                Model=model,
                Role="reference" if k == "ref" else "archived student",
            )
            log = logpath(j, path.stem)
            stats = parse_log(log)
            assert stats, log
            for att, (mu, last, (tp, tn, fp, fn)) in zip(ATT, stats):
                for m, (mean, sd, line), (val, _, lastline) in zip(MET, mu, last):
                    mias.append(
                        dict(
                            **info,
                            Attack=att,
                            Metric=m,
                            Mean=mean,
                            SD=sd,
                            HalfWidth_3SD=3 * float(sd),
                            Last=val,
                            Last_positive=tp + fn,
                            Last_negative=tn + fp,
                            Log=str(log.relative_to(PROJECT_ROOT)),
                            Line=line,
                            LastLine=lastline,
                            sha256=sha(log),
                        )
                    )
            x, t = features(task, g, k)
            if j:
                x = x[30014:]
                t = t[30014:]
                y = None
            else:
                y = torch.arange(len(x), device="cuda") // 50
            if k == "ref":
                ref = (x, t)
                params = meta["visual_params"]
            v = utility(task, x, t, y, ref)
            if k == "ref":
                v["KL"].zero_()
            fn = pts / (task + "_" + id + ".npz")
            np.savez_compressed(fn, **{m: z.cpu().numpy() for m, z in v.items()})
            archive.append(
                dict(
                    **info,
                    TeacherTag=src[1] if src else ("self" if k == "ref" else "unverified"),
                    VisualParams=meta["visual_params"],
                    Compression=params / meta["visual_params"],
                    N=len(x),
                    Captions=5000 if j else "",
                    Epoch=meta["epoch"],
                    Checkpoint=str(path),
                    Name=job,
                    SHA=meta["sha"],
                    Log=str(log.relative_to(PROJECT_ROOT)),
                )
            )
            for m, z in v.items():
                v1 = z.double().cpu().numpy()
                meas.append(
                    dict(
                        **info,
                        Metric=m,
                        Mean=float(v1.mean()),
                        Image_SE=float(v1.std(ddof=1) / np.sqrt(len(x))),
                        Images=len(x),
                        File=fn.name,
                    )
                )
            print(task, id, means(v))
    dump(pts / "checkpoints.csv", archive)
    dump(pts / "metrics.csv", meas)
    dump(pts / "logged_attacks.csv", mias)


if __name__ == "__main__":
    main()
