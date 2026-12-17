"""Recheck manuscript Tables II–IV against archived metrics. No score replay."""

import argparse
import csv
import json
import re
import subprocess
import sys
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT = PROJECT_ROOT / "experiments/inverted_mia_audit"
ORIG = PROJECT_ROOT / "experiments/kd_comparison/original"
RN = PROJECT_ROOT / "experiments/rn101_low_fpr"
II = PROJECT_ROOT / "experiments/reviewer_revision/tableII_fig5"
VIT = "ViT-B-16"
RES = "RN101"
STUDENTS = ("EfficientNet-B0", "MobileNetV3", "MobileViT-S", "ViT-T-16", "ResNet18")
TABLE = {
    ("ImageNet", VIT): "II(a)",
    ("Flickr30k", VIT): "II(b)",
    ("ImageNet", RES): "III",
    ("Flickr30k", RES): "IV",
}
sys.dont_write_bytecode = True
sys.path.insert(0, str(PROJECT_ROOT))
from script.rn101_low_fpr import archive as arc


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def complement(fields):
    # Complement hard decisions, not a new >= threshold on a reflected score.
    accuracy, auc = (Decimal(fields[k]) for k in ("MIAcc", "AUC"))
    return dict(
        InvMIAcc=f"{1 - accuracy:.4f}",
        InvAUC=f"{1 - auc:.4f}",
        AccStar=f"{max(accuracy, 1 - accuracy):.4f}",
        AUCStar=f"{max(auc, 1 - auc):.4f}",
    )


@lru_cache(None)
def logged(path, attack):
    summary, last, matrices = arc.parse(PROJECT_ROOT / path)
    a = summary[attack]
    data = {k: a[k][0] for k in ("MIAcc", "AUC", "MIAcc_SD", "AUC_SD")}
    data.update(complement(data))
    data.update({k: a[k][0] for k in arc.PRINTED[2:]})
    data.update(InvMIAcc_SD=data["MIAcc_SD"], InvAUC_SD=data["AUC_SD"])
    line, tp, tn, fp, fn = matrices[attack]
    n = tp + tn + fp + fn
    assert tp + fn == tn + fp == 1014
    assert f"{(tp + tn) / n:.4f}" == last[attack]["MIAcc"][0]
    assert (
        f"{(fp + fn) / n:.4f}" == complement({k: v[0] for k, v in last[attack].items()})["InvMIAcc"]
    )
    return dict(
        **data,
        Log=path,
        FirstLine=a["MIAcc"][1],
        LastLine=a["TPR10"][1],
        LogSHA256=arc.sha(PROJECT_ROOT / path),
        LastDecisionLine=line,
        NMemberLast=tp + fn,
        NNonmemberLast=tn + fp,
        TP_Last=tp,
        TN_Last=tn,
        FP_Last=fp,
        FN_Last=fn,
        MIAcc_Last=last[attack]["MIAcc"][0],
        AUC_Last=last[attack]["AUC"][0],
    )


def history():
    original = read(ORIG / "logged_attacks.csv")
    checkpoints = read(ORIG / "checkpoints.csv")
    assert len(original) == 200 and len(checkpoints) == 20
    for old in original:
        raw = logged(old["Log"], old["Attack"])
        k = old["Metric"].replace("@", "").replace("%FPR", "")
        assert raw[k] == old["Mean"] and raw[k + "_SD"] == old["SD"]
        assert raw["LogSHA256"] == old["sha256"]
    meta = {
        m["target"]: m
        for m in (
            json.loads(p.read_text())
            for p in (PROJECT_ROOT / "experiments/adaptive_mia_audit/native_cache").glob(
                "*_*_*.json"
            )
        )
    }
    (ep16,) = [
        d
        for d in json.loads((RN / "models.json").read_text())
        if d["table"] == "III" and d["key"] == "ref"
    ]
    assert ep16["tensors_equal_to_ep32"] == ep16["n_tensors"] == 795
    keep, extra = [], []
    for c in checkpoints:
        task, group, model = c["Task"], c["Group"], c["Model"]
        tab = TABLE[task, group]
        base = meta[c["Checkpoint"]]
        assert base["target_sha256"] == c["SHA"]
        teacher_alt = tab == "III" and model == RES
        for d in [ep16, base] if teacher_alt else [base]:
            alternate = teacher_alt and d is base
            log = (
                c["Log"]
                if d is base
                else str(arc.filepath("III", arc.MODELS["III"]["ref"]).relative_to(PROJECT_ROOT))
            )
            stem = Path(d["target"]).stem
            assert stem in log and stem in d["wsa"] and d["hyper_lambda"] == 0.5
            ep = re.search(r"ep(\d+)$", stem)
            version = ep[0] if ep else "kd_ep" + str(c["Epoch"])
            in_pdf = not alternate and not (tab == "II(a)" and model in STUDENTS[3:])
            for attack in arc.AT:
                item = dict(
                    Task=task,
                    Group=group,
                    Model=model,
                    Attack=attack,
                    Role=c["Role"],
                    Table=tab if in_pdf else "",
                    Version=version,
                    **logged(log, attack),
                    Checkpoint=d["target"],
                    CheckpointSHA256=d["target_sha256"],
                    TeacherTag=c["TeacherTag"],
                    WSACheckpoint=d["wsa"],
                    WSASHA256=d["wsa_sha256"],
                    HyperLambda=d["hyper_lambda"],
                )
                (extra if alternate else keep).append(item)
    assert len(keep) == 40 and len(extra) == 2
    assert len({(z["Task"], z["Group"], z["Model"], z["Attack"]) for z in keep}) == 40
    return keep, extra


def printed_rows(pdf):
    src = {
        (r["panel"], r["role"], r["model"].replace("RN18", "ResNet18")): r
        for r in read(II / "TableII_sources.csv")
    }
    page = subprocess.check_output(
        ["pdftotext", "-raw", "-f", "10", "-l", "10", str(pdf), "-"], text=True
    )
    lines = [s for s in page.splitlines() if len(re.findall(r"0\.\d+", s)) == 16]
    assert len(lines) == 28
    for panel, task, students, rows in [
        ("a", "ImageNet", STUDENTS[:3], lines[:11]),
        ("b", "Flickr30k", STUDENTS, lines[11:]),
    ]:
        spec = [("Protected", n) for n in students]
        spec.extend([("Pretrained reference", VIT), ("Task reference", VIT)])
        spec.extend(
            (role, name) for role in ("Baseline", "Distilled baseline") for name in students
        )
        for j, ((role, name), text) in enumerate(zip(spec, rows), 1):
            s = src[panel, "Baseline" if role == "Distilled baseline" else role, name]
            log = "results/mia_results/" + s["log"]
            assert arc.sha(PROJECT_ROOT / log) == s["source_sha256"]
            vals = re.findall(r"0\.\d+", text)
            label = text.split(vals[0])[0].strip()
            norm = lambda t: re.sub("[^a-z0-9]", "", t.lower()).replace("resnet18", "rn18")
            assert norm(name) in norm(label)
            assert ("→" in label) == (role in ("Protected", "Distilled baseline"))
            for idx, attack in enumerate(arc.AT):
                fields = dict(zip(arc.PRINTED, vals[8 * idx : 8 * idx + 8]))
                utility = panel == "a" and role not in ("Protected", "Distilled baseline")
                yield compare(task, VIT, name, role, j, label, attack, fields, log, utility)
    cells = arc.table_cells(pdf)
    for tab, task in [("III", "ImageNet"), ("IV", "Flickr30k")]:
        for j, (key, model) in enumerate(zip(arc.LABELS, (*STUDENTS[:3], RES)), 1):
            log = str(arc.filepath(tab, arc.MODELS[tab][key]).relative_to(PROJECT_ROOT))
            for attack in arc.AT:
                _, entries = cells[tab, key, attack]
                fields = {k: v[1] for k, v in entries.items()}
                role = "Task reference" if key == "ref" else "Protected"
                yield compare(
                    task, RES, model, role, j, arc.LABELS[key], attack, fields, log, False
                )


def compare(task, group, model, role, j, label, attack, fields, log, utility):
    source = logged(log, attack)
    keys = list(fields)[:2] if utility else list(fields)
    diff = [k for k in keys if Decimal(fields[k]) != Decimal(source[k])]
    numeric = {
        ("Top" + k[3:] if utility and k.startswith("TPR") else k): v for k, v in fields.items()
    }
    row = dict(
        Table=TABLE[task, group],
        Page=10 if group == VIT else 11,
        Row=j,
        Role=role,
        Task=task,
        Group=group,
        Model=model,
        Attack=attack,
        PrintedLabel=label,
        PrintedHeader="Top-K" if TABLE[task, group] == "II(a)" else "TPR",
        ValueType="Top-K utility" if utility else "TPR at fixed FPR",
        MIAcc=fields["MIAcc"],
        AUC=fields["AUC"],
        **complement(fields),
    )
    for prefix in ("TPR", "Top"):
        for k in arc.PRINTED[2:]:
            col = prefix + k[3:]
            row[col] = numeric.get(col, "")
    row.update(FieldsChecked=len(keys), Differences=len(diff), Mismatch="|".join(diff))
    row.update(
        {
            "Log" + k: source[k]
            for k in (
                *arc.PRINTED,
                "MIAcc_SD",
                "AUC_SD",
                "InvMIAcc",
                "InvAUC",
                "AccStar",
                "AUCStar",
            )
        }
    )
    return dict(
        **row,
        Log=log,
        FirstLine=source["FirstLine"],
        LastLine=source["LastLine"],
        LogSHA256=source["LogSHA256"],
    )


def verify(keep, printed):
    assert len(printed) == 72
    index = {
        (r["Table"], r["Model"], r["Attack"]): r
        for r in printed
        if r["Role"] in ("Task reference", "Protected")
    }
    assert len(index) == 36
    for z in keep:
        if z["Table"]:
            p = index[z["Table"], z["Model"], z["Attack"]]
            assert z["LogSHA256"] == p["LogSHA256"]
            assert all(z[k] == p["Log" + k] for k in arc.PRINTED)
    diffs = [
        dict(
            Table=r["Table"],
            Role=r["Role"],
            Model=r["Model"],
            Attack=r["Attack"],
            Field=k,
            Printed=r[k],
            Logged=r["Log" + k],
            Log=r["Log"],
            Line=r["FirstLine"] + arc.FIELDS.index(k.removesuffix("_SD")),
        )
        for r in printed
        for k in r["Mismatch"].split("|")
        if k
    ]
    assert len(diffs) == 19 and sum(r["FieldsChecked"] for r in printed) == 516
    assert sum(r["Field"] in ("MIAcc", "AUC") for r in diffs) == 5
    assert logged.cache_info().currsize == 62
    for r in printed:
        if r["Table"] == "IV" and r["Model"] == "MobileNetV3":
            vi = index["II(b)", r["Model"], r["Attack"]]
            assert all(vi[k] == r[k] for k in arc.PRINTED)
    return diffs


def notes(keep, printed, digest):
    students = [p for p in keep if p["Model"] != p["Group"]]
    comparisons = []
    for row in printed:
        if row["Role"] != "Protected" or row["Group"] != VIT:
            continue
        (base,) = [
            p
            for p in printed
            if p["Role"] == "Distilled baseline"
            and all(row[k] == p[k] for k in ("Task", "Model", "Attack"))
        ]
        comparisons.append(
            dict(
                Table=row["Table"],
                Model=row["Model"],
                Attack=row["Attack"],
                ProtectedAUCStar=row["LogAUCStar"],
                BaselineAUCStar=base["LogAUCStar"],
                DeltaAUCStar=f"{Decimal(row['LogAUCStar']) - Decimal(base['LogAUCStar']):.4f}",
            )
        )
    write(OUT / "history/printed_baseline_comparison.csv", comparisons)
    totals = []
    for a in arc.AT:
        sub = [s for s in students if s["Attack"] == a]
        comp = [s for s in comparisons if s["Attack"] == a]
        better = sum(float(x["DeltaAUCStar"]) < 0 for x in comp)
        totals.append(
            f"| {a} | {sum(float(z['AUC']) < 0.5 for z in sub)}/16 | "
            f"{min(z['AUCStar'] for z in sub)}–{max(z['AUCStar'] for z in sub)} | "
            f"{better}/{len(comp)} |"
        )
    return f"""# 表 II–IV 历史攻击与方向复核

依据 12.13 版手稿第 10–11 页和服务器原始日志。PDF SHA-256 为 `{digest}`。

## 读表

- `history.csv` 按两任务、两教师共 20 条模型记录各列 CSA 与 WSA，含 36 行原表教师及保护学生和 4 行额外记录。额外记录是 ImageNet 下 ViT-T-16 和 ResNet18，各两种攻击。数值来自日志的均值及标准差段。文件名标识模型版本，Group 沿用原表分组。TeacherTag 保留训练记录的标签，部分标签与原表归组不一致或未能核实，不能据此认定每一行的训练教师。
- `printed.csv` 保存全部 72 行原稿攻击记录，含预训练参考和基线。无 Log 前缀的 MIAcc、AUC 是印刷值，反转及星号值由印刷值机械推导，保留错抄供审计。论文修订应使用 LogMIAcc、LogAUC、LogInvMIAcc、LogInvAUC、LogAccStar、LogAUCStar。表 II 的 Baseline 和 Distilled baseline 同架构引用同一份攻击日志，不能视为两次独立实验。原稿有 60 个 Top-K 效用字段未纳入攻击核查。
- `../history/printed_differences.csv` 列出 516 个可核查数字中的 19 处差异，含 5 处 MIAcc 或 AUC。原始日志路径、行号和 SHA-256 可用于复查。31 份唯一日志的 62 条末次混淆矩阵均能复算末次 MIAcc，每条含 1,014 个标为成员和 1,014 个标为非成员的样本。末次记录不能代表所有独立样本，矩阵也不对应低 FPR 阈值。

## 指标含义与限制

项目 `CLIP-MIA/main.py` 第 1296–1356 行对两个集合进行平衡重抽样。CSA 传入余弦分数，WSA 传入第二个输出的 sigmoid 分数。`script/eval/mia_eval.py` 第 75–89 行以分数 ≥ 0.5 判为成员，使用 accuracy_score 和 roc_auc_score。原文第 10 页的伪成员选择权重为 0.46，归档 WSA 的 hyper_lambda 为 0.5。此训练超参数与评估时的硬判定阈值作用不同，需按实际版本说明。

- InvMIAcc = 1 − MIAcc 对每次固定二元预测取反，即分数严格小于 0.5 判为成员。InvAUC = 1 − AUC 对连续分数取负，平分记半。两者在四位日志精度下计算，各自标准差不变。没有重新选择阈值。
- AccStar 和 AUCStar 分别对原方向均值与反向均值取大值。二者可选择不同方向，仅描述事后可分性，不能当成独立校准后的攻击成绩，也没有先对每次重抽样取最大值。SD 为原日志重复抽样的总体标准差，不能解释为独立训练波动或 95% 置信区间。
- TPR1、TPR5、TPR10 只保留原方向在 1%、5%、10% FPR 下的日志值。反转 TPR 需要样本分数重新构造 ROC，不能对同一 FPR 下的 TPR 直接取补。Task 对应原表任务标签，无法由归档汇总核验逐样本训练身份。

## 版本与勘误

- 表 II 全部 112 个 MIAcc 或 AUC 与原日志一致。II(a) 保护学生和蒸馏基线的 Top-1/5/10 栏匹配攻击 TPR@1/5/10% FPR，须与其余各行分类效用分列。两处 CSA 的 5% TPR 标准差需更正，保护 MobileViT-S 从 0.0010 改为 0.0013，蒸馏基线 EfficientNet-B0 从 0.004 改为 0.0049。
- 表 III RN101 用 ep16 对应日志，CSA 的 MIAcc/AUC 为 0.5051/0.6196，WSA 为 0.9577/0.9924。`../history/ep32.csv` 另存 ep32 对应日志，分别为 0.5020/0.6290 和 0.9566/0.9933。两份目标权重的 795 个张量全部一致，攻击器文件及评估日志不同，结果不合并。表 III 的 WSA 首个 ToP 栏应改为 TPR。
- 表 III MobileNetV3 的 CSA AUC 印成 0.0144，与 5% TPR 重复。实际 0.4014，反向为 0.5986。表 IV MobileNetV3 的 16 个数字与 II(b) 同一架构完全相同。改用 RN101 日志后 CSA 的 MIAcc/AUC 为 0.5000/0.3858，WSA 为 0.5312/0.5464。

## 可支持的论文结论

| 攻击 | 16 个学生原方向 AUC < 0.5 | 方向校正 AUC 范围 | 表 II 中校正 AUC 低于同架构基线的学生 |
|---|---:|---:|---:|
{chr(10).join(totals)}

表 II 共 8 个任务与学生组合，逐项见 `../history/printed_baseline_comparison.csv`。例如 II(a) EfficientNet-B0 的 CSA AUC 从 0.2090 反向后达到 0.7910，高于基线的 0.5923。II(b) ResNet18 的 WSA AUC 从基线的 0.9879 降至 0.4984，方向校正后仍为 0.5016，同一学生的 CSA 校正 AUC 却为 0.7637。表 III EfficientNet-B0 的 WSA AUC 达 0.9781。原稿可据此强调特定模型与攻击下的风险下降，不能仅凭低于 0.5 断言隐私改善，也不能将此对照描述成配对显著性检验。
"""


def main(pdf):
    digest = arc.sha(pdf)
    assert digest == json.loads((RN / "archive/verification.json").read_text())["sha256"]
    keep, extra = history()
    printed = list(printed_rows(pdf))
    differences = verify(keep, printed)
    write(OUT / "tables/history.csv", keep)
    write(OUT / "tables/printed.csv", printed)
    write(OUT / "history/ep32.csv", extra)
    write(OUT / "history/printed_differences.csv", differences)
    (OUT / "tables/history_notes.md").write_text(notes(keep, printed, digest), encoding="utf-8")
    print("history", len(keep), "printed", len(printed), "discrepancies", len(differences))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=arc.PDF)
    main(parser.parse_args().pdf)
