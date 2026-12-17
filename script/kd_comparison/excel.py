"""One auditable Excel file for the original evaluations and the controlled runs."""

import json
from config import GROUPS, KD_OUTPUT_DIR, TASKS, dump, read
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo
import re

T = KD_OUTPUT_DIR / "tables"
M = json.loads((T / "verification.json").read_text())["Methods"]
macro = read(T / "macro.csv")
lookup = {(r["Task"], r["Group"], r["Method"], r["Protocol"], r["Metric"]): r for r in macro}


def summarize():
    for t in TASKS:
        for g in GROUPS:
            for m in M:
                row = dict(Task=t, Group=g, Method=m, Utility="Top-1" if t == "ImageNet" else "mR")
                for a, n in [
                    ("Utility", row["Utility"]),
                    ("CSA", "AUC"),
                    ("WSA", "AUC"),
                    ("CSA", "CalAcc"),
                    ("CSA", "TPR@1%FPR"),
                    ("WSA", "TPR@1%FPR"),
                    ("Utility", "KL"),
                    ("Utility", "Agree@1"),
                ]:
                    d = lookup[t, g, m, a, n]
                    head = "Utility" if n in ("mR", "Top-1") else (a + " " + n)
                    if head == "Utility":
                        head = "Score"
                    row[head] = d["Mean"]
                    row[head + " SD"] = d["SD"]
                yield row


def num(v):
    if not isinstance(v, str):
        return v
    if re.fullmatch(r"-?\d{1,10}", v):
        return int(v)
    if re.fullmatch(r"-?\d+(\.\d+)?(e[-+]?\d+)?", v):
        return float(v)
    return v


def sheet(name, title, details, rows, freeze=3):
    ws = b.create_sheet(name)
    n = len(rows[0])
    ws.sheet_view.showGridLines = False
    for j, txt in enumerate([title, details], 1):
        ws.merge_cells(start_row=j, start_column=1, end_row=j, end_column=n)
        c = ws.cell(j, 1, txt)
        c.font = Font(
            name="Microsoft YaHei",
            size=14 if j == 1 else 10,
            bold=j == 1,
            color="FFFFFF" if j == 1 else "184653",
        )
        c.fill = PatternFill("solid", fgColor="143450" if j == 1 else "E3F2F0")
        c.alignment = Alignment(vertical="center", indent=1)
        ws.row_dimensions[j].height = 31 if j == 1 else 26
    ws.append(list(rows[0]))
    ws.row_dimensions[3].height = 23
    for r in rows:
        ws.append([num(z) for z in r.values()])
    ws.freeze_panes = get_column_letter(freeze + 1) + "4"
    for i, key in enumerate(rows[0], 1):
        ws.column_dimensions[get_column_letter(i)].width = max(
            len(key) + 4,
            min(
                62,
                max(len(str(r[key])) + 2 for r in rows[:100] if key in r)
                if key
                in [
                    "Name",
                    "File",
                    "Log",
                    "Checkpoint",
                    "sha256",
                    "SHA",
                    "TeacherTag",
                    "Role",
                    "Notes",
                ]
                else (22 if key in ["Student", "Model", "Group", "Method", "Metric"] else 15),
            ),
        )
        if key in ["SHA", "sha256"]:
            ws.column_dimensions[get_column_letter(i)].width = 73
    for i, r in enumerate(ws.iter_rows(min_row=4), 4):
        for c in r:
            if isinstance(c.value, float):
                c.number_format = "0.00000"
            if name == "七组总览" and r[2].value == "Ours-head":
                c.font = Font(name="Calibri", bold=True, color="005358")
                c.fill = PatternFill("solid", fgColor="D8F1EA")
    tab = Table(
        displayName="KDTable" + str(len(b.sheetnames)),
        ref="A3:" + get_column_letter(n) + str(len(rows) + 3),
    )
    tab.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
    ws.add_table(tab)
    ws.sheet_view.zoomScale = 85


b = Workbook()
b.remove(b.active)
overview = list(summarize())
dump(T / "primary.csv", overview)
sheet(
    "七组总览",
    "01    冻结编码器后的七组对照     /     第 10 轮",
    "每个种子内先等权平均学生，再计算 5 次运行的均值与样本标准差。Score 为分类 Top-1 或双向检索 mR。教师为共享参照。",
    overview,
)
for i, (title, file, sub) in enumerate(
    [
        ("逐学生末轮", "final", "含分组均值和逐架构结果。Seed 列均为独立的新增投影层实验。"),
        (
            "配对差值",
            "paired_ours_minus_comparator",
            "本文适配版减去 Method 列的对照。种子逐一配对。正差值的含义取决于指标。",
        ),
        (
            "分类逐次",
            "ImageNet_runs",
            "ImageNet 留出集 20,942 张。教师在各学生和轮次间复用，不能重复计数。",
        ),
        (
            "检索逐次",
            "Flickr30k_runs",
            "Flickr30k 测试集 1,000 张图片和 5,000 个描述。mR 是双向 R@1、5、10 的等权均值。",
        ),
        (
            "攻击逐次",
            "attack_runs",
            "每次测试为 5,000 对 5,000。Cal 使用独立校准集选方向与阈值。MIAcc 使用固定 0.5。",
        ),
        (
            "划分核验",
            "splits",
            "各集合按 SHA-256 排重。Sub1 至 Sub5 为五个排除式子模型的训练图数。",
        ),
        (
            "原始日志",
            "logged_attacks",
            "固定权重日志，Last 仅为最后一次评估。SD 与新增种子间的标准差含义不同。",
        ),
        (
            "原权重复评",
            "metrics",
            "ImageNet 完整 50,000 张。Flickr30k 完整测试集。Image_SE 按图片计算，非训练波动。",
        ),
        (
            "权重来源",
            "checkpoints",
            "Group 为分析分组。历史教师以 TeacherTag 或原训练脚本为准。Compression 仅计视觉参数。",
        ),
    ],
    2,
):
    p = KD_OUTPUT_DIR / "original" if i >= 8 else T
    sheet(title, f"{i:02d}    " + title, sub, read(p / (file + ".csv")))
if (T / "literature.csv").exists():
    sheet(
        "文献背景",
        "11    原论文报告的效用",
        "数据集、训练方式与本次对照不同，仅用于了解原论文。",
        read(T / "literature.csv"),
        1,
    )
b.save(KD_OUTPUT_DIR / "KD_comparison.xlsx")
c = load_workbook(KD_OUTPUT_DIR / "KD_comparison.xlsx", read_only=True)
assert c["攻击逐次"].max_row == 7843 and c["七组总览"].max_row == 31
print("Workbook verified", c.sheetnames)
