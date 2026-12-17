from pool import P, Q, load
from layout_low import A, F, L, M, MODELS_LIST, S, T, TASK, block, fetch, names, short
from openpyxl import Workbook, load_workbook
from openpyxl.utils import get_column_letter as letter
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from functools import lru_cache
import re

b = Workbook()
b.remove(b.active)
navy = "152F43"
teal = "096960"
pale = "E2EFF1"
pink = "FFBFBF"
blue = "BFC0FF"


@lru_cache(None)
def paint(color):
    return PatternFill("solid", fgColor=color)


@lru_cache(None)
def font(size, bold, fg):
    return Font(name="Calibri", size=size, b=True if bold else False, color=fg)


def sh(label, color=navy):
    w = b.create_sheet(label)
    w.sheet_view.showGridLines = False
    w.sheet_properties.tabColor = color
    w.sheet_view.zoomScale = 75
    w.page_setup.orientation = "landscape"
    w.page_setup.paperSize = w.PAPERSIZE_A3
    w.sheet_properties.pageSetUpPr.fitToPage = True
    w.page_setup.fitToWidth = 1
    w.page_setup.fitToHeight = 1
    return w


def band(w, r, i, j, s, bg=teal, fg="FFFFFF", sz=11, center=False):
    if j != i:
        w.merge_cells(start_row=r, start_column=i, end_row=r, end_column=j)
    c = w.cell(r, i, s)
    c.font = font(sz, True, fg)
    c.fill = paint(bg)
    c.alignment = Alignment(
        horizontal="center" if center else "left", vertical="center", indent=int(not center)
    )
    w.row_dimensions[r].height = sz + 12


def num(x):
    if re.fullmatch(r"-?\d{1,10}", x):
        return int(x)
    if re.fullmatch(r"-?\d+(\.\d+)?(e[-+]?\d+)?", x):
        return float(x)
    return x


def score(w, r, tab, prot, title):
    h, rows = block(tab, prot)
    n = (len(h) - 1) // 2
    band(w, r, 1, 15, title)
    band(w, r + 1, 2, 1 + n, "Cosine Similarity Attack", pale, navy, 12, True)
    band(w, r + 1, n + 2, 1 + 2 * n, "Weakly Supervised Attack", pale, navy, 12, True)
    for j, name in enumerate(h, 1):
        band(
            w,
            r + 2,
            j,
            j,
            name,
            "FFFFFF" if j == 1 else blue if name.startswith("AUC") or "10%" in name else pink,
            navy,
            10,
            True,
        )
    for k, row in enumerate(rows, r + 3):
        w.row_dimensions[k].height = 22
        for j, v in enumerate(row, 1):
            z = w.cell(k, j, num(v))
            z.alignment = Alignment(horizontal="left" if j == 1 else "center", vertical="center")
            z.font = font(11, j == 1, navy)
            z.number_format = "0.0000"
            z.border = Border(
                right=Side(style="double" if j == 1 else "thin", color=navy)
                if j in [1, 1 + n]
                else None,
                bottom=Side(style="thin", color=navy) if k in [r + 5, r + 6] else None,
            )


for t in T:
    w = sh("表" + t + " 扩展复评")
    for j in range(1, 16):
        w.column_dimensions[letter(j)].width = 30 if j == 1 else 20.5
    w.freeze_panes = "B3"
    band(
        w,
        1,
        1,
        15,
        "TABLE " + t + "    /    " + TASK[t] + " 权重     ·     RN101 教师和三个学生",
        navy,
        "FFFFFF",
        15,
    )
    band(
        w,
        2,
        1,
        15,
        "所有表中比率为 0–1 小数。CC3M 官方训练和验证标签用于代理预训练成员身份，不能证实每张图的真实训练历史。",
        pale,
        navy,
    )
    score(
        w,
        4,
        t,
        "Archive",
        "A    服务器日志核正值    /    末次评估为 1,014 + 1,014，保留原日志的重复抽样标准差",
    )
    score(
        w,
        12,
        t,
        M,
        "B    扩展复评    /    正负各 10,000，使用归档攻击权重。TPR 后附 2,000 次分层 bootstrap 标准差",
    )
    band(
        w,
        20,
        1,
        15,
        "C    对应 B 的实测计数及逐点 95% 区间    /    经验 ROC 不插值。全精度阈值、TN、FN 见“经验ROC”",
    )
    header = ["模型", "攻击", "AUC", "AUC下界", "AUC上界"]
    for a in names[:3]:
        header += ["TP@" + a + "%", "FP@" + a + "%", "TPR", "区间下界", "区间上界"]
    for i in range(16, 21):
        w.column_dimensions[letter(i)].width = 17
    for j, v in enumerate(header, 1):
        band(w, 21, j, j, v, pale if (j - 1) // 5 % 2 == 0 else "E1E5FB", navy, 10, True)
    row = 22
    for k in MODELS_LIST:
        for a in A:
            z = fetch(M, t, k, a)
            values = [short(k), a] + [float(z[x]) for x in ["AUC", "AUC_lo", "AUC_hi"]]
            for l in names[:3]:
                v = fetch(M, t, k, a, l)
                values += [int(v["TP"]), int(v["FP"])] + [
                    float(v[x]) for x in ["TPR", "TPRlo", "TPRhi"]
                ]
            for j, z in enumerate(values, 1):
                c = w.cell(row, j, z)
                c.font = font(11, j <= 2, navy)
                c.alignment = Alignment(horizontal="center", vertical="center")
                if isinstance(z, float):
                    c.number_format = "0.0000"
                if row % 2 == 0:
                    c.fill = paint("F2F6FA")
            w.row_dimensions[row].height = 21
            row += 1
    band(
        w,
        31,
        1,
        15,
        "阈值独立校准后，实际 FPR 可能高于目标。请结合“独立校准”的实测 FPR、单侧上限与双侧区间。",
        pale,
        teal,
    )
    w.print_area = "A1:T31"
neg_count = int(fetch(S, "III", "ref", "CSA")["N_nonmember"])
for mode, tag, details in [
    (
        S,
        "仅两份指定清单",
        f"按官方方向取 50,000 个候选成员和 {neg_count:,} 个候选非成员。0.01% FPR 最多允许 0 个 FP。",
    ),
    (
        L,
        "本地文件名方向",
        f"仅用于敏感性分析。CSV 作为正类、TSV 为负类，与官方划分相反。{neg_count:,} + 50,000。",
    ),
    (F, "另训WSA", "正负各 10,000。重训攻击器使用独立训练池。CSA 与主表相同。"),
    ("Print", "原稿数字", "12.13 手稿第 11 页。逐项更正和准确日志请看原稿核查。"),
]:
    w = sh(tag, teal)
    for j in range(1, 16):
        w.column_dimensions[letter(j)].width = 30 if j == 1 else 22
    w.freeze_panes = "B4"
    band(w, 1, 1, 15, tag + "    /    " + details, navy, "FFFFFF", 13)
    band(
        w,
        2,
        1,
        15,
        "bAcc 为平衡准确率。全精度 accuracy 另存于“攻击汇总”。原稿以外的 ± 代表重新抽样得到的 SD。",
        pale,
        navy,
    )
    for i, t in enumerate(T):
        score(w, 4 + 9 * i, t, mode, "表 " + t + "    /    " + TASK[t])


def sheet(name, file, note, freeze):
    w = sh(name, "467291")
    items = load(file)
    keys = list(items[0])
    band(w, 1, 1, min(len(keys), 16), name + "     /     " + note, navy, "FFFFFF", 11)
    for j, key in enumerate(keys, 1):
        band(w, 2, j, j, key, teal, "FFFFFF", 10, True)
        w.column_dimensions[letter(j)].width = max(
            len(key) + 4,
            45
            if key
            in [
                "log",
                "CI",
                "source",
                "alternative_log",
                "metric_line",
                "issue",
                "FP_source",
                "notes",
                "status",
            ]
            else 22
            if key in ["protocol", "model", "attack", "defense"]
            else 17,
        )
    w.freeze_panes = letter(freeze + 1) + "3"
    w.auto_filter.ref = "A2:" + letter(len(keys)) + str(2 + len(items))
    w.page_setup.fitToHeight = 0
    w.print_title_rows = "1:2"
    for i, r in enumerate(items, 3):
        for j, v in enumerate(r.values(), 1):
            c = w.cell(i, j, num(v))
            c.font = font(10, False, navy)
            if isinstance(c.value, float):
                c.number_format = "0.00000000"
            if i % 2 == 0:
                c.fill = paint("F1F6F8")


for n, f, desc, k in [
    (
        "经验ROC",
        "empirical",
        "Two_files 对应第 11 页，Official 为扩展复评。cap 为上限，FP 为实际计数。TPRlo / hi 为重选阈值的 bootstrap 区间。",
        4,
    ),
    (
        "独立校准",
        "calibrated",
        "固定阈值测试的 CP 区间。FPRupper95 为单侧 95% 上限。目标与实际 FPR 分列。",
        4,
    ),
    (
        "攻击汇总",
        "summary",
        "MIAcc_bal 为平衡准确率，accuracy 为普通准确率。AUC 与 MIAcc 的两侧区间来自分层重抽样。",
        4,
    ),
    (
        "Kit格式百分数",
        "Low_FPR_Reporting_Template_filled",
        "按附件模板。含 percent 的字段均为百分数，其余比率为小数。",
        3,
    ),
    (
        "新抽样1014",
        "matched_1014",
        "按历史末次的样本数另抽五次，仅用于样本量比较。不是历史运行。",
        4,
    ),
    ("新抽样汇总", "matched_summary", "五次抽样，标准差分母 5。", 4),
    ("重训设置", "new_wsa", "每个模型独立选伪成员和训练攻击器。", 1),
    ("编码敏感性", "encoding_check", "独立控制。原文件长边和 JPEG 表的可分性仅描述来源差异。", 1),
]:
    if (Q / (f + ".csv")).is_file():
        sheet(n, Q / (f + ".csv"), desc, k)
for n, f, desc in [
    ("历史汇总", "summary", "末次样本量不代表所有历史抽样都有存档。"),
    ("原稿核查", "field_check", "共 128 个数值，与日志逐项比较。"),
    ("更正清单", "differences", "17 个数值差异，含原 PDF 位置。"),
    ("历史末次界限", "last_counts", "FP_cap 是预算。旧的低 FPR TPR 不可唯一反推，空白不代表零。"),
    ("历史末次评估", "last_evaluation", "混淆矩阵对应普通 0.5 阈值，不能当作低 FPR 计数。"),
]:
    sheet(n, P / "archive" / (f + ".csv"), desc, 3)
b.move_sheet("仅两份指定清单", offset=-2)
b.active = 0
b.save(P / "Tables_III_IV.xlsx")
book = load_workbook(P / "Tables_III_IV.xlsx", read_only=True)
assert book["经验ROC"].max_row == 282 and book["独立校准"].max_row == 282
print(book.sheetnames)
