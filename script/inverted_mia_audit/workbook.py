"""Build and independently read back the Chinese inversion workbook."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import csv
import hashlib
import io
import math
import re
import statistics
import unicodedata

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.utils import get_column_letter as letter
from openpyxl.worksheet.hyperlink import Hyperlink
from openpyxl.worksheet.page import PageMargins

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments/inverted_mia_audit"
OUTPUT = OUTPUT_DIR / "Inverted_MIA.xlsx"
NAVY, BLUE, TEAL, PLUM, RUST = "162F49", "27567E", "096A67", "62446F", "924724"
INK, LIGHT, PALE, W = "19374C", "F1F6FA", "E2F1F1", "FFFFFF"
FMT = "0.00000"
DELTA = "+0.000000;-0.000000;0.000000"
F4 = "0.0000"
INT = "#,##0"
ARM = {"T": "T 教师", "U": "U 普通蒸馏", "D": "D 保护投影", "Native": "原权重"}
MODE = {"Original": "原向", "Inverted": "反转", "Calibrated": "独立校准"}
ROWS = {}
FILES = {}
HASH = {}
CHECK = {}
DESCR = {
    "history": "40 行匹配日志和固定反转。末次混淆矩阵来自常规阈值，不能充当低误报点计数。",
    "printed": "12.13 手稿原值及其推导。论文更正请使用 Log 前缀列，分清 Top-K 与攻击 TPR。",
    "ep32": "ImageNet 的 RN101 教师 ep32 历史结果。与表 III 的 ep16 记录分别保留。",
    "printed_differences": "19 个差异字段及原日志行号。表 IV 的 MobileNetV3 原稿数值与 ViT 组一致。",
    "printed_baseline_comparison": "同架构学生的事后 AUC★ 差值，按历史匹配日志计算。仅作描述性对照。",
    "native_runs": "CC3M 代理。含固定判定混淆矩阵和五个 FPR 预算的阈值、TP、FP 及实际 FPR。",
    "native_summary": "原权重的代理检查。N 为 2,000 次分层重抽样，Lo 和 Hi 为 95% 分位数区间。",
    "native_diagnostics": "CC3M 代理方向、阈值与同分样本。Star 和峰值使用测试标签，仅作诊断。",
    "alt_teacher_runs": "CC3M 代理的 RN101 ep32 复核，原向、反转和校准各列一行。主表采用 ep16。",
    "alt_teacher_diagnostics": "CC3M 代理的 RN101 ep32 方向诊断。与主表分开，防止重复计入教师。",
    "paired_runs": "五个配对种子。每行含固定阈值混淆矩阵与五个误报预算下的独立 ROC 计数。",
    "paired_summary": "受控投影。N 为 5 个种子，Lo 和 Hi 为均值减、加一个样本标准差。",
    "paired_diagnostics": "受控实验逐种子的方向和阈值。Star 列用测试标签，Cal 列按独立校准规则。",
    "defense_by_group": "每种子先对架构等权平均，再算 D−U。Lo、Hi 是五个配对差值的 95% t 区间。",
    "defense_by_model": "每个架构的 U、D 均值和差值。Seed 列记录该种子下 D 减 U 的结果。",
    "c2st": "输入可分性诊断。含逐折结果、置换检验与两种长边规则。检验使用真实分组标签。",
    "native_utility": "原权重效用。ImageNet 的 RN101 引用 ep32，与 ep16 的 795 个目标张量相同。",
    "utility_ImageNet": "受控投影分类效用。Top-K 等以比例给出，后缀 sd 为五个种子的标准差。",
    "utility_Flickr30k": "受控投影检索效用。I2T 为图查文，T2I 为文查图，mR 为六项召回率均值。",
    "utility_runs": "按任务和种子保存投影效用。空白表示该行不适用或源表留空。",
    "provenance": "分数、样本顺序、权重和校验摘要。SHA 字段为完整十六进制文本。",
}


def parse(s):
    if s == "":
        return None
    if re.fullmatch(r"[+-]?\d+", s) and len(s) <= 15:
        return int(s)
    if len(s) <= 32 and re.fullmatch(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", s):
        v = float(s)
        if math.isfinite(v):
            return v
    return s


def inputs():
    for sub in ("tables", "history"):
        for path in sorted((OUTPUT_DIR / sub).glob("*.csv")):
            key = path.stem
            assert key not in FILES and len(key) <= 31
            data = path.read_bytes()
            HASH[key] = hashlib.sha256(data).hexdigest()
            FILES[key] = path
            table = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
            assert table and all(None not in row for row in table)
            ROWS[key] = [{k: parse(v) for k, v in row.items()} for row in table]
            DESCR.setdefault(key, "附加结果，保留 CSV 的字段与原有行序。")


@lru_cache(None)
def style(bg, fg=INK, size=10, bold=False, align="left", wrap=False, link=False):
    return (
        Font(
            name="Microsoft YaHei",
            size=size,
            bold=bold,
            color=fg,
            underline="single" if link else None,
        ),
        PatternFill("solid", fgColor=bg),
        Alignment(horizontal=align, vertical="center", wrap_text=wrap, indent=int(align == "left")),
    )


def put(
    ws, i, j, v, bg=W, fg=INK, size=10, bold=False, align="left", wrap=False, target=None, fmt=None
):
    c = ws.cell(i, j)
    c.value = v
    if isinstance(v, str):
        c.data_type = "s"
    c.font, c.fill, c.alignment = style(bg, fg, size, bold, align, wrap, bool(target))
    if fmt:
        c.number_format = fmt
    if target:
        c.hyperlink = Hyperlink(ref=c.coordinate, location=f"'{target}'!A1", display=str(v))
    return c


def span(ws, r, j, k, v, *style_args, **kw):
    if k > j:
        ws.merge_cells(start_row=r, start_column=j, end_row=r, end_column=k)
    put(ws, r, j, v, *style_args, **kw)


def sheet(wb, name, widths, color=TEAL, zoom=85):
    ws = wb.create_sheet(name)
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = zoom
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.sheet_properties.tabColor = color
    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_A3
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.page_margins = PageMargins(
        left=0.25, right=0.25, top=0.4, bottom=0.45, header=0.15, footer=0.2
    )
    ws.oddFooter.left.text = "CLIP    /    Membership inference    •    " + name
    ws.oddFooter.right.text = "&P  /  &N"
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[letter(j)].width = w
    return ws


def table(
    wb,
    name,
    title,
    note,
    cols,
    widths,
    data,
    freeze=4,
    color=TEAL,
    formats=None,
    sections=(),
    height=21,
    raw=False,
):
    assert len(cols) == len(widths) and all(len(a) == len(cols) for a in data), name
    ws = sheet(wb, name, widths, color, 80 if raw else 85)
    n = len(cols)
    last = next((i for i in range(2, n + 1) if sum(widths[:i]) >= 146), n)
    span(ws, 1, 1, last, title, NAVY, W, 15, True)
    put(ws, 2, 1, "返回导读", LIGHT, BLUE, 10, True, target="导读")
    put(ws, 2, 2, "附表索引", LIGHT, BLUE, 10, True, target="附表索引")
    span(ws, 2, 3, last, note, LIGHT, INK, 10, False, wrap=True)
    for row, h in enumerate([36, 40, 22, 33], 1):
        ws.row_dimensions[row].height = h
    if not sections:
        sections = [(1, last, f"{name}.csv     /     {len(data):,} 行     ·     {n} 列", color)]
    for j, k, t, bg in sections:
        span(ws, 3, j, k, t, bg, W, 10, True, align="center")
    for j, t in enumerate(cols, 1):
        put(ws, 4, j, t, BLUE, W, 10, True, "center", True)
    fmts = formats or {}
    for i, row in enumerate(data, 5):
        ws.row_dimensions[i].height = height
        for j, v in enumerate(row, 1):
            isnum = isinstance(v, (int, float))
            bg = W if i % 2 else LIGHT
            fg = INK
            bold = False
            if not raw:
                if cols[j - 1] in ("Acc★", "AUC★", "基线 AUC★", "保护 AUC★"):
                    bg = "F3ECF6"
                if v == "独立校准" or (
                    name in ("受控配对", "原权重代理") and row[5] == "独立校准" and j in (7, 9, 11)
                ):
                    fg, bg, bold = TEAL, "E2F3EF", True
                if v == "反转":
                    fg, bold = PLUM, True
                if cols[j - 1] in ("Δ AUC★", "差值 D−U"):
                    fg, bg, bold = (RUST, "FCEEE4", True) if v > 0 else (TEAL, "E5F4EE", True)
                if cols[j - 1] == "核查" and v == "有更正":
                    fg, bg, bold = RUST, "FCEEE4", True
            if raw and "SHA" in cols[j - 1]:
                fg = "536878"
            longtext = isinstance(v, str) and len(v) > 45
            put(
                ws,
                i,
                j,
                v,
                bg,
                fg,
                9 if longtext or raw else 10,
                bold,
                "right" if isnum else ("left" if longtext or j <= 3 else "center"),
                wrap=longtext and len(v) > widths[j - 1] - 2,
                fmt=fmts.get(j, FMT if isinstance(v, float) else "0") if isnum else None,
            )
    ws.freeze_panes = letter(freeze + 1) + "5"
    ws.auto_filter.ref = f"A4:{letter(n)}{len(data) + 4}"
    ws.print_title_rows = "1:4"
    ws.print_options.horizontalCentered = True
    if raw:
        ws.page_setup.fitToWidth = max(1, math.ceil(sum(widths) / 295))
        ws.print_title_cols = "A:" + letter(freeze)
    CHECK[name] = [list(cols)] + [list(a) for a in data]
    return ws


def main_tables(wb):
    rows = ROWS["history"]
    dims = ["任务", "教师组", "模型", "攻击"]
    changed = {
        (r["Table"], r["Role"], r["Model"], r["Attack"]) for r in ROWS["printed_differences"]
    }
    history = []
    for r in rows:
        role = "Task reference" if r["Role"] == "reference" else "Protected"
        status = (
            "补充"
            if not r["Table"]
            else "有更正"
            if (r["Table"], role, r["Model"], r["Attack"]) in changed
            else "一致"
        )
        history.append(
            [r[k] for k in ("Task", "Group", "Model", "Attack")]
            + [r["Table"] or "补充", r["Version"]]
            + [
                r[k]
                for k in (
                    "MIAcc",
                    "AUC",
                    "InvMIAcc",
                    "InvAUC",
                    "AccStar",
                    "AUCStar",
                    "MIAcc_SD",
                    "AUC_SD",
                    "TPR1",
                    "TPR5",
                    "TPR10",
                )
            ]
            + [status]
        )
    table(
        wb,
        "历史对照",
        "01    归档攻击结果与反转    /    20 个模型记录，40 行",
        "使用原始日志均值。反转前后标准差相同。★ 分别对两个方向的均值取较大值，仅作事后诊断。历史 TPR 仅有原向。",
        dims
        + [
            "表号",
            "版本",
            "原 MIAcc",
            "原 AUC",
            "反转 MIAcc",
            "反转 AUC",
            "Acc★",
            "AUC★",
            "MIAcc SD",
            "AUC SD",
            "TPR 1%",
            "TPR 5%",
            "TPR 10%",
            "核查",
        ],
        [15, 14, 21, 11, 10, 13, 14, 13, 15, 14, 12, 12, 14, 13, 12, 12, 12, 13],
        history,
        formats={j: F4 for j in range(7, 18)},
        color=BLUE,
        sections=[
            (1, 6, "原稿分组及权重版本", BLUE),
            (7, 8, "原始方向", NAVY),
            (9, 10, "固定反转", PLUM),
            (11, 12, "事后最大值", RUST),
            (13, 14, "重抽样标准差", BLUE),
            (15, 17, "原向 TPR · FPR 预算", TEAL),
            (18, 18, "手稿", BLUE),
        ],
    )
    index = {(r["Table"], r["Model"], r["Attack"], r["Role"]): r for r in ROWS["printed"]}
    data = []
    for v in ROWS["printed_baseline_comparison"]:
        key = tuple(v[k] for k in ("Table", "Model", "Attack"))
        base = index[key + ("Distilled baseline",)]
        src = index[key + ("Protected",)]
        data.append(
            [src["Task"], src["Group"], src["Model"], src["Attack"]]
            + [
                z[k]
                for z in (base, src)
                for k in ("LogMIAcc", "LogInvMIAcc", "LogAUC", "LogInvAUC", "LogAUCStar")
            ]
            + [v["DeltaAUCStar"]]
        )
    table(
        wb,
        "同架构基线",
        "02    表 II 同架构学生的描述性对照    /    保护学生减蒸馏基线",
        "AUC★ 为两个方向较大值。差值大于零表示保护学生更易区分。两组记录缺少逐样本配对证据，不能据此推断显著性。",
        dims
        + [
            "基线 MIAcc",
            "基线反转 MIAcc",
            "基线 AUC",
            "基线反转 AUC",
            "基线 AUC★",
            "保护 MIAcc",
            "保护反转 MIAcc",
            "保护 AUC",
            "保护反转 AUC",
            "保护 AUC★",
            "Δ AUC★",
        ],
        [15, 14, 21, 11] + [15, 18, 14, 17, 15] * 2 + [15],
        data,
        formats={**{j: F4 for j in range(5, 15)}, 15: "+0.0000;-0.0000;0.0000"},
        color=BLUE,
        sections=[
            (1, 4, "任务与架构", NAVY),
            (5, 9, "手稿蒸馏基线", BLUE),
            (10, 14, "手稿保护学生", TEAL),
            (15, 15, "事后差值", PLUM),
        ],
    )
    for native in (True, False):
        source = "native_summary" if native else "paired_summary"
        lookup = defaultdict(dict)
        for r in ROWS[source]:
            key = tuple(r[k] for k in ("Task", "Group", "Model", "Attack", "Arm", "Mode"))
            lookup[key][r["Metric"]] = r
        data = []
        for key, metrics in lookup.items():
            row = [*key[:4], ARM[key[4]], MODE[key[5]]]
            for m in ("MIAcc", "AUC", "TPR1"):
                r = metrics[m]
                assert r["N"] == (2000 if native else 5)
                row.extend([r["Mean"], f"[{r['Lo']:.5f}, {r['Hi']:.5f}]" if native else r["SD"]])
            row.extend(
                metrics[m]["Mean"]
                for m in ("TPR0.01", "TPR0.1", "TPR5", "TPR10", "FixedTPR", "FixedFPR", "Advantage")
            )
            data.append(row)
        assert len(data) == (120 if native else 216)
        desc = (
            "任务只标识原权重。10,000 + 10,000 个 CC3M 来源样本。固定校准规则，按类别重抽样 2,000 次。括号为 95% 百分位区间。"
            if native
            else "每种子测试 5,000 + 5,000 张。展示五种子的均值和样本标准差。T 教师、U 普通蒸馏和 D 保护投影共用测试划分。"
        )
        suffix = " 95% 区间" if native else " SD"
        width = 25 if native else 14
        table(
            wb,
            "原权重代理" if native else "受控配对",
            "03    Native    /    CC3M 来源代理，仅核查原权重"
            if native
            else "04    Paired    /    新增投影的受控成员身份",
            desc,
            dims
            + [
                "模型条件",
                "规则",
                "MIAcc",
                "MIAcc" + suffix,
                "AUC",
                "AUC" + suffix,
                "TPR 1%",
                "TPR 1%" + suffix,
                "TPR 0.01%",
                "TPR 0.1%",
                "TPR 5%",
                "TPR 10%",
                "固定 TPR",
                "固定 FPR",
                "TPR−FPR",
            ],
            [15, 14, 21, 11, 16, 14, 13, width, 13, width, 13, width] + [14] * 7,
            data,
            freeze=4,
            color=PLUM if native else TEAL,
            sections=[
                (1, 6, "测试组与方向规则", NAVY),
                (7, 8, "成员判定准确率", BLUE),
                (9, 10, "排序可分性", TEAL),
                (11, 12, "TPR @ 1% FPR", BLUE),
                (13, 16, "经验 ROC · 其他 FPR 预算", PLUM),
                (17, 19, "固定判定规则", TEAL),
            ],
        )
    data = []
    cn = {
        "CalAUC": "校准 AUC",
        "CalMIAcc": "校准 MIAcc",
        "CalTPR1": "校准 TPR@1%",
        "CalAdvantage": "校准 TPR−FPR",
    }
    for r in ROWS["defense_by_group"]:
        if r["Metric"] not in cn:
            continue
        trend = "跨零" if r["Lo"] <= 0 <= r["Hi"] else "正差" if r["Lo"] > 0 else "负差"
        data.append(
            [r["Task"], r["Group"], r["Attack"], cn[r["Metric"]]]
            + [r[k] for k in ("NModels", "U", "D", "Delta", "SD", "Lo", "Hi")]
            + [trend]
        )
    table(
        wb,
        "配对差值",
        "05    独立校准后的配对变化    /    D 减 U",
        "每种子先对学生架构等权平均，再对五个差值计算 95% t 区间。正差表示该攻击指标升高。不同种子可共享图像，未做多重校正。",
        [
            "任务",
            "教师组",
            "攻击",
            "校准指标",
            "架构数",
            "U 均值",
            "D 均值",
            "差值 D−U",
            "差值 SD",
            "95% 下界",
            "95% 上界",
            "区间方向",
        ],
        [15, 14, 12, 22, 12, 15, 15, 16, 15, 16, 16, 15],
        data,
        formats={6: "0.000000", 7: "0.000000", 8: DELTA, 9: "0.000000", 10: DELTA, 11: DELTA},
        sections=[
            (1, 5, "All 为 8 个学生配置，不包含教师", NAVY),
            (6, 7, "五种子均值", BLUE),
            (8, 12, "配对差值与 95% t 区间（自由度 4）", TEAL),
        ],
    )
    groups = defaultdict(list)
    for r in ROWS["c2st"]:
        groups[tuple(r[k] for k in ("Arm", "Task", "Group", "Probe"))].append(r)
    data = []
    for (arm, task, g, probe), rs in groups.items():
        name = {
            "LongEdge_ne_512": "长边不等于 512",
            "LongEdge_px": "长边像素数",
            "FrozenImageLR": "冻结图像特征",
        }[probe]
        vals = [arm, task, g, name, len(rs), rs[0]["Npos"], rs[0]["Nneg"]]
        for m in ("AUC", "TPR5"):
            x = [r[m] for r in rs]
            vals.extend([statistics.mean(x), statistics.stdev(x) if len(x) > 1 else None])
        data.append(vals)
    table(
        wb,
        "来源诊断",
        "06    输入分组可分性    /    C2ST 与长边规则",
        "冻结图像特征用分层五折逻辑回归，长边规则仅做描述。SD 仅针对五个配对种子。该诊断使用真实分组标签，不能当作成员攻击表现。",
        [
            "条件",
            "权重任务",
            "教师组",
            "输入探针",
            "划分数",
            "正样本数",
            "负样本数",
            "AUC",
            "AUC SD",
            "TPR 5%",
            "TPR 5% SD",
        ],
        [15, 15, 14, 23, 12, 13, 13, 15, 15, 15, 15],
        data,
        color=PLUM,
        sections=[
            (1, 4, "输入与标签来源", NAVY),
            (5, 7, "每个划分的样本量", BLUE),
            (8, 11, "按划分汇总", PLUM),
        ],
    )


def guide(wb):
    ws = sheet(wb, "导读", [12] * 12, TEAL, 90)

    def banner(r, t, bg=NAVY):
        span(ws, r, 1, 12, t, bg, W, 11, True)
        ws.row_dimensions[r].height = 25

    def line(r, l, t, bg=LIGHT, target=None):
        span(ws, r, 1, 2, l, PALE, TEAL, 10, True, target=target)
        span(ws, r, 3, 12, t, bg, INK, 10, False, wrap=True)
        ws.row_dimensions[r].height = 37

    span(ws, 1, 1, 12, "成员推理攻击    /    反转与独立校准", NAVY, W, 19, True)
    ws.row_dimensions[1].height = 42
    banner(
        2,
        "CLIP     ·     手稿表 II–IV     /     ViT-B-16 与 RN101     /     原始日志、原权重代理与受控投影实验",
        BLUE,
    )
    line(
        3,
        "核心发现",
        "表 II 的 8 组同架构对照中，事后方向校正的 WSA AUC 均下降，CSA 仅 3 组下降。原始 AUC 低于 0.5 可能表示分数方向相反。",
    )
    line(
        4,
        "受控结果",
        "校准后，ImageNet 两种攻击的组间 AUC 总体差值区间均跨零。Flickr30k 的 CSA、WSA 总体差值分别为 +0.00339、+0.00213。具体区间见配对差值页。",
        W,
        "配对差值",
    )
    banner(5, "01     选择证据范围    /    点击左侧标题跳转，右侧仅列该类结果可支持的解释")
    for i, (name, body) in enumerate(
        [
            (
                "历史对照",
                "20 个模型记录、40 行。由原日志均值推导固定反转。末次每类 1,014 张，SD 描述重复抽样。历史低 FPR 的反转 TPR 不能从汇总值推算。",
            ),
            (
                "同架构基线",
                "表 II 历史基线和保护学生按任务、架构、攻击对照。原始攻击日志可能重复引用，不能视为独立重训。训练教师标签的局限见 history 附表。",
            ),
            (
                "原权重代理",
                "Native 以 CC3M 公开训练、验证来源为代理，缺少逐图预训练纳入记录。模型任务仅用于标识权重。固定校准规则后对测试图像分层重抽样，给出 95% 区间。",
            ),
            (
                "受控配对",
                "Paired 的成员指纳入新增投影训练的样本。骨干冻结。T 为教师，U 为 Vanilla KD，D 为 Ours-head。按 17、29、43、71、101 五个种子报均值和样本 SD。",
            ),
            (
                "配对差值",
                "D 减 U。每种子先在组内平均学生，再计算五个差值的 95% t 区间。教师不进入差值。原权重代理和受控配对使用不同身份定义，不应相减。",
            ),
            (
                "来源诊断",
                "仅用 JPEG 长边是否偏离 512 就能区分 CC3M 来源，AUC 达 0.98125。来源差异会干扰隐私解释。受控分组的输入可分性另列。",
            ),
            (
                "附表索引",
                f"收录 {len(FILES)} 个 CSV 文件，共 {sum(map(len, ROWS.values())):,} 行。保留英文列名及逐种子计数，可筛选。SHA 字段为完整文本。空白沿用原表，inf 表示正无穷阈值。",
            ),
        ],
        6,
    ):
        line(i, name, body, LIGHT if i % 2 else W, name)
    banner(13, "02     怎样读方向与指标", TEAL)
    for i, (title, body) in enumerate(
        [
            (
                "原向与反转",
                "CSA 为余弦相似度攻击，WSA 为弱监督攻击。原向分数 s ≥ 0.5 判为成员。反转使用 −s 排序，以 s < 0.5 判为成员，恰好等于 0.5 时判为非成员。",
            ),
            (
                "独立校准",
                "两类各 1,000 个独立校准样本。按校准 AUC 选分数方向，最大化平衡准确率确定阈值，同分取较高阈值。随后固定规则，在测试集计算 MIAcc 和 AUC。",
            ),
            (
                "事后诊断 ★",
                "Acc★ 与 AUC★ 各自在原向和反转中取较大值，可选择不同方向。它们使用测试结果，只描述可分性。峰值、方向诊断和校准成绩分列。",
            ),
            (
                "主要指标",
                "MIAcc 是成员二分类准确率。AUC 是排序区分度，同分记半。数值以比例列示。固定 TPR、FPR 取自指定判定规则。Advantage 为固定 TPR 减 FPR。",
            ),
            (
                "低误报预算",
                "TPR 0.01% 等列表示经验 ROC 在相应 FPR 上限内的最高可达 TPR。按同分整组纳入，不插值。0.01% 预算下代理最多 1 个 FP，受控配对最多 0 个。",
            ),
            (
                "权重与勘误",
                "表 III 及 Native 的 ImageNet RN101 教师使用 ep16。ep32 另列，目标张量一致，攻击器文件不同。历史日志共更正 19 个数值字段，原稿及源值留在附表。",
            ),
        ],
        14,
    ):
        line(i, title, body, LIGHT if i % 2 else W, "printed_differences" if i == 19 else None)
    ws.page_setup.fitToHeight = 1
    ws.page_setup.orientation = "portrait"
    ws.freeze_panes = "A3"


def raw_tables(wb):
    ws = sheet(wb, "附表索引", [16, 33, 11, 10, 83, 68], BLUE, 85)
    span(ws, 1, 1, 5, "附表索引    /    全部 CSV 数据与文件摘要", NAVY, W, 16, True)
    put(ws, 2, 1, "返回导读", PALE, TEAL, 10, True, target="导读")
    span(
        ws,
        2,
        2,
        5,
        "点击英文名称可打开可筛选的完整数据表。SHA-256 对应原 CSV 文件，数值单元格保留 Excel 浮点精度。",
        LIGHT,
    )
    for i, h in enumerate([38, 28, 27], 1):
        ws.row_dimensions[i].height = h
    for j, t in enumerate(["目录", "数据表", "行数", "列数", "字段说明", "SHA-256"], 1):
        put(ws, 3, j, t, BLUE, W, 10, True, "center")
    for i, k in enumerate((n for n in DESCR if n in ROWS), 4):
        rows = ROWS[k]
        cols = list(rows[0])
        ws.row_dimensions[i].height = 37
        for j, v in enumerate(
            [FILES[k].parent.name, k, len(rows), len(cols), DESCR[k], HASH[k]], 1
        ):
            put(
                ws,
                i,
                j,
                v,
                LIGHT if i % 2 else W,
                TEAL if j == 2 else INK,
                9 if j == 6 else 10,
                j == 2,
                "center" if j in (3, 4) else "left",
                j == 5,
                target=k if j == 2 else None,
            )

        def width(s):
            return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)

        widths = []
        fmts = {}
        for j, col in enumerate(cols, 1):
            vs = [r[col] for r in rows if r[col] is not None]
            w = max(
                14, width(col) + 4, max((width(v) + 3 for v in vs if isinstance(v, str)), default=0)
            )
            widths.append(70 if "SHA" in col else min(78, w))
            if any(isinstance(v, float) for v in vs):
                fmts[j] = (
                    "0.00000000"
                    if col.startswith(("Cut", "Threshold", "CalThreshold"))
                    else "0.000000"
                )
            elif all(isinstance(v, int) for v in vs):
                fmts[j] = INT
        height = max(
            20,
            max(
                (
                    16 * math.ceil(len(v) / 70)
                    for r in rows
                    for v in r.values()
                    if isinstance(v, str)
                ),
                default=20,
            ),
        )
        table(
            wb,
            k,
            f"{k}.csv     /     {FILES[k].parent.name}",
            DESCR[k],
            cols,
            widths,
            [list(r.values()) for r in rows],
            freeze=4 if len(cols) > 10 else 2,
            color="5A748A",
            height=height,
            raw=True,
            formats=fmts,
        )
    ws.auto_filter.ref = f"A3:F{3 + len(FILES)}"
    ws.freeze_panes = "C4"
    ws.page_setup.fitToHeight = 1


def validate():
    book = load_workbook(OUTPUT, read_only=True, data_only=True)
    assert len(book.sheetnames) == len(FILES) + 8 and book.sheetnames[0] == "导读"
    count = numeric = 0
    for k, rows in CHECK.items():
        sheet = book[k]
        assert sheet.max_row == len(rows) + 3 and sheet.max_column == len(rows[0])
        for i, (expect, got) in enumerate(
            zip(rows, sheet.iter_rows(min_row=4, values_only=True), strict=True), 4
        ):
            for j, (a, b) in enumerate(zip(expect, got, strict=True), 1):
                count += 1
                if isinstance(a, (int, float)):
                    assert isinstance(b, (int, float)) and math.isclose(
                        a, b, rel_tol=2e-15, abs_tol=1e-18
                    ), (k, i, j, a, b)
                    numeric += 1
                else:
                    assert a == b, (k, i, j, a, b)
    for key, path in FILES.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == HASH[key]
    print(
        "VERIFIED",
        len(book.sheetnames),
        "sheets",
        sum(len(v) for v in ROWS.values()),
        "CSV rows",
        count,
        "cells",
        numeric,
        "numeric",
        OUTPUT,
    )
    book.close()


if __name__ == "__main__":
    inputs()
    wb = Workbook()
    wb.remove(wb.active)
    wb.properties.title = "CLIP 成员推理攻击反转与独立校准"
    wb.properties.creator = "CLIP 实验复核"
    guide(wb)
    main_tables(wb)
    raw_tables(wb)
    wb.save(OUTPUT)
    wb.close()
    validate()
