"""Paper-specific results note, generated tables, and English reviewer response."""

import json
from config import GROUPS, KD_OUTPUT_DIR, TASKS, V, read
from docstyle import Document


def main():
    tables = KD_OUTPUT_DIR / "tables"
    meta = json.loads((tables / "verification.json").read_text())
    seeds = meta["Seeds"]
    methods = meta["Methods"]
    d = Document("KD_report", True)
    u = {(r["Task"], r["Group"], r["Method"]): r for r in read(tables / "primary.csv")}

    def score(t, g, m, col):
        return float(u[t, g, m][col])

    d.title(
        "01    /    审稿补充实验     •     终点结果", "七组对照显示，效用与成员隐私需要分别评估"
    )
    d.body(
        "在 RN101 分类组，本文投影层版本比 DMP-ref 多识别 1.45 个百分点的图像，余弦攻击的 AUC 同时增加 0.0659。在 ViT-B-16 分类组，DMP-ref 的准确率略高，攻击 AUC 更接近随机水平。结果支持报告具体条件下的权衡，不能据此宣称全面优于两种隐私防御。"
    )
    d.note(
        "以下仅比较新增训练阶段。同一学生在六种方法下共用已蒸馏的冻结特征，第七条曲线为共享教师。每组先在每个种子内等权平均五个或三个学生，再对五个种子求均值。数值取第 10 轮，效用列单位为 %。"
    )
    for t in TASKS:
        im = t == "ImageNet"
        d.h(
            "ImageNet-1k 分类    /    留出集 Top-1"
            if im
            else "Flickr30k 检索    /    双向平均召回率 mR"
        )
        rows = []
        for m in methods:
            rows.append(
                [m]
                + [
                    f"{score(t, g, m, col) * mult:.{prec}f}"
                    for g in GROUPS
                    for col, mult, prec in [("Score", 100, 2), ("CSA AUC", 1, 4), ("WSA AUC", 1, 4)]
                ]
            )
        d.tab(
            ["方法", "ViT 效用", "CSA AUC", "WSA AUC", "RN 效用", "CSA AUC", "WSA AUC"],
            rows,
            [1.64, 1, 1, 1, 1, 1, 1],
            9.1,
            266,
        )
    d.note(
        "ViT 和 RN 分别指 ViT-B-16 和 RN101。CSA 为余弦相似度攻击，WSA 为弱监督攻击。表中保留原始评分方向。AUC 低于 0.5 时应检查方向反转，接近 0.5 也只说明该攻击的区分能力有限。"
    )
    d.h("效用增益是否足以区分蒸馏方法")
    d.body(
        "两组检索中，本文版本的 mR 分别比 DMP-ref 高 1.73 和 2.65 个百分点，比 SELENA-OOF 高 0.99 和 1.18 个百分点。相对 TinyCLIP-AM 的增益仅为 0.002 和 0.006 个百分点，小于五次配对差值的样本标准差 0.020 和 0.032 个百分点。现有结果不足以支持显著优于 TinyCLIP 的表述。"
    )
    d.title("02    /    原始模型     •     服务器归档与完整集复评", "原始模型能说明什么")
    d.body(
        "两套任务各核对 10 个权重。每个任务取两位教师和八个学生。原始攻击数值来自服务器日志的汇总行，分类与检索效用由现有权重重新推理。教师列表示本次比较的参照，未核实的训练来源不作因果归因。"
    )
    orig = KD_OUTPUT_DIR / "original"
    ck = read(orig / "checkpoints.csv")
    util = {
        (r["Task"], r["Group"], r["Model"], r["Metric"]): float(r["Mean"])
        for r in read(orig / "metrics.csv")
    }
    a = {
        (r["Task"], r["Group"], r["Model"], r["Attack"], r["Metric"]): float(r["Mean"])
        for r in read(orig / "logged_attacks.csv")
    }

    def summary(t):
        lines = []
        for r in ck:
            if r["Task"] != t:
                continue
            g = r["Group"]
            name = r["Model"]
            us = ["Top-1", "Top-5", "Top-10"] if t == "ImageNet" else ["I2T-R@1", "T2I-R@1", "mR"]
            lines.append(
                ["ViT" if g == V else "RN", name, f"{int(r['VisualParams']) / 1e6:.2f}"]
                + [f"{100 * util[t, g, name, col]:.2f}" for col in us]
                + [f"{a[t, g, name, p, 'AUC']:.4f}" for p in ["CSA", "WSA"]]
            )
        return lines

    for t in TASKS:
        im = t == "ImageNet"
        d.h(
            "ImageNet-1k    /    50,000 张验证图像、1,000 类、每类 50 张"
            if im
            else "Flickr30k    /    1,000 张测试图像、5,000 条描述"
        )
        d.tab(
            ["组", "模型", "视觉 M"]
            + (["Top-1", "Top-5", "Top-10"] if im else ["I→T@1", "T→I@1", "mR"])
            + ["CSA AUC", "WSA AUC"],
            summary(t),
            [0.54, 1.8, 0.83, 0.8, 0.8, 0.8, 1, 1],
            8.9,
            241,
        )
    d.note(
        "视觉 M 是图像编码器的百万参数数。三列效用均用百分数。I→T 与 T→I 分别是图搜文和文搜图。两项攻击 AUC 与任务准确率、召回率使用不同样本，不能互换。原日志末次评估为每侧 1,014 个样本。"
    )
    d.body(
        "RN101 组的 EfficientNet-B0 用约 8.29% 的教师视觉参数取得 33.98% Top-1，MobileNetV3 用约 2.17% 取得 26.14%。前者的 WSA AUC 较高，分别为 0.9781 与 0.9098。更小的模型在这里牺牲了准确率，仍有可识别的成员信号。"
    )
    d.note(
        "历史训练标签显示，ViT 组中 EfficientNet-B0、MobileNetV3、MobileViT-S 的 ImageNet 直接教师为各自同架构模型，ResNet18 为 RN50，ViT-T-16 为 ViT-B-16。检索权重标签未保存完整教师链。"
    )
    d.title("03    /    可复核设置     •     独立实验的定义", "七条曲线如何产生")
    d.body(
        "DMP、SELENA、TinyCLIP 与 PromptKD 都会改变训练过程。仓库中的 DMP 权重属于 Purchase 任务，另外三套未找到本次八个学生的匹配权重。本实验按要求复用已有学生，冻结图像编码器，将对比限制在一个新增的 512 × 512 无偏置投影层。六个学生分支都继承了原模型的训练历史。"
    )
    d.h("共同的成员身份")
    d.body(
        "被保护对象是新阶段私有集 P 的图像。DMP 的发布学生只接触独立参考集，它通过教师间接依赖 P。SELENA 的排除仅覆盖新子投影层。Flickr30k 中所有抽取训练样本都来自历史训练池。实验不能证明旧编码器从未见过某一图像，也不能衡量原预训练成员隐私。"
    )
    d.tab(
        ["任务", "私有 P", "参考集", "非成员池", "已知负例", "效用测试"],
        [
            ["ImageNet-1k", "8,000", "8,000", "8,000", "5,000", "20,942"],
            ["Flickr30k", "8,000", "8,000", "8,000", "4,998", "1,000"],
        ],
        [1.5, 1, 1, 1, 1, 1],
        9.5,
        280,
    )
    d.note(
        "每个任务按文件 SHA-256 先排除全部重复对。ImageNet 验证集排除 58 条后按类划分，Flickr30k 训练集排除 2 条。Flickr30k 另用 1,014 张验证图像对应的首条描述作锚点，测试图片的五条描述全部参与检索。"
    )
    d.h("四种外部方法保留的训练机制")
    d.tab(
        ["图例", "本次运行的可复现实验"],
        [
            ["Teacher", "在 P 上用真实图文对训练教师投影，固定第 10 轮供六个分支共用。"],
            ["Vanilla KD", "私有数据上的双向配对损失与锚点分布 KL 各占一半。"],
            ["DMP-ref", "仅在独立随机参考集上匹配教师软标签。未用低熵筛选。"],
            ["SELENA-OOF", "每张图从五个子模型中随机排除两个，只平均这两个的概率再蒸馏。"],
            ["TinyCLIP-AM", "采用仓库双向亲和度匹配损失。未执行骨干权重继承或压缩。"],
            ["PromptKD-KL", "共享教师文本库，按原公式做无标签 KL。未训练深层视觉提示。"],
            ["Ours-head", "调用本项目 KDClipLoss，训练目标沿用 task + ckd + kl。"],
        ],
        [1.7, 6],
        8.9,
        278,
    )
    d.body(
        "投影初值由公共文本锚点的正交对齐确定。每次 10 轮，AdamW 学习率 0.001，权重衰减 0.1，批量 256。学生投影均增加 262,144 个参数。SELENA 还需要五个子投影，因此最终部署维度相同，训练成本并不相等。"
    )
    d.note(
        "按当前 src/open_clip/loss.py 与 src/training/train.py，ckd 和 kl 源自相同的双向 KL，系数均为 1。当前总损失没有单独叠加 icl。这里保留服务器实现，不能据此归因于一个独立的对齐损失或动态权重机制。"
    )
    d.title("04    /    透明度与理论边界     •     逐次结果", "如何读误差带和攻击分数")
    macro = {
        (r["Task"], r["Group"], r["Method"], r["Protocol"], r["Metric"]): r
        for r in read(tables / "macro.csv")
    }
    d.h("本文投影层版本的五次独立划分与训练")
    data = []
    for t in TASKS:
        for g in GROUPS:
            for p, n in [("Utility", "Top-1" if t == "ImageNet" else "mR"), ("CSA", "AUC")]:
                r = macro[t, g, "Ours-head", p, n]
                scale = 100 if p == "Utility" else 1
                fmt = lambda k: format(float(r[k]) * scale, ".2f" if scale == 100 else ".4f")
                data.append(
                    [
                        ("ViT" if g == V else "RN") + (" 分类" if t == "ImageNet" else " 检索"),
                        n + " %" if scale == 100 else "CSA AUC",
                    ]
                    + [fmt("Seed" + str(s)) for s in seeds]
                    + [fmt("SD")]
                )
    d.tab(
        ["组别", "指标"] + list(map(str, seeds)) + ["SD"],
        data,
        [1.17, 1.05, 1, 1, 1, 1, 1, 1],
        9,
        265,
    )
    d.note(
        "每列为一个随机种子。同一列的各方法使用相同划分。图中阴影为均值 ±3 个样本标准差，未截断到 [0,1]，不能解释为置信区间。五次训练共享冻结权重和部分图像。教师曲线跨轮次复用。"
    )
    d.h("为什么固定阈值的 MIAcc 可能误导")
    d.body(
        "成员和非成员池各取 2,000 个组成无标签候选池，各留 1,000 个校准、5,000 个测试。WSA 按已知负例余弦均值加 0.5 个标准差选伪正例，用等量已知负例训练八轮分类器。CSA 用图文余弦，WSA 用拼接图文特征和第 2 个输出的 sigmoid。两种攻击都用同一测试身份。"
    )
    d.body(
        "MIAcc 是固定 0.5 阈值的正确率。RN101 分类组本文版本的 CSA MIAcc 约为 0.50，但 AUC 为 0.5978。仅用校准集选择方向及阈值后，测试正确率达到 0.5922。TPR@1%FPR 表示误报率不超过 1% 时的最高检出率，每次测试至多允许 50 个误报。"
    )
    d.h("理论说明")
    d.body(
        "记 P₁、P₀ 为攻击者实际观测在成员和非成员条件下的分布。在等先验下，最优二分类准确率为 (1 + TV(P₁,P₀)) / 2。这来自对所有判定区域 A 最大化 P₁(A) − P₀(A)。固定阈值攻击只能给出一个具体判定区域的表现。"
    )
    d.body(
        "蒸馏 KL 衡量同一样本上教师与学生的预测差异。若教师对成员输出 0.9、非成员输出 0.6，学生精确复制两者，则蒸馏 KL 为零，阈值 0.75 仍能区分成员。故 KL 和一致率应解释为知识传递指标，隐私判断仍须依据成员测试。"
    )
    d.note(
        "指标详见工作簿和 README。出处为手稿算法 1、表 II 和图 5，DMP 表 3，SELENA 表 2，TinyCLIP 表 1，PromptKD 表 1。文献报告值仅用于解释原方法的任务设置。"
    )
    d.cn = False
    d.title("05    /    DRAFT RESPONSE TO THE REVIEWER", "Comparisons and theoretical grounding")
    response = [
        "Thank you for pointing out that a comparison with one unprotected student does not establish an advantage over other distillation methods. We agree that the original claim of significant superiority is too broad. Our supplementary experiment compares a common teacher reference, standard KD, adaptations of DMP and SELENA, the affinity objective of TinyCLIP, the shared-text KL objective of PromptKD, and our implemented objective.",
        "We froze each archived encoder and trained a new image projection. The privacy target is membership in the private set used during this additional stage. DMP transfers predictions using a disjoint reference set. Each SELENA target averages the probabilities of two out of five submodels that excluded the corresponding image. These exclusions apply only to the added stage. All branches share a previously distilled student backbone. The comparison therefore isolates a second-stage intervention and cannot establish end-to-end performance of the original methods.",
        "We report five paired seeds for each architecture and both tasks. At the last epoch, the RN101 group achieved mean ImageNet Top-1 accuracy of 31.08% with our objective, 29.63% with DMP-ref and 30.63% with SELENA-OOF. The corresponding cosine-attack AUCs were 0.5978, 0.5319 and 0.5592. In the ViT-B-16 group, DMP-ref achieved 13.69% Top-1 and an AUC of 0.5079, compared with 13.55% and 0.5427 for our objective. The privacy and utility rankings thus depend on the setting.",
        "On Flickr30k, our mean recall was 9.09% and 9.65% for the ViT-B-16 and RN101 groups, respectively. Differences from affinity mimicking were below 0.01 percentage points in both groups. We interpret these results as evidence of a task-dependent trade-off and avoid a general superiority claim.",
        "The distillation loss compares teacher and student distributions conditional on the same input. Membership inference instead depends on how the observable distributions differ between members and non-members. Even an exact copy of the teacher can retain its membership signal. We therefore report attack accuracy, AUC and low-FPR detection rates alongside task utility and make no formal privacy claim.",
    ]
    for s in response:
        d.body(s)
    d.h("Suggested replacement for the broad performance claim")
    claim = "Across two teacher groups, the relative utility and membership exposure of the distilled representations varied by task and attack. The controlled projection experiments identify conditions under which higher task performance coincides with greater membership distinguishability."
    d.body(claim)
    d.save()
    (KD_OUTPUT_DIR / "Reviewer_response_EN.md").write_text(
        "# Response to the reviewer\n\n"
        + "\n\n".join(response)
        + "\n\n## Suggested manuscript wording\n\n"
        + claim
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
