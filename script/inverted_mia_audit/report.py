"""Manuscript-style tables and editable response, generated from validated CSV files."""

import os
from pathlib import Path
from settings import ATT, G, MODES, TABLES_DIR, SCRIPT_DIR, TASKS, model, models
from docutil import J, N, OUTPUT_DIR, body, note, p, row, signed, sub, tab, write
import pandas as pd
import shutil
from decimal import Decimal, ROUND_HALF_UP


def dec(v, d=4):
    return format(
        Decimal(str(v)).quantize(Decimal("1").scaleb(-d), rounding=ROUND_HALF_UP), f".{d}f"
    )


def vals(r, s, d=4):
    return [dec(r[k], d) for k in s.split()]


def st(t):
    return "ImageNet-1k" if t == "ImageNet" else "Flickr30k"


def head(i, tag, txt):
    return p(
        f"INVERTED MEMBERSHIP INFERENCE     /     {tag.upper()}                              {i:02d}   OF   10",
        10,
        J,
        True,
        br=i > 1,
        line=275,
        after=54,
    ) + p(txt, 20, N, True, line=529, after=108)


def eqn(s):
    return p(s, 12, J, True, "center", 365, 48, 92, font="DejaVu Sans")


def data(name):
    return pd.read_csv(TABLES_DIR / (name + ".csv"))


hist = data("history")
base = pd.read_csv(OUTPUT_DIR / "history/printed_baseline_comparison.csv")
native = data("native_runs")
paired = data("paired_runs")
delta = data("defense_by_group")


def intro():
    z = head(1, "reviewer question", "What happens if the adversary inverts the attack?")
    z += body(
        "The submitted manuscript evaluated the specified direction. Its archived results show that an adversary can recover substantial information by reversing that direction. The original evaluation cannot support a general claim of near-random attack performance. We test this interpretation using archived metrics, direct checkpoint scores, and paired experiments with known membership in one training stage."
    )
    z += sub("Table S1     /     Three students in Table II(a) under cosine similarity attack")
    c = hist[(hist.Table == "II(a)") & (hist.Attack == "CSA") & (hist.Group != hist.Model)]
    rr = []
    for _, r in c.iterrows():
        b = row(base, Table="II(a)", Attack="CSA", Model=r.Model)
        rr.append(
            [r.Model]
            + vals(r, "MIAcc InvMIAcc AUC InvAUC")
            + [dec(b.BaselineAUCStar), signed(b.DeltaAUCStar)]
        )
    z += tab(
        ["Model", "MIAcc", "Inverted MIAcc", "AUC", "Inverted AUC", "Baseline AUC*", "Δ AUC*"],
        rr,
        [172, 99, 146, 99, 137, 128, 105],
        11,
        396,
        [2, 4, 6],
        0,
        [0],
    )
    z += note(
        "AUC* is the larger of the original and reversed AUC. Δ AUC* = proposed student minus matched baseline. A positive difference indicates that the protected output is more distinguishable by this criterion. We compute these diagnostics from the archived means. An independent sign choice is evaluated separately."
    )
    z += sub("Three questions require different evidence")
    rows = [
        [
            "Archived summaries",
            "What is implied by the original numbers?",
            "Fixed inversion is exact at the reported precision.",
        ],
        [
            "Original checkpoints",
            "Can a sign selected on separate data transfer?",
            "CC3M split labels are proxies for exposure.",
        ],
        [
            "Paired projection study",
            "What happens for known training membership?",
            "The event is inclusion in the added training stage.",
        ],
    ]
    z += tab(
        ["Evidence", "Question", "Interpretation"],
        rows,
        [201, 393, 398],
        10.5,
        379,
        [0],
        0,
        [0, 1, 2],
    )
    z += sub("What changes in the manuscript")
    z += body(
        "The direction-adjusted AUC was lower for the proposed student in all eight weakly supervised comparisons in Table II and in only three of the eight cosine comparisons. The opposing results within the same architectures preclude a claim of consistent protection. These comparisons are descriptive and do not establish statistical superiority."
    )
    z += body(
        "An accuracy of exactly 0.5 can also hide useful rankings. In 80 protected-student cosine evaluations in the paired study, the original threshold classified every example as a non-member. Reversing every decision still gave 0.5. On ImageNet-1k, an independently calibrated rule raised accuracy to 0.5540 across the eight student configurations."
    )
    z += note(
        "Page 2 defines the metrics. Pages 3–5 audit Tables II–IV. Pages 6–7 show direct checkpoint results. Pages 8–9 evaluate the added projections. Page 10 compares the paired branches and examines input-source confounding. The accompanying workbook contains all per-run values and counts."
    )
    return z


def mathpage():
    z = head(2, "methods", "Decision inversion, score reversal and independent calibration")
    z += body(
        "Let y = 1 denote membership. The cosine similarity attack (CSA) uses the cosine between the paired image and text embeddings. The weakly supervised attack (WSA) uses the sigmoid of the second classifier logit. Let s denote either score. The original project classified a sample as a member when s ≥ 0.5."
    )
    z += sub("1     Complementing the fixed prediction")
    z += eqn("h = 1{s ≥ τ}       h_inv = 1 − h = 1{s < τ}       MIAcc_inv = 1 − MIAcc")
    z += body(
        "Every correct binary decision becomes incorrect and vice versa. The strict inequality resolves ties. At the complementary decision point, both TPR and FPR are replaced by their complements. Balanced accuracy BA = (1 + TPR − FPR) / 2 becomes 1 − BA. All tests here are class-balanced, so BA equals MIAcc."
    )
    z += sub("2     Reversing the score ranking")
    z += eqn("AUC(s) = P(S⁺ > S⁻) + ½ P(S⁺ = S⁻)                AUC(−s) = 1 − AUC(s)")
    z += body(
        "S⁺ and S⁻ are the member and non-member scores. Negation reverses all strict orderings while preserving ties. An attacker can inspect both directions. Using test labels to choose the stronger one gives a descriptive diagnostic for each metric."
    )
    z += eqn("M* = max(M, 1 − M) = 0.5 + |M − 0.5|           M ∈ {MIAcc, BA, AUC}")
    z += body(
        "AUC* and MIAcc* can prefer different directions. The OpenLVLM-MIA code chooses the sign using evaluation AUC, then computes TPR at 5% FPR. Its chosen sign need not maximize accuracy. The CLIP-MIA reference sweep reports maximum test balanced accuracy across thresholds. We report these diagnostics separately."
    )
    z += sub("3     Selecting a sign and threshold without test labels")
    z += body(
        "Use d = −1 when calibration AUC is below 0.5 and d = +1 otherwise. On calibration scores d·s, maximize TPR − FPR, breaking ties in favor of the largest threshold. Apply the frozen sign and threshold to the test data. A calibrated test AUC below 0.5 is retained. This attacker requires labeled auxiliary data."
    )
    z += sub("4     Detection under a false-positive budget")
    z += eqn("TPR at FPR ≤ α  =  max  TP(u) / n₊     over thresholds u with FP(u) ≤ floor(α n₋)")
    z += body(
        "We recompute the empirical ROC for s, −s and d·s. Equal scores stay together. No interpolation is used. Reversing the decision also reverses its FPR, so the TPR at the same FPR cannot be obtained by subtraction from one. The test ROC does not guarantee a population false-positive rate."
    )
    return z


def archive(i, t):
    z = head(i, "historical results", st(t) + "     /     archived teacher and student comparisons")
    z += body(
        "O denotes the original attack. I complements the fixed decision for MIAcc and negates the score for AUC. SD denotes the archived resampling standard deviation, identical under fixed inversion. The two rightmost columns report the larger value separately for each metric."
    )
    rr = []
    for _, r in hist[hist.Task == t].iterrows():
        nm = r.Model if r.Model != r.Group else r.Model + " (T)"
        if pd.isna(r.Table):
            nm += " †"
        rr.append(
            [r.Group, nm, r.Attack]
            + vals(r, "MIAcc InvMIAcc MIAcc_SD AUC InvAUC AUC_SD AccStar AUCStar")
        )
    assert len(rr) == 20
    z += tab(
        [
            "Group",
            "Model",
            "Attack",
            "MIAcc O",
            "MIAcc I",
            "SD acc",
            "AUC O",
            "AUC I",
            "SD AUC",
            "MIAcc*",
            "AUC*",
        ],
        rr,
        [97, 153, 68] + [80] * 8,
        10,
        344,
        [4, 7, 10],
        2,
        [1],
    )
    z += note(
        "T denotes the task-specific teacher reference. The group follows the paper. Some historical checkpoints have ambiguous or different direct teacher tags. The last recorded draw has 1,014 members and 1,014 non-members per comparison. SD describes resampling at fixed weights. Historical score vectors were unavailable."
    )
    if t == "ImageNet":
        z += note(
            "† Additional student configurations requested for the ViT group, outside the three protected rows of Table II(a). The RN101 teacher follows the ep16 log in Table III. The ep32 reference is retained separately. Table III mistakenly printed the MobileNetV3 5% TPR of 0.0144 as cosine AUC. The matched AUC is 0.4014."
        )
        z += sub("A fixed threshold and a ranking answer different questions")
        z += body(
            "For RN101–MobileNetV3, MIAcc and its inverse both equal 0.5000, yet the reversed AUC is 0.5986. For RN101–EfficientNet-B0, the reversed cosine AUC reaches 0.7220, exceeding the teacher’s direction-adjusted value of 0.6196."
        )
    else:
        z += note(
            "The printed Table IV MobileNetV3 row matches the other teacher group. We used the RN101-specific log. The original and corrected entries and the coordinates in the supplied PDF are retained in the audit files."
        )
        z += sub("Inversion does not always improve the hard decision")
        z += body(
            "For the ViT-group ResNet18 under WSA, negating the score changes AUC from 0.4984 to 0.5016, while complementing the fixed decision decreases MIAcc from 0.5073 to 0.4927. AUC-based sign selection and accuracy-based sign selection must be distinguished."
        )
    return z


def comparisons():
    z = head(
        5,
        "impact on the main claim",
        "Do the protected students outperform the reported baselines?",
    )
    z += body(
        "We take the original eight student–task comparisons in Table II. For each model and each attack we use the larger of the two directional AUCs at the archived mean. Lower AUC* means weaker separation by that score. Differences are descriptive. The proposed and baseline rows do not provide matched independent training seeds."
    )
    a = []
    for (t, m), g in base.groupby(["Table", "Model"], sort=False):
        r = [t, m]
        for att in ATT:
            b = row(g, Attack=att)
            r += [dec(b.BaselineAUCStar), dec(b.ProtectedAUCStar), signed(b.DeltaAUCStar)]
        a.append(r)
    z += tab(
        ["Table", "Model", "CSA base", "CSA ours", "Δ CSA", "WSA base", "WSA ours", "Δ WSA"],
        a,
        [82, 173] + [101] * 6,
        11,
        440,
        [4, 7],
        3,
        [1],
    )
    z += note(
        "Δ is proposed minus baseline. Negative values favor the proposed student. Table II(a) covers classification and II(b) retrieval. The duplicate baseline and distilled-baseline logs provide a single comparison per architecture. The teacher rows are not pooled with these baselines."
    )
    z += sub("Membership inference analysis")
    z += body(
        "Under CSA, the mean AUC* for the three classification cases rises from 0.5597 to 0.7762. For the five retrieval cases, it falls slightly from 0.7151 to 0.7013, with three decreases and two increases. Under WSA, AUC* decreases in all eight comparisons. A general reduction in membership leakage is not supported."
    )
    z += sub("Compression and semantic transfer")
    z += body(
        "In the RN101 group, EfficientNet-B0 reduces the visual parameter count from 56.26M to 4.66M, a reduction of 91.71%. The saved checkpoint evaluation gives Top-1 accuracies of 36.75% and 33.98%. The historical WSA AUC* decreases from 0.9924 to 0.9781 while CSA AUC* increases from 0.6196 to 0.7220. Compression, utility and privacy therefore need separate measurements."
    )
    z += sub("Implications for temperature and KL correction")
    z += body(
        "The method can still be evaluated as lightweight cross-modal distillation with alignment, contrastive learning and KL correction. A lower score or an accuracy below 0.5 cannot establish that a particular loss term removes membership information. That causal attribution would require matched component ablations under both directions."
    )
    z += note(
        "The columns labeled Top-1, Top-5 and Top-10 in the protected and distilled-baseline blocks of Table II(a) correspond to logged membership TPR values. The workbook separates downstream utility and membership detection."
    )
    return z


def sample(i, t, is_nat):
    z = head(
        i,
        "CC3M split proxies" if is_nat else "known projection membership",
        st(t)
        + "     /     "
        + ("original checkpoint outputs" if is_nat else "shared projection-training membership"),
    )
    if is_nat:
        z += body(
            "The task identifies the checkpoint family. The evaluation contains 10,000 candidate members and 10,000 candidate non-members from CC3M. A separate set of 1,000 per class determines the sign and threshold. These labels represent public split assignments. Individual pretraining inclusion is unknown."
        )
    else:
        z += body(
            "Five paired seeds, with 5,000 members and 5,000 non-members per test. The rows report the mean of each seed’s metrics for the teacher and Ours-head. A separate 1,000 members and 1,000 non-members per seed determine the calibrated rule. The original models remain frozen."
        )
    df = native if is_nat else paired[paired.Arm.isin(["T", "D"])]
    m = (
        df[df.Task == t]
        .groupby(["Group", "Model", "Attack", "Mode"], sort=False)[
            ["MIAcc", "AUC", "TPR1", "TPR5", "TPR10"]
        ]
        .mean()
    )
    rows = []
    for g in G:
        for k in models(g):
            for att in ATT:
                rr = [g, model(g, k) + (" (T)" if k == "ref" else ""), att]
                q = [m.loc[g, model(g, k), att, x] for x in MODES]
                for v in ["MIAcc", "AUC", "TPR1"]:
                    rr += [dec(r[v], 5 if is_nat and v == "MIAcc" else 4) for r in q]
                rr += vals(q[1], "TPR5 TPR10")
                rows.append(rr)
    z += tab(
        [
            "Group",
            "Model",
            "Attack",
            "Acc O",
            "Acc I",
            "Acc C",
            "AUC O",
            "AUC I",
            "AUC C",
            "1% O",
            "1% I",
            "1% C",
            "5% I",
            "10% I",
        ],
        rows,
        [96, 143, 66] + [72] * 11,
        9.5,
        340,
        [4, 7, 10],
        2,
        [1],
    )
    z += note(
        "T = teacher. O = original. I = inverted. C = independently calibrated. The percentage columns give TPR at each FPR ceiling on the empirical ROC. Acc is threshold accuracy. Values are proportions. The workbook includes all operating points, actual counts and thresholds, together with 0.01% and 0.1% FPR."
    )
    if is_nat:
        z += note(
            "Pointwise 95% intervals in the workbook and plots use 2,000 stratified resamples of the test images with calibration held fixed. They do not include uncertainty in the fitted attack, calibration policy or source labels."
        )
        if t == "ImageNet":
            z += sub("A reversal at the same false-positive budget")
            z += body(
                "For RN101–EfficientNet-B0 under WSA, reversing the score raises AUC from 0.4451 to 0.5549. At 1% FPR, the counts change from 98 TP and 100 FP to 141 TP and 100 FP. The calibrated rule also chooses the negative direction. Its fixed-threshold accuracy is 0.5292."
            )
        else:
            z += sub("Allowing the sign to be wrong")
            z += body(
                "The calibration set selects the negative WSA direction for RN101–MobileNetV3, yielding a test AUC of 0.5471. Several test AUCs remain below 0.5 because the sign is not chosen again on the test set. This difference matters when scores are only weakly informative."
            )
    else:
        z += note(
            "The five seeds are 17, 29, 43, 71 and 101. The error bands are one sample SD across these runs. The maximum FPs for 0.01%, 0.1%, 1%, 5% and 10% FPR are 0, 5, 50, 250 and 500. The smallest nonzero FPR is 0.02%."
        )
        z += sub("Why the cosine accuracy is exactly 0.5000")
        z += body(
            "Every protected student in this task flags zero test examples at 0.5 for every seed. Flipping the rule flags every test example. Each constant rule is correct half of the time on the balanced set. Calibrating the rule yields a student mean accuracy of "
            + ("0.5540" if t == "ImageNet" else "0.5031")
            + "."
        )
    return z


def controls():
    z = head(10, "paired estimates and source checks", "Does the effect persist after calibration?")
    z += body(
        "Vanilla KD (U) and Ours-head (D) share a frozen backbone, initial projection, private set and minibatch order. Only the additional projections are compared. Training uses 8,000 private images per seed. Teachers and students see the same private images. The experiment cannot isolate teacher-only leakage."
    )
    z += sub("Held-out calibration     /     eight student configurations per task")
    a = []
    for t in TASKS:
        for att in ATT:
            for m in ["CalMIAcc", "CalAUC", "CalTPR1"]:
                f = row(delta, Task=t, Group="All", Attack=att, Metric=m)
                a.append(
                    [st(t), att, {"CalMIAcc": "MIAcc", "CalAUC": "AUC", "CalTPR1": "TPR at 1%"}[m]]
                    + vals(f, "U D", 5)
                    + [f"{f.Delta:+.5f}", f"[{f.Lo:+.5f}, {f.Hi:+.5f}]"]
                )
    z += tab(
        ["Task", "Attack", "Metric", "Vanilla KD", "Ours-head", "D − U", "Paired 95% interval"],
        a,
        [132, 90, 133, 122, 122, 107, 210],
        10.5,
        337,
        [5],
        3,
    )
    z += note(
        "Each seed averages students before computing D − U. The interval uses a paired t statistic with four degrees of freedom, conditional on these frozen models and data. Seeds can reuse images. No multiple-testing adjustment is applied to the table. TPR at 1% uses the calibrated sign and an empirical test ROC."
    )
    z += sub("Source and membership controls")
    z += body(
        "Using only whether a file’s long edge differs from 512 pixels gives a CC3M split AUC of 0.98125. Fivefold out-of-fold logistic regression on the frozen teacher image embeddings yields AUCs from 0.8611 to 0.9759 on CC3M. For the controlled projection splits, the four group means range from 0.4981 to 0.5048. This control uses frozen CLIP features in place of the DINOv2 features used in OpenLVLM-MIA."
    )
    z += sub("Interpretation and related work")
    z += note(
        "Miyamoto et al., OpenLVLM-MIA, WACV 2026, §6.1.1 and Tables 4–5. We use the input-only control idea and separately check the repository’s evaluation-label sign convention. The paper also reports below-chance AUCs."
    )
    z += note(
        "Zhang et al., Imprint of the Forgotten, AAAI 2026, p. 7, discuss inverted discrimination after graph unlearning. Naseh and Mireshghallah, Synthetic Data Can Mislead Evaluations, arXiv:2501.11786, pp. 2–5, show how source differences can confound membership evaluation. Neither paper supplies results for these students."
    )
    return z


TEMPLATE_DIR = (
    Path(os.environ.get("MEMP_ASSETS_DIR", SCRIPT_DIR.parents[1] / "local_inputs")).expanduser()
    / "inverted_mia_audit"
)


def textdoc(name):
    shutil.copyfile(TEMPLATE_DIR / (name + ".md"), OUTPUT_DIR / (name + ".md"))
    pieces = []
    for s in (TEMPLATE_DIR / (name + ".md")).read_text().strip().split("\n\n"):
        if s.startswith("# "):
            pieces.append(p(s[2:], 16, N, True, line=445, after=120))
        elif s.startswith("## "):
            br = s.startswith("## Evaluation,")
            pieces.append(p(s[3:], 12, J, True, line=343, before=108, after=67, br=br))
        else:
            pieces.append(
                p(
                    s,
                    11.5 if name == "Response_EN" else 12,
                    N,
                    False,
                    "both",
                    302 if name == "Response_EN" else 335,
                    after=106,
                    font="Liberation Serif",
                )
            )
    write(name, pieces, True)


if __name__ == "__main__":
    pages = [intro(), mathpage(), archive(3, TASKS[0]), archive(4, TASKS[1]), comparisons()]
    pages.extend(
        sample(i + 6, t, b) for i, (b, t) in enumerate((b, t) for b in (True, False) for t in TASKS)
    )
    pages.append(controls())
    write("Inverted_MIA_Tables", pages)
    for v in ["Response_EN", "Manuscript_changes_EN"]:
        textdoc(v)
    shutil.copyfile(TEMPLATE_DIR / "inversion_section.tex", OUTPUT_DIR / "inversion_section.tex")
