"""Build crisp, publication-grade Paper #9 PDF (paper9/main.pdf) + arXiv tar.gz using ReportLab."""
from __future__ import annotations

import tarfile
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = ROOT / "paper9" / "main.pdf"
TAR_PATH = ROOT / "paper9" / "arxiv-submission.tar.gz"

INK = colors.HexColor("#0f172a")
MUTED = colors.HexColor("#475569")
PURPLE = colors.HexColor("#6d28d9")
LIGHT_BG = colors.HexColor("#f5f3ff")
ROW_ALT = colors.HexColor("#f8fafc")
BORDER = colors.HexColor("#cbd5e1")


def header_footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#e2e8f0"))
    canvas.setLineWidth(0.6)
    canvas.line(0.75 * inch, 0.56 * inch, 7.75 * inch, 0.56 * inch)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(0.75 * inch, 0.38 * inch, "Axyndra Research · Paper #9 (Path B Round-2) · December 2026")
    canvas.drawRightString(7.75 * inch, 0.38 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf() -> None:
    PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=letter,
        leftMargin=0.68 * inch,
        rightMargin=0.68 * inch,
        topMargin=0.58 * inch,
        bottomMargin=0.64 * inch,
        title="Continual Catalyzed Finetuning and Weight-Space Synergy (Axyndra Paper #9)",
        author="Christopher Aleman, Axyndra Research",
    )

    styles = getSampleStyleSheet()
    st_title = ParagraphStyle("T", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=17.5, leading=21.5, textColor=INK, alignment=TA_CENTER, spaceAfter=6)
    st_sub = ParagraphStyle("S", parent=styles["Normal"], fontName="Helvetica", fontSize=9.8, leading=13, textColor=MUTED, alignment=TA_CENTER, spaceAfter=10)
    st_abs_h = ParagraphStyle("AH", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=10.5, textColor=PURPLE, alignment=TA_CENTER, spaceAfter=4, spaceBefore=2)
    st_abs = ParagraphStyle("AB", parent=styles["Normal"], fontName="Helvetica", fontSize=9.0, leading=12.6, textColor=INK, alignment=TA_JUSTIFY)
    st_h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=11.5, leading=14, textColor=INK, spaceBefore=8, spaceAfter=3)
    st_body = ParagraphStyle("B", parent=styles["Normal"], fontName="Helvetica", fontSize=9.0, leading=12.4, textColor=INK, alignment=TA_JUSTIFY, spaceAfter=4)
    st_bullet = ParagraphStyle("BL", parent=st_body, leading=11.4, leftIndent=14, firstLineIndent=-8, spaceAfter=2.2)
    st_cap = ParagraphStyle("CAP", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=8.1, leading=10.4, textColor=MUTED, alignment=TA_CENTER, spaceBefore=2, spaceAfter=4)
    st_cell = ParagraphStyle("C", fontName="Helvetica", fontSize=8.0, leading=9.8, textColor=INK, alignment=TA_CENTER)
    st_cell_l = ParagraphStyle("CL", parent=st_cell, alignment=TA_LEFT)
    st_hdr = ParagraphStyle("CH", parent=st_cell, fontName="Helvetica-Bold", textColor=colors.white)

    story = []
    story.append(Paragraph("Continual Catalyzed Finetuning and Weight-Space Synergy:<br/>A Universal &lambda; = 0.75 Optimum and Super-Additive Model Souping<br/>for Consumer-Hardware Reasoning Models", ParagraphStyle("T2", parent=st_title, fontSize=15.0, leading=18.5, spaceAfter=5)))
    story.append(Paragraph("<b>Christopher Aleman</b> &nbsp;&middot;&nbsp; Axyndra Research &nbsp;&middot;&nbsp; December 2026 &nbsp;&middot;&nbsp; Technical Report (Paper #9, Path B Round-2)", st_sub))
    story.append(HRFlowable(width="100%", thickness=1.5, color=PURPLE, spaceAfter=7))

    abs_box = Table(
        [[Paragraph("<b>Abstract</b>", st_abs_h)],
         [Paragraph(
             "Standard supervised finetuning (SFT) on new frontier reasoning traces repeatedly degrades already post-trained models even when perplexity and held-out teacher NLL improve. Building on Axyndra Path B v1.0 (Paper #8), we study <b>Continual Catalyzed Finetuning</b> (<i>arXiv:2612.34081</i>) across a second round of post-training using <b>OpenFrontier-10K</b> (9,525 strictly 13-gram decontaminated traces, overlap = 0), executed completely offline at <b>$0.00 cloud spend</b> on consumer GPUs (RTX 4090, Spark RTX 3090, and Spark GB10). "
             "We report four headline findings: (1) <b>Universal &lambda; = 0.75 Inverted-U Law:</b> sub-unit transplant scale &lambda; = 0.75 peaks sharply on <i>two unrelated architectures and modalities</i> — Qwen3-4B reasoning (<i>think_2048</i>: 115 &rarr; 124 &rarr; 134 &rarr; <b>148</b> &rarr; 100 / 210) and Qwen4-35B-A3B-FP8 VLM desktop GUI grounding (<i>ScreenSpot-Pro dev300</i>: 35.33% &rarr; 36.00% &rarr; <b>38.33%</b> &rarr; 35.33%). "
             "(2) <b>Loss–Capability Dissociation:</b> under an exact matched &lambda; = 0.75 control (identical base, data, seed), standard SFT (R2-STD-L075) attains <i>lower</i> held-out NLL (1.21 vs. 1.36) and WT2 16K PPL (15.57 vs. 18.57) yet collapses by &minus;145/1,200 problems (740/1,200 = 61.7%, KL = 0.258), whereas Catalyzed Finetuning (R2-CAT-L075) sweeps all 8/8 confirmation cells (899/1,200 = 74.9%, <b>+159 / +13.3 pp</b>, &minus;57.1% KL drift). "
             "(3) <b>Stackable Verifier RLVR:</b> 120 updates of Adaptive-Budget GRPO on R2-CAT-L075 (Axyndra-4B-R2-CatRLVR) reach 902/1,200 (75.2%) and Tier 1 1,478/2,311 (64.0%) with held-out mean KL = 0.000589. "
             "(4) <b>Super-Additive Weight-Space Synergy:</b> an equal FP32 linear soup (<b>Axyndra-4B-R2</b> = 0.5&middot;R2-Cat-L050 + 0.5&middot;R2-CatRLVR) beats <i>both</i> parents on <i>both</i> token budgets (4K: 451/600 vs. 419/436; 8K: 482/600 vs. 477/466), setting an all-time Axyndra 4B record of <b>933/1,200 (77.8%)</b> (MATH-500 85.2%, AMC 2023 85.0%, AIME 2024 46.7%) and <b>1,488/2,311 (64.4%)</b> on frozen Tier 1 (MBPP+ 74.9% record), beating 14B-SFT by +42 math problems with 5.0&times; lower KL drift than standard SFT.",
             st_abs,
         )]],
        colWidths=[7.06 * inch],
    )
    abs_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#c4b5fd")),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, 0), 8),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 10),
    ]))
    story.append(abs_box)
    story.append(Spacer(1, 10))

    hero_img = ROOT / "figures" / "axyndra_4b_r2_hero_card.png"
    story.append(Image(str(hero_img), width=6.60 * inch, height=3.71 * inch))
    story.append(Paragraph("Figure 1: Headline summary of Axyndra-4B-R2 (Soup) across n = 1,200 confirmation (4,096t + 8,192t) and frozen Tier 1 generalization (n = 2,311, 4,096t, thinking = ON). Zero cloud spend ($0.00).", st_cap))

    story.append(PageBreak())
    story.append(Paragraph("1. Introduction", st_h1))
    story.append(Paragraph(
        "Continuing to post-train an already capable reasoning checkpoint exposes a fundamental stability–plasticity dilemma. Standard finetuning absorbs the new teacher distribution rapidly—driving token-level NLL and perplexity down—while silently eroding previously consolidated reasoning circuits and inflating policy KL drift. Paper #8 established that single-round <b>Catalyzed Finetuning</b> (<i>arXiv:2612.34081</i>) matches or beats Anchor-KL SFT on Qwen3-4B. In Paper #9, we investigate three decisive questions: (i) Can Catalyzed Finetuning iterate cleanly into a second round on a harder multi-domain frontier corpus (<i>OpenFrontier-10K</i>)? (ii) Does the transplant scale &lambda; exhibit a transferable optimum across unrelated architectures and modalities? (iii) Can independently optimized Round-2 Catalyzed and Catalyzed+RLVR checkpoints sharing the same ancestor combine <i>super-additively</i> in weight space?",
        st_body,
    ))

    story.append(Paragraph("2. Experimental Protocol and Zero-Leakage Audits", st_h1))
    story.append(Paragraph("&bull; <b>Round-2 Reasoning Corpus (OpenFrontier-10K):</b> Strictly audited under exact normalized text and 13-gram overlap against MATH-500, AIME 2024, AIME 2025, AMC 2023, GSM8K, HumanEval, MBPP, and sealed Path A splits (26 contaminated rows dropped; <b>overlap_count_after_filter = 0</b>; 9,525 train / 500 held-out; SHA-256 prefix <i>2dfbbd17</i>).", st_bullet))
    story.append(Paragraph("&bull; <b>Cross-Architecture GUI Validation (PC-E003):</b> 50/50 interleaved functional desktop corpus (<i>stage2_combined_functional_v1.jsonl</i>, n = 13,454, overlap = 0 against all 1,581 ScreenSpot-Pro and 1,272 ScreenSpot-v2 items). The 1,281-item ScreenSpot-Pro confirmation split remains strictly sealed.", st_bullet))
    story.append(Paragraph("&bull; <b>Deterministic Evaluation Harness:</b> All math confirmation suites (n = 600 per budget, n = 1,200 combined) and frozen Tier 1 suites (n = 2,311, <i>thinking = ON</i>, 4,096 tokens) run greedy decoding (temperature = 0.0) with strict post-&lt;/think&gt; extraction in vLLM v0.27.1. WikiText-2 perplexity (4K / 16K), 8-probe chat KL vs. R1-Catalyzed, and unseen OpenFrontier-10K NLL (201,230 tokens) are computed in one unified BF16 script (<i>PB-R2-FINAL-UNIFIED-METRICS-4090</i>).", st_bullet))

    story.append(KeepTogether([
        Paragraph("3. Universal &lambda; = 0.75 Optimum and Loss–Capability Dissociation", st_h1),
        Paragraph(
            "Sweeping the Phase C transplant scale &lambda; reveals a sharp inverted-U law peaking identically at <b>&lambda; = 0.75</b> on two unrelated architectures and modalities: <b>Qwen3-4B</b> dense reasoning (<i>think_2048</i>: 115 &rarr; 124 &rarr; 134 &rarr; <b>148</b> &rarr; 100 / 210, unlocking AIME 2024 3/30 at 2,048t and HumanEval 33/35 = 94.3%) and <b>Qwen4-35B-A3B-FP8</b> sparse MoE VLM desktop GUI grounding (<i>ScreenSpot-Pro dev300</i>: 35.33% &rarr; 36.00% &rarr; <b>38.33%</b> &rarr; 35.33%; <i>ScreenSpot-v2 Desktop</i>: 96.11% [&minus;31.6% errors]; <b>3-for-3 retention gate pass</b> with WT2 4K &minus;1.32%, 16K &minus;0.26%, mean KL = 0.0241).",
            st_body,
        ),
    ]))
    story.append(Paragraph(
        "Under an exact matched &lambda; = 0.75 control (identical base R1-Catalyzed, 4,800 OpenFrontier-10K traces, seed 20261224, optimizer, and &lambda; = 0.75), standard SFT (<b>R2-STD-L075</b>) achieves lower OpenFrontier-10K NLL (1.2107 vs. 1.3616) and lower WT2 16K PPL (15.57 vs. 18.57)—yet suffers catastrophic forgetting, dropping to <b>740/1,200 (61.7%, &minus;145 vs. R1)</b> with 2.3&times; higher chat KL drift (0.2576 vs. 0.1106). <b>R2-CAT-L075</b> sweeps all 8/8 confirmation cells (<b>899/1,200 = 74.9%, +159 / +13.3 pp</b>) and leads Tier 1 by +37 items (1,472 vs. 1,435).",
        st_body,
    ))

    lam_img = ROOT / "figures" / "paper9_lambda_inverted_u.png"
    story.append(Image(str(lam_img), width=6.65 * inch, height=2.66 * inch))
    story.append(Paragraph("Figure 2: (A) Universal &lambda; = 0.75 inverted-U optimum across dense Qwen3-4B reasoning and sparse FP8 MoE Qwen4-35B-A3B-FP8 VLM grounding. (B) Loss–capability dissociation showing lowest NLL corresponds to a &minus;145 collapse under standard SFT.", st_cap))
    story.append(PageBreak())

    story.append(Paragraph("4. Stackable Verifier RLVR and Super-Additive Weight-Space Synergy", st_h1))
    story.append(Paragraph(
        "Stacking 120 updates of Adaptive-Budget Thinking DAPO/GRPO RLVR directly onto R2-CAT-L075 (<b>PB-R2-CATRLVR-4B</b>, Spark RTX 3090, 51.1% active batch rate, peak VRAM 10.72 GiB) lowers held-out NLL below Step-0 (1.7604 &rarr; 1.7522) with mean KL = 0.000589 (85&times; below our 0.05 guardrail), reaching <b>902/1,200 (75.2%)</b> confirmation (AIME 2024 43.3%, MATH-500 83.6% @ 1,527t) and <b>1,478/2,311 (64.0%)</b> Tier 1.",
        st_body,
    ))
    story.append(Paragraph(
        "Because <b>Axyndra-4B-R2-Cat-L050</b> (Tier 1 champion: 1,497/2,311 = 64.8%, GPQA 34.3%, KL = 0.0226) and <b>Axyndra-4B-R2-CatRLVR</b> share the exact Axyndra-4B-R1-Catalyzed ancestor, we compute an equal FP32 linear average across all 398 tensors (<b>Axyndra-4B-R2</b> = 0.5&middot;L050 + 0.5&middot;CatRLVR). Crucially, the soup is <b>super-additive</b> rather than an interpolation—beating <i>both</i> parents on <i>both</i> token budgets: +32/+15 at 4K (451 vs. 419/436), +5/+16 at 8K (482 vs. 477/466), and <b>+37/+31 combined (933/1,200 = 77.8%)</b>.",
        st_body,
    ))

    # Full 10-model table
    rows = [
        [Paragraph("Model", st_hdr), Paragraph("4K (/600)", st_hdr), Paragraph("8K (/600)", st_hdr), Paragraph("n=1,200 Math", st_hdr), Paragraph("Tier 1 (/2,311)", st_hdr), Paragraph("WT2 16K", st_hdr), Paragraph("KL vs R1", st_hdr)],
        [Paragraph("Base-4B (Qwen3-4B)", st_cell_l), Paragraph("—", st_cell), Paragraph("—", st_cell), Paragraph("721 (60.1%)", st_cell), Paragraph("1,284 (55.6%)", st_cell), Paragraph("—", st_cell), Paragraph("—", st_cell)],
        [Paragraph("Base-14B (Qwen3-14B, 3.5&times;)", st_cell_l), Paragraph("—", st_cell), Paragraph("—", st_cell), Paragraph("768 (64.0%)", st_cell), Paragraph("—", st_cell), Paragraph("—", st_cell), Paragraph("—", st_cell)],
        [Paragraph("R2-STD-L075 (matched std SFT)", st_cell_l), Paragraph("356 (59.3%)", st_cell), Paragraph("384 (64.0%)", st_cell), Paragraph("740 (61.7%)", st_cell), Paragraph("1,435 (62.1%)", st_cell), Paragraph("15.57", st_cell), Paragraph("0.2576", st_cell)],
        [Paragraph("14B-SFT (3.5&times; larger)", st_cell_l), Paragraph("—", st_cell), Paragraph("—", st_cell), Paragraph("891 (74.3%)", st_cell), Paragraph("—", st_cell), Paragraph("—", st_cell), Paragraph("—", st_cell)],
        [Paragraph("R1-Catalyzed", st_cell_l), Paragraph("—", st_cell), Paragraph("—", st_cell), Paragraph("885 (73.8%)", st_cell), Paragraph("1,448 (62.7%)", st_cell), Paragraph("18.62", st_cell), Paragraph("0.0000", st_cell)],
        [Paragraph("4B-R1-RLVR (R1 flagship)", st_cell_l), Paragraph("—", st_cell), Paragraph("—", st_cell), Paragraph("908 (75.7%)", st_cell), Paragraph("1,454 (62.9%)", st_cell), Paragraph("—", st_cell), Paragraph("—", st_cell)],
        [Paragraph("R2-CAT-L075 (zero RLVR)", st_cell_l), Paragraph("439 (73.2%)", st_cell), Paragraph("460 (76.7%)", st_cell), Paragraph("899 (74.9%)", st_cell), Paragraph("1,472 (63.7%)", st_cell), Paragraph("18.57", st_cell), Paragraph("0.1106", st_cell)],
        [Paragraph("R2-CatRLVR (Parent B)", st_cell_l), Paragraph("436 (72.7%)", st_cell), Paragraph("466 (77.7%)", st_cell), Paragraph("902 (75.2%)", st_cell), Paragraph("1,478 (64.0%)", st_cell), Paragraph("18.54", st_cell), Paragraph("0.1099", st_cell)],
        [Paragraph("R2-CAT-L050 (Parent A)", st_cell_l), Paragraph("419 (69.8%)", st_cell), Paragraph("477 (79.5%)", st_cell), Paragraph("896 (74.7%)", st_cell), Paragraph("<b>1,497 (64.8%)</b>", st_cell), Paragraph("<b>18.49</b>", st_cell), Paragraph("<b>0.0226</b>", st_cell)],
        [Paragraph("<b>Axyndra-4B-R2 (Soup &starf;)</b>", st_cell_l), Paragraph("<b>451 (75.2%)</b>", st_cell), Paragraph("<b>482 (80.3%)</b>", st_cell), Paragraph("<b>933 (77.8%)</b>", st_cell), Paragraph("<b>1,488 (64.4%)</b>", st_cell), Paragraph("18.51", st_cell), Paragraph("0.0517", st_cell)],
    ]
    tbl = Table(rows, colWidths=[1.95 * inch, 0.85 * inch, 0.85 * inch, 1.00 * inch, 1.05 * inch, 0.68 * inch, 0.68 * inch])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), INK),
        ("ROWBACKGROUNDS", (0, 1), (-1, -2), [colors.white, ROW_ALT]),
        ("BACKGROUND", (0, -1), (-1, -1), LIGHT_BG),
        ("GRID", (0, 0), (-1, -1), 0.45, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8),
    ]))
    story.append(KeepTogether([tbl, Paragraph("Table 1: Complete 10-model comparison across n = 1,200 math confirmation, frozen Tier 1 (n = 2,311, 4,096t), WikiText-2 16K PPL, and held-out 8-probe chat KL drift versus R1-Catalyzed.", st_cap)]))

    par_img = ROOT / "figures" / "paper9_r2_pareto_frontier.png"
    story.append(Image(str(par_img), width=4.30 * inch, height=2.16 * inch))
    story.append(Paragraph("Figure 3: Round-2 Pareto frontier comparing held-out chat KL drift against frozen Tier 1 accuracy (n = 2,311), highlighting the super-additive Axyndra-4B-R2 Soup inside the low-drift sweet spot (KL &lt; 0.08).", st_cap))

    story.append(Paragraph("5. Limitations, Honest Negatives, and Artifacts", st_h1))
    story.append(Paragraph("&bull; <b>Short-budget <i>think_2048</i> trade-off:</b> Axyndra-4B-R2 (Soup) uses slightly longer derivations (1,508t vs. 1,061t for R2-CatRLVR), scoring 131/210 (62.4%) at 2,048t compared to R2-CAT-L075 (148/210 = 70.5%) and R2-CatRLVR (147/210 = 70.0%). All three Round-2 checkpoints are released together so practitioners can select sprint versus flagship reasoning depth.", st_bullet))
    story.append(Paragraph("&bull; <b>Evaluation scope:</b> Reported numbers use deterministic single-seed greedy decoding (temperature = 0.0); multi-seed variance and pass@k remain future work.", st_bullet))
    story.append(Paragraph("&bull; <b>Path C OCR-label negative:</b> GroundCUA 1-word OCR training (PC-E002) regressed ScreenSpot-Pro dev300 to 30.33% at 921K px before functional natural-language instructions (PC-E003) unlocked the 38.33% peak.", st_bullet))
    # Slightly tighter spacing inside Table 1 and Figure 3 so Page 3 is crisp
    story.append(Paragraph("<b>Open Release:</b> All Round-2 weights (Apache-2.0) and immutable benchmark logs are published at <i>https://huggingface.co/Axyndra-Research</i>. References: Wu, Chavan &amp; Raghunathan (2026), <i>Catalyzed Finetuning</i> (arXiv:2612.34081); Aleman (2026), <i>Axyndra Paper #8</i>.", st_bullet))

    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
    print(f"[PDF OK] {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes)")


def build_tar() -> None:
    with tarfile.open(TAR_PATH, "w:gz") as tf:
        tf.add(ROOT / "paper9" / "main.tex", arcname="main.tex")
        for fn in ("axyndra_4b_r2_hero_card.png", "paper9_lambda_inverted_u.png", "paper9_r2_pareto_frontier.png"):
            tf.add(ROOT / "figures" / fn, arcname=f"figures/{fn}")
    print(f"[TAR OK] {TAR_PATH} ({TAR_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_pdf()
    build_tar()
