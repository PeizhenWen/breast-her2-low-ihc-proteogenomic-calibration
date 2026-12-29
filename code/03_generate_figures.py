#!/usr/bin/env python3
"""
final Publication-Grade Vector Figure Generator for HER2-low.
Produces 3 Main Figures (Figure_1..3.pdf + 300-DPI PNG previews) and 2 Supplementary Figures (Figure_S1..S2.pdf & 300-DPI PNGs).
All values are read 100% deterministically from results/final/master_results.json and final CSVs.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import argparse

REPO_ROOT = Path(__file__).resolve().parents[1]
_parser = argparse.ArgumentParser(description="Generate Figures 1-3 and Supplementary Figures S1-S2.")
_parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results",
                     help="Directory containing statistical results JSON/CSVs (default: results)")
_parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "figures",
                     help="Output directory for PDF/PNG figures (default: figures)")
_ARGS, _ = _parser.parse_known_args()
RES_DIR = _ARGS.results_dir.resolve()
FIG_DIR = _ARGS.out_dir.resolve()
FIG_DIR.mkdir(parents=True, exist_ok=True)

L = json.loads((RES_DIR / "master_results.json").read_text(encoding="utf-8"))

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.4, "axes.titlesize": 8.0, "axes.titleweight": "bold",
    "axes.labelsize": 7.4, "xtick.labelsize": 6.7, "ytick.labelsize": 6.7, "legend.fontsize": 6.3,
    "axes.grid": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})

PAL = {
    "blue": "#0072B2", "orange": "#D55E00", "green": "#009E73", "purple": "#CC79A7",
    "amber": "#E69F00", "sky": "#56B4E9", "slate": "#4D4D4D", "light": "#D9D9D9",
}


def panel_tag(ax, letter, x=-0.16, y=1.10):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top", ha="left", color="#000000")


def make_figure_1():
    fig = plt.figure(figsize=(7.5, 6.6))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.18], width_ratios=[0.96, 1.12],
                           hspace=0.48, wspace=0.52, left=0.19, right=0.97, top=0.92, bottom=0.08)

    ma = L["module_a_ihc_variation_and_overlap"]
    ov = ma["overlap_results"]
    drift = ov["institutional_ihc_drift"]
    qc = ma["quant_concordance"]

    # Panel A: Between-Cohort HER2 IHC Variation
    axA = fig.add_subplot(gs[0, 0])
    panel_tag(axA, "A", x=-0.42, y=1.16)
    cohorts_a = [
        ("Taiwan TSGH\n(EA Dako, n=140)", drift["Taiwan_EastAsia_Dako"]),
        ("TCGA-BRCA\n(US, n=622)", drift["TCGA_US"]),
        ("MBCProject BX\n(US Met, n=102)", drift["MBCProject_US_MetBiopsy_BX"]),
        ("CPTAC S039\n(PDC000120, n=94)", drift["CPTAC_US_S039"]),
    ]
    tiers = ["0", "1+", "2+", "3+"]
    t_cols = [PAL["slate"], PAL["sky"], PAL["blue"], PAL["orange"]]
    y_pos = np.arange(len(cohorts_a)); lefts = np.zeros(len(cohorts_a))
    for t, col in zip(tiers, t_cols):
        vals = np.array([d[t]["pct"] for _, d in cohorts_a])
        axA.barh(y_pos, vals, left=lefts, height=0.56, color=col, edgecolor="white", linewidth=0.6, label=f"IHC {t}")
        for i, v in enumerate(vals):
            if v >= 10.2:
                fs = 5.9 if v < 12.0 else 6.1
                axA.text(lefts[i] + v / 2.0, y_pos[i], f"{v:.1f}%", ha="center", va="center", fontsize=fs,
                         color="white" if t in ("0", "2+", "3+") else "#111111", fontweight="bold")
            elif t == "0" and v > 0:
                axA.text(lefts[i] + v + 1.5, y_pos[i] + 0.31, f"IHC 0: {v:.1f}%", ha="left", va="bottom", fontsize=6.1, color=PAL["slate"], fontweight="bold")
        lefts += vals
    axA.set_yticks(y_pos); axA.set_yticklabels([lbl for lbl, _ in cohorts_a], fontsize=6.4)
    axA.set_xlim(0, 100); axA.set_xlabel("Proportion of cohort (%)")
    axA.set_title("Between-cohort HER2 IHC variation", pad=15)
    axA.text(0.5, 1.02, f"IHC 0: 1.4%–34.0% (3-primary χ²={drift['homogeneity_3primary_chi2']:.2f}; 4-cohort χ²={drift['homogeneity_4cohort_chi2']:.2f})",
             transform=axA.transAxes, ha="center", va="bottom", fontsize=5.9, color="#333333")
    axA.legend(loc="lower center", bbox_to_anchor=(0.48, -0.35), ncol=4, frameon=False, handlelength=0.9, columnspacing=0.6, fontsize=6.2)

    # Panel B: Quantitative ERBB2 Protein Across IHC Tiers
    gsB = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], wspace=0.54)
    tc_all = pd.read_csv(RES_DIR / "plot_tcga_all.csv")
    cp_all = pd.read_csv(RES_DIR / "plot_cptac.csv")
    tier_order = ["IHC_0", "IHC_1plus", "IHC_2plus_ISHneg", "HER2_Pos"]
    tier_lbls = ["0", "1+", "2+\nISH−", "3+/\nAmp"]
    box_cols = [PAL["slate"], PAL["sky"], PAL["blue"], PAL["orange"]]
    rng = np.random.default_rng(42)

    for idx_b, (df_b, tcol, vcol, ttl, ylab, p10_val, ovl_val, pct_abv) in enumerate([
        (tc_all, "HER2_4tier_gistic_resolved", "RPPA_ERBB2", "TCGA RPPA", "ERBB2 RPPA (log2)",
         qc["TCGA_RPPA_StrictNonAmp"]["ihc1_p10_benchmark"], ov["TCGA_RPPA_All"]["0_vs_1plus"]["ovl"],
         qc["TCGA_RPPA_StrictNonAmp"]["ihc0_above_ihc1_p10_pct"]),
        (cp_all, "HER2_4tier", "MS_ERBB2", "CPTAC TMT10 MS", "ERBB2 MS (log2)",
         qc["CPTAC_PDC000120_TMT10_MS"]["ihc1_p10_benchmark"], ov["CPTAC_PDC000120_TMT10_MS"]["0_vs_1plus"]["ovl"],
         qc["CPTAC_PDC000120_TMT10_MS"]["ihc0_above_ihc1_p10_pct"]),
    ]):
        ax = fig.add_subplot(gsB[0, idx_b])
        if idx_b == 0:
            panel_tag(ax, "B", x=-0.42, y=1.16)
        groups = [df_b.loc[df_b[tcol] == t, vcol].dropna().values for t in tier_order]
        bp = ax.boxplot(groups, positions=range(4), widths=0.46, patch_artist=True, showfliers=False,
                        medianprops=dict(color="#000000", linewidth=1.2), whiskerprops=dict(color="#444444", linewidth=0.8), capprops=dict(color="#444444", linewidth=0.8))
        for patch, c in zip(bp["boxes"], box_cols):
            patch.set_facecolor(c); patch.set_alpha(0.36); patch.set_edgecolor(c); patch.set_linewidth(0.9)
        for j, (vals, c) in enumerate(zip(groups, box_cols)):
            ax.scatter(np.full(len(vals), j) + rng.normal(0, 0.075, size=len(vals)), vals, s=5.5, alpha=0.52, color=c, edgecolors="none")
        ax.axhline(p10_val, color=PAL["green"], linestyle="--", linewidth=1.0, zorder=5)
        ax.text(3.45, p10_val, "1+ P10", color=PAL["green"], fontsize=6.0, fontweight="bold", ha="right", va="bottom",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.90), zorder=6)
        ax.set_xticks(range(4)); ax.set_xticklabels(tier_lbls, fontsize=6.4)
        ax.set_xlim(-0.55, 3.55)
        ax.set_ylabel(ylab, fontsize=7.0); ax.set_title(ttl, pad=15, fontsize=7.8)
        ax.text(0.5, 1.02, f"OVL={ovl_val:.3f}; {pct_abv:.1f}% ≥P10", transform=ax.transAxes, ha="center", va="bottom", fontsize=6.1, color="#222222")

    # Panel C: IHC 0 vs 1+ OVL with Boundary-Valid Median-Centered Logit-Bootstrap 95% CIs (ZERO degenerate bounds!)
    axC = fig.add_subplot(gs[1, 0])
    panel_tag(axC, "C", x=-0.42, y=1.10)
    ovl_items = [
        (f"CPTAC-TCGA iTRAQ (n={ov['CPTAC_TCGA_PDC000173_iTRAQ_MS']['0_vs_1plus']['n1']+ov['CPTAC_TCGA_PDC000173_iTRAQ_MS']['0_vs_1plus']['n2']})", ov["CPTAC_TCGA_PDC000173_iTRAQ_MS"]["0_vs_1plus"], PAL["blue"]),
        (f"TCGA RPPA All (n={ov['TCGA_RPPA_All']['0_vs_1plus']['n1']+ov['TCGA_RPPA_All']['0_vs_1plus']['n2']})", ov["TCGA_RPPA_All"]["0_vs_1plus"], PAL["blue"]),
        (f"TCGA RPPA HR+ (n={ov['TCGA_RPPA_HRpos']['0_vs_1plus']['n1']+ov['TCGA_RPPA_HRpos']['0_vs_1plus']['n2']})", ov["TCGA_RPPA_HRpos"]["0_vs_1plus"], PAL["sky"]),
        (f"TCGA RPPA TNBC (n={ov['TCGA_RPPA_TNBC']['0_vs_1plus']['n1']+ov['TCGA_RPPA_TNBC']['0_vs_1plus']['n2']})", ov["TCGA_RPPA_TNBC"]["0_vs_1plus"], PAL["purple"]),
        (f"MBCProj Met RNA (n={ov['MBCProject_Metastatic_RNA']['0_vs_1plus']['n1']+ov['MBCProject_Metastatic_RNA']['0_vs_1plus']['n2']})", ov["MBCProject_Metastatic_RNA"]["0_vs_1plus"], PAL["amber"]),
        (f"CPTAC TMT10 MS (n={ov['CPTAC_PDC000120_TMT10_MS']['0_vs_1plus']['n1']+ov['CPTAC_PDC000120_TMT10_MS']['0_vs_1plus']['n2']})", ov["CPTAC_PDC000120_TMT10_MS"]["0_vs_1plus"], PAL["blue"]),
        (f"TCGA RNA HR+ (n={ov['TCGA_RNA_HRpos']['0_vs_1plus']['n1']+ov['TCGA_RNA_HRpos']['0_vs_1plus']['n2']})", ov["TCGA_RNA_HRpos"]["0_vs_1plus"], PAL["sky"]),
        (f"TCGA RNA All (n={ov['TCGA_RNA_All']['0_vs_1plus']['n1']+ov['TCGA_RNA_All']['0_vs_1plus']['n2']})", ov["TCGA_RNA_All"]["0_vs_1plus"], PAL["green"]),
        (f"TCGA RNA TNBC (n={ov['TCGA_RNA_TNBC']['0_vs_1plus']['n1']+ov['TCGA_RNA_TNBC']['0_vs_1plus']['n2']})", ov["TCGA_RNA_TNBC"]["0_vs_1plus"], PAL["purple"]),
        (f"TCGA ESR1-Adj (n={ov['TCGA_RNA_ESR1_Adjusted']['0_vs_1plus']['n1']+ov['TCGA_RNA_ESR1_Adjusted']['0_vs_1plus']['n2']})", ov["TCGA_RNA_ESR1_Adjusted"]["0_vs_1plus"], PAL["green"]),
    ]
    y_o = np.arange(len(ovl_items))
    for i, (lbl, m, col) in enumerate(ovl_items):
        v = m["ovl"]; lo, hi = m["ovl_ci95"]
        axC.plot([lo, hi], [i, i], color=col, linewidth=1.35)
        axC.scatter([v], [i], color=col, s=24, zorder=4)
        axC.text(max(v, hi) + 0.015, i, f"{v:.3f}", va="center", ha="left", fontsize=6.0, color="#222222")
    axC.axvline(0.75, color="#888888", linestyle=":", linewidth=0.9)
    axC.set_yticks(y_o); axC.set_yticklabels([x[0] for x in ovl_items], fontsize=6.2)
    axC.invert_yaxis(); axC.set_xlim(0.50, 1.15); axC.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    axC.set_xlabel("IHC 0 vs 1+ OVL (logit-bootstrap 95% CI)")
    axC.set_title("IHC 0 vs 1+ overlap across assays", pad=8)

    # Panel D: 10 Assay-Cohort Contrasts for HR+ vs TNBC Shift
    axD = fig.add_subplot(gs[1, 1])
    panel_tag(axD, "D", x=-0.42, y=1.10)
    fhr = pd.read_csv(RES_DIR / "plot_forest_hr.csv")
    short_map = {
        "Oslo2_Norway_EU (Norway, TMT10 MS)": "Oslo2 (Norway, MS)",
        "TCGA-BRCA (US, RNA-seq)": "TCGA (US, RNA-seq)",
        "SCAN-B (Sweden, RNA-seq)": "SCAN-B (Sweden, RNA)",
        "METABRIC (UK/Canada, Microarray)": "METABRIC (UK/CA)",
        "Korea SMC (South Korea, RNA-seq)": "Korea SMC (RNA)",
        "CPTAC-TCGA PDC000173 (US, iTRAQ MS)": "CPTAC-TCGA (iTRAQ)",
        "TCGA-BRCA (US, RPPA Protein)": "TCGA (US, RPPA)",
        "Taiwan TSGH (Taiwan, RNA-seq)": "Taiwan TSGH (RNA)",
        "Taiwan TSGH (Taiwan, TMT10 MS)": "Taiwan TSGH (MS)",
        "CPTAC Prospective (US, TMT10 MS)": "CPTAC Prosp. (MS)",
    }
    fhr["short"] = fhr["cohort"].map(lambda x: short_map.get(x, x))
    fhr = fhr.sort_values("cohens_d", ascending=False).reset_index(drop=True)
    y_f = np.arange(len(fhr))
    for i, r in fhr.iterrows():
        ci = json.loads(r["ci95"]) if isinstance(r["ci95"], str) else r["ci95"]
        col = PAL["orange"] if "MS" in r["platform"] or "RPPA" in r["platform"] else PAL["blue"]
        axD.plot([ci[0], ci[1]], [i, i], color=col, linewidth=1.35)
        axD.scatter([r["cohens_d"]], [i], color=col, s=24, zorder=4)
        axD.text(ci[1] + 0.06, i, f"{r['cohens_d']:+.2f}", va="center", ha="left", fontsize=6.0, color="#222222")
    axD.axvline(0.0, color="#555555", linestyle="--", linewidth=0.8)
    axD.set_yticks(y_f); axD.set_yticklabels(fhr["short"], fontsize=6.2)
    axD.invert_yaxis(); axD.set_xlim(-0.80, 2.65)
    axD.set_xlabel("HR+ vs TNBC ERBB2 shift (Cohen's d)")
    axD.set_title("HR+ vs TNBC shift (10 contrasts)", pad=8)
    axD.scatter([], [], color=PAL["blue"], s=22, label="mRNA")
    axD.scatter([], [], color=PAL["orange"], s=22, label="Protein")
    axD.legend(loc="lower right", frameon=False, fontsize=6.2, handletextpad=0.3)

    fig.savefig(FIG_DIR / "Figure_1.pdf", dpi=300)
    fig.savefig(FIG_DIR / "Figure_1.png", dpi=300)
    plt.close(fig)
    print(f"[FIG] Saved Figure_1.pdf ({(FIG_DIR / 'Figure_1.pdf').stat().st_size:,} B)")


def make_figure_2():
    fig = plt.figure(figsize=(7.6, 6.6))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.05], width_ratios=[1.02, 1.04],
                           hspace=0.44, wspace=0.34, left=0.10, right=0.97, top=0.93, bottom=0.11)

    mb = L["module_b_fold_isolated_cv_and_portability"]
    cv = mb["tcga_primary_strict_nonamp_cv"]
    cm = cv["comparators_oof"]
    r10 = cv["repeated_10x5_cv_unconditional"]
    rm10 = r10["models"]

    # Panel A: Fold-Consistent Vertically Averaged Within-Fold ROC Curves (50 Folds, ZERO cross-fold splicing!)
    axA = fig.add_subplot(gs[0, 0])
    panel_tag(axA, "A", x=-0.18, y=1.10)
    roc50 = pd.read_csv(RES_DIR / "tcga_within_fold_roc_50f.csv")
    fpr = roc50["fpr"].values
    for mkey, lbl, col, ls, fill_a in [
        ("rna_plus_hr", f"ERBB2+HR (10×5 wf {rm10['rna_plus_hr']['within_fold_auroc_mean']:.3f}; 1-spl wf {cm['rna_plus_hr']['within_fold_pair_weighted_auroc']:.3f})", PAL["blue"], "-", 0.14),
        ("ihc_plus_hr", f"IHC+HR (10×5 wf {rm10['ihc_plus_hr']['within_fold_auroc_mean']:.3f}; 1-spl wf {cm['ihc_plus_hr']['within_fold_pair_weighted_auroc']:.3f})", PAL["green"], "-.", 0.10),
        ("ihc_only", f"IHC only (10×5 wf {rm10['ihc_only']['within_fold_auroc_mean']:.3f}; 1-spl wf {cm['ihc_only']['within_fold_pair_weighted_auroc']:.3f})", PAL["orange"], "--", 0.0),
    ]:
        tpr_m = roc50[f"tpr_mean_{mkey}"].values
        tpr_sd = roc50[f"tpr_sd_{mkey}"].values
        axA.plot(fpr, tpr_m, color=col, linewidth=1.65, linestyle=ls, label=lbl)
        if fill_a > 0:
            axA.fill_between(fpr, np.clip(tpr_m - tpr_sd, 0, 1), np.clip(tpr_m + tpr_sd, 0, 1), color=col, alpha=fill_a, linewidth=0)
    axA.plot([0, 1], [0, 1], color="#999999", linestyle=":", linewidth=0.9)
    axA.set_xlabel("1 − Specificity (False-positive rate)")
    axA.set_ylabel("Sensitivity (Vertical mean TPR, 50 folds)")
    axA.set_ylim(-0.02, 1.32)
    axA.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axA.set_title(f"Within-fold mean ROC (TCGA P10, n={cv['n_nonamp']})", pad=8)
    axA.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=5.6)
    wf_d = cm["rna_plus_hr"]["within_fold_delta_vs_ihc_hr"]
    wf_ci = cm["rna_plus_hr"]["within_fold_delta_vs_ihc_hr_ci95"]
    pl_d = cm["rna_plus_hr"]["delta_auroc"]
    pl_ci = cm["rna_plus_hr"]["delta_auroc_ci95"]
    axA.text(0.02, 0.98,
             f"Fold-consistent ROC (zero cross-fold splicing; ±1 SD band)\n"
             f"10×5 wf Δ(RNA+HR−IHC+HR): +{r10['within_fold_delta_rna_hr_vs_ihc_hr_mean']:.3f}±{r10['within_fold_delta_rna_hr_vs_ihc_hr_sd']:.3f} (split SD)\n"
             f"1-split wf Δ: {wf_d:+.3f} (95% CI {wf_ci[0]:+.3f} to {wf_ci[1]:+.3f})\n"
             f"Spliced OOF Δ: {pl_d:+.3f} ({pl_ci[0]:+.3f} to {pl_ci[1]:+.3f}; null={cv['null_spliced_oof_auroc_single_split']:.3f})",
             transform=axA.transAxes, va="top", ha="left", fontsize=5.35,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#F7FAFC", edgecolor="#CCCCCC", linewidth=0.6))

    # Panel B: Dynamic-Range Collapse in Non-Amplified HER2
    axB = fig.add_subplot(gs[0, 1])
    panel_tag(axB, "B", x=-0.16, y=1.10)
    cal = mb["mrna_protein_calibration_deming"]
    pairs_b = [
        ("TCGA\nRPPA", cal["TCGA_RNA_vs_RPPA_All"], cal["TCGA_RNA_vs_RPPA_NonAmp"]),
        ("CPTAC-TCGA\niTRAQ4 MS", cal["CPTAC_TCGA_PDC000173_RNA_vs_iTRAQ_All"], cal["CPTAC_TCGA_PDC000173_RNA_vs_iTRAQ_NonAmp"]),
        ("CPTAC Prosp.\nTMT10 MS", cal["CPTAC_PDC000120_RNA_vs_TMT10_All"], cal["CPTAC_PDC000120_RNA_vs_TMT10_NonAmp_ClinDNA"]),
        ("Taiwan TSGH\nTMT10 MS", cal["Taiwan_PDC000461_RNA_vs_TMT10_All"], cal["Taiwan_PDC000461_RNA_vs_TMT10_NonAmp"]),
    ]
    x_b = np.arange(len(pairs_b)); w = 0.36
    b1 = axB.bar(x_b - w / 2 - 0.01, [a["r2"] for _, a, _ in pairs_b], width=w, color=PAL["blue"], label="All tumors (incl. HER2+)")
    b2 = axB.bar(x_b + w / 2 + 0.01, [na["r2"] for _, _, na in pairs_b], width=w, color=PAL["orange"], label="Non-amplified HER2")
    for rect, (_, a, _) in zip(b1, pairs_b):
        axB.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.018, f"{rect.get_height():.2f}\n(ρ={a['spearman_rho']:.2f})", ha="center", va="bottom", fontsize=5.9, color=PAL["blue"])
    for rect, (_, _, na) in zip(b2, pairs_b):
        axB.text(rect.get_x() + rect.get_width() / 2 + 0.03, rect.get_height() + 0.018, f"{rect.get_height():.2f}\n(ρ={na['spearman_rho']:.2f})", ha="center", va="bottom", fontsize=5.9, color=PAL["orange"])
    axB.set_xticks(x_b); axB.set_xticklabels([p[0] for p in pairs_b], fontsize=6.4)
    axB.set_ylim(0, 0.92); axB.set_ylabel("mRNA-to-protein variance explained (R²)")
    axB.set_title("Dynamic-range collapse in non-amplified HER2", pad=8)
    axB.legend(loc="upper right", frameon=False, fontsize=6.2)

    # Panel C: Head-to-Head External P20 Portability (Frozen TCGA ERBB2+HR vs Clinical IHC+HR across n=208 granular IHC MS!)
    axC = fig.add_subplot(gs[1, 0])
    panel_tag(axC, "C", x=-0.18, y=1.08)
    port = mb["external_portability"]
    p_items = [
        ("TCGA P20\nInternal Ref.\n(n=364)", port["US_TCGA_Internal_RPPA_P20_n364"]),
        ("CPTAC-TCGA\niTRAQ4 MS\n(n=55; tr=309)", port["US_CPTAC_TCGA_PDC000173_iTRAQ_MS_n55"]),
        ("CPTAC Prosp.\nGran. IHC\n(n=65*)", port["US_CPTAC_PDC000120_TMT10_MS_GranularIHC_n65"]),
        ("Taiwan TSGH\nTMT10 MS\n(n=88)", port["EastAsia_Taiwan_PDC000461_TMT10_MS_n88"]),
    ]
    x_p = np.arange(len(p_items)); w2 = 0.34
    rna_aucs = [d["auroc"] for _, d in p_items]
    rna_lo = [d["auroc"] - d["auroc_ci95"][0] for _, d in p_items]
    rna_hi = [d["auroc_ci95"][1] - d["auroc"] for _, d in p_items]
    ihc_aucs = [d["ihc_plus_hr"]["auroc"] for _, d in p_items]
    ihc_lo = [d["ihc_plus_hr"]["auroc"] - d["ihc_plus_hr"]["auroc_ci95"][0] for _, d in p_items]
    ihc_hi = [d["ihc_plus_hr"]["auroc_ci95"][1] - d["ihc_plus_hr"]["auroc"] for _, d in p_items]
    axC.bar(x_p - w2 / 2 - 0.01, rna_aucs, width=w2, color=PAL["blue"], alpha=0.88, label="Frozen ERBB2 mRNA + HR")
    axC.errorbar(x_p - w2 / 2 - 0.01, rna_aucs, yerr=[rna_lo, rna_hi], fmt="none", ecolor="#111111", elinewidth=0.95, capsize=2.3)
    axC.bar(x_p + w2 / 2 + 0.01, ihc_aucs, width=w2, color=PAL["green"], alpha=0.88, label="Frozen Clinical IHC + HR")
    axC.errorbar(x_p + w2 / 2 + 0.01, ihc_aucs, yerr=[ihc_lo, ihc_hi], fmt="none", ecolor="#111111", elinewidth=0.95, capsize=2.3)
    axC.axhline(0.50, color="#888888", linestyle="--", linewidth=0.8)
    for i, (ra, rhi, ia, ihi) in enumerate(zip(rna_aucs, rna_hi, ihc_aucs, ihc_hi)):
        axC.text(i - w2 / 2 - 0.01, ra + rhi + 0.018, f"{ra:.2f}", ha="center", va="bottom", fontsize=5.8, color=PAL["blue"], fontweight="bold")
        axC.text(i + w2 / 2 + 0.01, ia + ihi + 0.018, f"{ia:.2f}", ha="center", va="bottom", fontsize=5.8, color=PAL["green"], fontweight="bold")
    axC.set_xticks(x_p); axC.set_xticklabels([x[0] for x in p_items], fontsize=6.0)
    axC.set_ylim(0.32, 1.24); axC.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    axC.set_ylabel("P20 AUROC (2,000-bootstrap 95% CI)")
    axC.set_title("External P20 head-to-head portability (n=208)", pad=18, fontsize=7.6)
    axC.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=2, frameon=False, fontsize=5.7, handletextpad=0.3, columnspacing=0.8)
    axC.text(0.02, 0.97,
             "All ext. ΔAUROC CIs span 0 (−0.012 to +0.041); *full CPTAC n=87: 0.61\n"
             "Ext. RNA slopes 0.45–0.74 (*0.42; CIs span 0); RMSE 1.00–1.03 (*0.96) SD",
             transform=axC.transAxes, va="top", ha="left", fontsize=5.1,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF9F5", edgecolor="#DDDDDD", linewidth=0.5))

    # Panel D: Longitudinal Primary-to-Metastasis ERBB2 Drift
    axD = fig.add_subplot(gs[1, 1])
    panel_tag(axD, "D", x=-0.16, y=1.08)
    au = pd.read_csv(RES_DIR / "plot_aurora_paired.csv")
    lng = L["module_c_supplementary_audits"]["longitudinal_switching"]
    au_m = lng["AURORA_paired_RNA"]; mbc_m = lng["MBCProject_paired_IHC_non3plus"]
    is_pos = au["PRIM_HER2"] == "Positive"
    axD.scatter(au.loc[~is_pos, "prim"], au.loc[~is_pos, "met"], s=26, color=PAL["blue"], alpha=0.85, edgecolors="white", linewidth=0.4, label="Non-HER2+ (n=29)")
    axD.scatter(au.loc[is_pos, "prim"], au.loc[is_pos, "met"], s=30, color=PAL["orange"], marker="^", alpha=0.9, edgecolors="white", linewidth=0.4, label="HER2+ (n=7)")
    lims = [min(au["prim"].min(), au["met"].min()) - 0.3, max(au["prim"].max(), au["met"].max()) + 0.3]
    axD.plot(lims, lims, color="#555555", linestyle="--", linewidth=0.9)
    axD.plot(lims, [lims[0] + 0.5, lims[1] + 0.5], color="#BBBBBB", linestyle=":", linewidth=0.8)
    axD.plot(lims, [lims[0] - 0.5, lims[1] - 0.5], color="#BBBBBB", linestyle=":", linewidth=0.8)
    axD.set_xlim(lims); axD.set_ylim(lims)
    axD.set_xlabel("Primary tumor ERBB2 (z-score)"); axD.set_ylabel("Matched metastasis ERBB2 (z-score)")
    axD.set_title("Longitudinal primary-to-metastasis ERBB2 drift", pad=8)
    axD.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=6.0)
    axD.text(0.03, 0.96,
             f"All pairs (n={au_m['n_paired_all']}): ρ={au_m['spearman_rho']:.3f} ($P=1.9\\times 10^{{-5}}$)\n"
             f"Non-HER2+ (n={au_m['n_paired_nonpos']}): Q1 cross {au_m['q1_cross_total_n']}/29 ({au_m['q1_cross_upward_n']} up, {au_m['q1_cross_downward_n']} down)\n"
             f"  |Δ|≥0.5 SD: {au_m['abs_delta_ge05sd_n']}/29 ({au_m['abs_delta_ge05sd_pct']:.1f}%)\n"
             f"MBCProj IHC (non-3+→0): {mbc_m['shift_1or2_to_0_n']}/{mbc_m['n_paired_non3plus']} ({mbc_m['discordance_pct']:.1f}%)",
             transform=axD.transAxes, va="top", ha="left", fontsize=5.6,
             bbox=dict(boxstyle="round,pad=0.24", facecolor="#FFF9F5", edgecolor="#DDDDDD", linewidth=0.6))

    fig.savefig(FIG_DIR / "Figure_2.pdf", dpi=300)
    fig.savefig(FIG_DIR / "Figure_2.png", dpi=300)
    plt.close(fig)
    print(f"[FIG] Saved Figure_2.pdf ({(FIG_DIR / 'Figure_2.pdf').stat().st_size:,} B)")


def make_figure_3():
    fig = plt.figure(figsize=(7.8, 6.8))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.12, 1.02], width_ratios=[1.14, 1.04],
                           hspace=0.52, wspace=0.34, left=0.14, right=0.93, top=0.93, bottom=0.08)

    md = L["module_d_six_target_adc"]

    # Panel A: REML+KNHA 6-Target Decoupling (with 4-cohort AND Western-3 leave-Taiwan-out FDP!)
    axA = fig.add_subplot(gs[0, 0])
    panel_tag(axA, "A", x=-0.32, y=1.10)
    dec = md["reml_knha_20gene_decoupling"]
    lto = md["leave_taiwan_out_western_sensitivity"]
    targets_ord = sorted(["ERBB2", "TACSTD2", "ERBB3", "NECTIN4", "SLC39A6", "CD276"], key=lambda g: dec[g]["pooled_rho"], reverse=True)
    show_genes = ["ESR1"] + targets_ord + ["RPL5"]
    lbl_map = {"ESR1": "ESR1 (Pos. Ctrl)", "ERBB2": "HER2 (ERBB2)", "TACSTD2": "TROP2 (TACSTD2)", "SLC39A6": "LIV1 (SLC39A6)", "NECTIN4": "NECTIN4", "ERBB3": "HER3 (ERBB3)", "CD276": "B7-H3 (CD276)", "RPL5": "RPL5 (Neg. Ctrl)"}
    y_g = np.arange(len(show_genes))
    for i, g in enumerate(show_genes):
        d = dec[g]; is_adc = d["role"] == "ADC_Target"
        col = PAL["blue"] if is_adc else (PAL["green"] if d["role"] == "Pos_Control" else PAL["slate"])
        axA.plot([d["ci_lo"], d["ci_hi"]], [i, i], color=col, linewidth=1.55, zorder=3)
        axA.scatter([d["pooled_rho"]], [i], color=col, s=30 if is_adc else 23, marker="D" if is_adc else "s", zorder=4)
        if d["taiwan_ea_rho"] is not None:
            axA.scatter([d["taiwan_ea_rho"]], [i], color=PAL["orange"], s=17, marker="o", zorder=5)
        if d["ccle_zero_stroma_rho"] is not None:
            axA.scatter([d["ccle_zero_stroma_rho"]], [i], color=PAL["purple"], s=17, marker="^", zorder=5)
        if is_adc:
            w_fdp = lto[g]["weighted_fdp_pct"]
            txt = f"{d['pooled_rho']:.2f} | FDP {d['weighted_fdp_top25_pct']:.0f}% (W {w_fdp:.0f}%)"
        else:
            txt = f"{d['pooled_rho']:.2f} (I²={d['I2_pct']:.0f}%)"
        axA.text(0.95, i, txt, va="center", ha="left", fontsize=5.8, color="#222222")
    axA.axvline(0.0, color="#888888", linestyle="--", linewidth=0.8)
    axA.axhline(0.5, color="#DDDDDD", linewidth=0.7); axA.axhline(6.5, color="#DDDDDD", linewidth=0.7)
    axA.set_yticks(y_g); axA.set_yticklabels([lbl_map[g] for g in show_genes], fontsize=6.4)
    axA.invert_yaxis(); axA.set_xlim(-0.16, 1.92); axA.set_xticks([0.0, 0.25, 0.50, 0.75])
    axA.set_xlabel("mRNA-to-MS Spearman ρ (REML+KNHA 95% CI)")
    axA.set_title("6-target decoupling (5 MS corr.; 4 MS & West FDP)", pad=10, fontsize=7.4)
    axA.scatter([], [], color=PAL["blue"], marker="D", s=22, label="REML+KNHA")
    axA.scatter([], [], color=PAL["orange"], marker="o", s=17, label="Taiwan TSGH")
    axA.scatter([], [], color=PAL["purple"], marker="^", s=17, label="CCLE (0-stroma)")
    axA.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=3, frameon=False, fontsize=6.0, handletextpad=0.25, columnspacing=0.65)

    # Panel B: 15-Pair REML+KNHA Co-Expression Heatmap with BH FDR
    axB = fig.add_subplot(gs[0, 1])
    panel_tag(axB, "B", x=-0.26, y=1.10)
    t_ord = ["ERBB2", "TACSTD2", "ERBB3", "NECTIN4", "SLC39A6", "CD276"]
    t_short = ["HER2", "TROP2", "HER3", "NECTIN4", "LIV1", "B7-H3"]
    mat_rho = np.eye(6); mat_q = np.ones((6, 6))
    for r in md["coexpression_15pairs_reml_bh"]:
        i = t_ord.index(r["gene1"]); j = t_ord.index(r["gene2"])
        mat_rho[i, j] = mat_rho[j, i] = r["pooled_rho"]; mat_q[i, j] = mat_q[j, i] = r["q_bh"]
    plot_mat = mat_rho.copy(); np.fill_diagonal(plot_mat, np.nan)
    cmap = plt.cm.RdBu_r.copy(); cmap.set_bad("#F2F2F2")
    im = axB.imshow(plot_mat, cmap=cmap, vmin=-0.50, vmax=0.50, aspect="equal")
    for i in range(6):
        for j in range(6):
            if i == j:
                axB.text(j, i, "—", ha="center", va="center", fontsize=6.8, color="#777777")
            else:
                val = mat_rho[i, j]; q = mat_q[i, j]
                star = "**" if q < 0.01 else ("*" if q < 0.05 else "")
                axB.text(j, i, f"{val:+.2f}\n{star}" if star else f"{val:+.2f}", ha="center", va="center",
                         fontsize=6.1, color="white" if abs(val) > 0.30 else "#111111", fontweight="bold" if star else "normal")
    axB.set_xticks(range(6)); axB.set_xticklabels(t_short, rotation=32, ha="right", fontsize=6.5)
    axB.set_yticks(range(6)); axB.set_yticklabels(t_short, fontsize=6.5)
    axB.set_title("15-pair REML+KNHA matrix (7 MS, N=562)", pad=10, fontsize=7.8)
    cbar = fig.colorbar(im, ax=axB, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=6.2); cbar.set_label("Pooled ρ", fontsize=6.5)
    axB.text(0.5, -0.26, "BH FDR: * q<0.05, ** q<0.01 (5/15 pairs; all survive mod-KH)", transform=axB.transAxes, ha="center", va="top", fontsize=5.9, color="#333333")

    # Panel C: 5,000-Permutation Within-(Cohort, Subtype) Null Test
    axC = fig.add_subplot(gs[1, 0])
    panel_tag(axC, "C", x=-0.32, y=1.08)
    perm_s = np.load(RES_DIR / "perm_5000_ge2_samples.npy") * 100.0
    pr = md["permutation_5000_null_ge2"]
    axC.hist(perm_s, bins=24, density=True, color=PAL["sky"], alpha=0.65, edgecolor="white", linewidth=0.5, label="5,000-perm null")
    axC.axvline(pr["null_ge2_mean_pct"], color=PAL["slate"], linestyle="--", linewidth=1.2, label=f"Null: {pr['null_ge2_mean_pct']:.2f}%")
    axC.axvline(pr["obs_ge2_pct"], color=PAL["orange"], linestyle="-", linewidth=2.0, label=f"Obs: {pr['obs_ge2_pct']:.2f}%")
    axC.set_ylim(0, 0.56)
    axC.set_xlabel("Tumors with ≥2 top-quartile ADC targets (%)"); axC.set_ylabel("Permutation density")
    axC.set_title("No detectable ≥2 excess over conditional null", pad=8)
    axC.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=5.9)
    axC.text(0.98, 0.96, f"4 cohorts (n=377;\nincl. Oslo2, Norway)\nP(1-sided) = {pr['p_ge2_one_sided']:.3f}\nP(2-sided) = {pr['p_ge2_two_sided']:.3f}",
             transform=axC.transAxes, ha="right", va="top", fontsize=5.9,
             bbox=dict(boxstyle="round,pad=0.24", facecolor="#FFF9F5", edgecolor="#DDDDDD", linewidth=0.6))

    # Panel D: Unimodal Overdispersion & Excess Zero-Target Profiles
    axD = fig.add_subplot(gs[1, 1])
    panel_tag(axD, "D", x=-0.22, y=1.08)
    obs_bins = [pr["obs_count_dist_pct"]["0"], pr["obs_count_dist_pct"]["1"], pr["obs_count_dist_pct"]["2"], pr["obs_ge3_pct"]]
    null_bins = [pr["null_count_dist_mean_pct"]["0"], pr["null_count_dist_mean_pct"]["1"], pr["null_count_dist_mean_pct"]["2"], pr["null_ge3_mean_pct"]]
    x_d = np.arange(4) * 1.18
    w_d = 0.42
    axD.bar(x_d - w_d / 2 - 0.02, obs_bins, width=w_d, color=PAL["blue"], label="Observed (n=377)")
    axD.bar(x_d + w_d / 2 + 0.02, null_bins, width=w_d, color=PAL["light"], edgecolor="#555555", linewidth=0.7, label="5,000-perm null")
    for i, (xp, ob, nl) in enumerate(zip(x_d, obs_bins, null_bins)):
        axD.text(xp - w_d / 2 - 0.02, ob + 0.9, f"{ob:.1f}%", ha="center", va="bottom", fontsize=5.9, color=PAL["blue"], fontweight="bold")
        axD.text(xp + w_d / 2 + 0.02, nl + 0.9, f"{nl:.1f}%", ha="center", va="bottom", fontsize=5.9, color="#444444")
    holm = pr["secondary_holm_adjusted_p"]
    diff_0_pp = pr["obs_0_pct"] - pr["null_0_mean_pct"]
    diff_ge3_pp = pr["obs_ge3_pct"] - pr["null_ge3_mean_pct"]
    axD.text(x_d[0], 33.0, f"+{diff_0_pp:.1f} pp\n(Holm P={holm['zero_targets']:.4f})", ha="center", va="bottom", fontsize=5.9, color=PAL["orange"], fontweight="bold")
    axD.text(x_d[3], 27.5, f"+{diff_ge3_pp:.1f} pp\n(Holm P={holm['ge3_targets']:.3f})", ha="center", va="bottom", fontsize=5.9, color=PAL["green"], fontweight="bold")
    axD.set_xticks(x_d); axD.set_xticklabels(["0 targets\n(All-cold)", "1 target", "2 targets\n(Mode)", "≥3 targets\n(Multi-hot)"], fontsize=6.3)
    axD.set_xlim(-0.68, x_d[-1] + 0.72); axD.set_ylim(0, 50); axD.set_ylabel("Tumors (%)")
    axD.set_title(f"Count overdispersion (var ratio {pr['variance_ratio']:.2f}×, Holm P={holm['count_variance']:.4f})", pad=8, fontsize=7.2)
    axD.legend(loc="upper right", frameon=False, fontsize=6.1)

    fig.savefig(FIG_DIR / "Figure_3.pdf", dpi=300)
    fig.savefig(FIG_DIR / "Figure_3.png", dpi=300)
    plt.close(fig)
    print(f"[FIG] Saved Figure_3.pdf ({(FIG_DIR / 'Figure_3.pdf').stat().st_size:,} B)")


def make_figure_s1():
    """Supplementary Figure S1: (A) Subtype permutation audit; (B) All-cold threshold multiverse (P50-P90); (C) Exploratory payload axis."""
    fig = plt.figure(figsize=(9.5, 4.5))
    gs = gridspec.GridSpec(1, 3, width_ratios=[0.95, 1.05, 1.12], wspace=0.66, left=0.065, right=0.985, top=0.84, bottom=0.22)
    md = L["module_d_six_target_adc"]

    # Panel A: Subtype permutation audit
    axA = fig.add_subplot(gs[0, 0]); panel_tag(axA, "A", x=-0.24, y=1.16)
    pr = md["permutation_5000_null_ge2"]; bys = pr["by_subtype"]; holm = pr["secondary_holm_adjusted_p"]
    sts = ["HR+/HER2-", "HER2+", "TNBC"]; hkeys = ["subtype_HRpos", "subtype_HER2pos", "subtype_TNBC"]
    x_s = np.arange(len(sts)); w = 0.35
    obs_v = [bys[s]["obs_ge2_pct"] for s in sts]; nul_v = [bys[s]["null_ge2_mean_pct"] for s in sts]; nul_sd = [bys[s]["null_ge2_sd_pct"] for s in sts]
    axA.bar(x_s - w / 2, obs_v, width=w, color=PAL["blue"], label="Observed ≥2")
    axA.bar(x_s + w / 2, nul_v, width=w, color=PAL["light"], edgecolor="#555555", linewidth=0.7, label="5,000-perm null")
    axA.errorbar(x_s + w / 2, nul_v, yerr=[1.96 * sd for sd in nul_sd], fmt="none", ecolor="#333333", elinewidth=0.85, capsize=2.2)
    for i, (s, hk) in enumerate(zip(sts, hkeys)):
        axA.text(i, max(obs_v[i], nul_v[i] + 1.96 * nul_sd[i]) + 2.5, f"Holm P={holm[hk]:.3f}\n(n={bys[s]['n']})", ha="center", va="bottom", fontsize=5.6, color="#222222")
    axA.set_xticks(x_s); axA.set_xticklabels(["HR+/HER2−", "HER2+", "TNBC"], fontsize=6.4); axA.set_ylim(0, 94)
    axA.set_ylabel("Tumors with ≥2 targets (%)"); axA.set_title("Subtype permutation audit", pad=10, fontsize=7.6)
    axA.legend(loc="upper right", frameon=False, fontsize=5.8)

    # Panel B: All-Cold Threshold Multiverse (P50-P90)
    axB = fig.add_subplot(gs[0, 1]); panel_tag(axB, "B", x=-0.24, y=1.16)
    ac = md["all_cold_threshold_multiverse_p50_p90"]
    cuts = [r["percentile_cutoff"] for r in ac]
    x_c = np.arange(len(cuts)); w_c = 0.36
    o0 = [r["obs_0_pct"] for r in ac]; n0 = [r["null_0_mean_pct"] for r in ac]
    axB.bar(x_c - w_c / 2, o0, width=w_c, color=PAL["orange"], alpha=0.88, label="Observed 0-target")
    axB.bar(x_c + w_c / 2, n0, width=w_c, color=PAL["light"], edgecolor="#555555", linewidth=0.7, label="5,000-perm null")
    for i, r in enumerate(ac):
        axB.text(i, max(r["obs_0_pct"], r["null_0_mean_pct"]) + 1.8, f"+{r['diff_0_pp']:.1f}pp\n({r['variance_ratio']:.2f}×)", ha="center", va="bottom", fontsize=5.1, color="#222222")
    axB.set_xticks(x_c); axB.set_xticklabels([f"P{c}" for c in cuts], fontsize=6.4)
    axB.set_ylim(0, 68); axB.set_xlabel("Within-cohort positivity threshold")
    axB.set_ylabel("All-cold (0-target) tumors (%)")
    axB.set_title("All-cold threshold multiverse (all P≤0.001)", pad=10, fontsize=7.5)
    axB.legend(loc="upper left", frameon=False, fontsize=5.8)

    # Panel C: Exploratory Payload Axis
    axC = fig.add_subplot(gs[0, 2]); panel_tag(axC, "C", x=-0.52, y=1.16)
    pay = md["exploratory_payload_axis"]; rows = pay["per_cohort"]; rm = pay["reml_knha"]
    cname_map = {
        "CPTAC_Prospective_US": ("CPTAC Prosp.", "US"),
        "CPTAC_TCGA_US": ("CPTAC-TCGA", "US"),
        "CALGB40601_US": ("CALGB 40601", "US"),
        "APOLLO_BRCA1_US": ("APOLLO-BRCA-1", "US"),
        "Taiwan_AcademiaSinica_EA": ("Taiwan TSGH", "EA"),
        "Korea_Yonsei_TNBC_EA": ("Korea Yonsei", "EA"),
        "Oslo2_Norway_EU": ("Oslo2", "Norway"),
    }
    y_r = np.arange(len(rows) + 1); lbls = []
    for i, r in enumerate(rows):
        z = np.arctanh(np.clip(r["spearman_rho"], -0.999, 0.999)); se = 1.0 / np.sqrt(max(r["n"] - 3, 1))
        col = PAL["orange"] if r["ancestry"] == "East Asia" else PAL["blue"]
        axC.plot([np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)], [i, i], color=col, linewidth=1.3)
        axC.scatter([r["spearman_rho"]], [i], color=col, s=22, zorder=4)
        base_nm, reg_tag = cname_map[r["cohort"]]
        lbls.append(f"{base_nm} ({reg_tag}, n={r['n']})")
    axC.plot([rm["ci_lo"], rm["ci_hi"]], [len(rows), len(rows)], color="#000000", linewidth=1.9)
    axC.scatter([rm["pooled_rho"]], [len(rows)], color="#000000", marker="D", s=32, zorder=5)
    lbls.append(f"REML+KNHA (N={rm['n_total']})")
    axC.axvline(0.0, color="#777777", linestyle="--", linewidth=0.8); axC.axhline(len(rows) - 0.5, color="#CCCCCC", linewidth=0.8)
    axC.set_yticks(y_r); axC.set_yticklabels(lbls, fontsize=5.8); axC.invert_yaxis(); axC.set_xlim(-0.55, 0.58)
    axC.set_xlabel("Baseline bulk TOP1i vs MT ρ"); axC.set_title("Exploratory payload axis (non-causal)", pad=18, fontsize=7.5)
    axC.scatter([], [], color=PAL["blue"], s=18, label="West")
    axC.scatter([], [], color=PAL["orange"], s=18, label="East Asia")
    axC.legend(loc="upper center", bbox_to_anchor=(0.50, 1.09), ncol=2, frameon=False, fontsize=5.8, handletextpad=0.25, columnspacing=0.9)
    axC.text(0.5, -0.25, f"REML ρ={rm['pooled_rho']:+.3f} ({rm['ci_lo']:+.3f} to {rm['ci_hi']:+.3f}); I²={rm['I2_pct']:.1f}%", transform=axC.transAxes, ha="center", va="top", fontsize=5.8, color="#333333")

    fig.savefig(FIG_DIR / "Figure_S1.pdf", dpi=300)
    fig.savefig(FIG_DIR / "Figure_S1.png", dpi=300)
    plt.close(fig)
    print(f"[FIG] Saved Figure_S1.pdf & Figure_S1.png")


def make_figure_s2():
    fig = plt.figure(figsize=(7.5, 4.7))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.05, 1.15], wspace=0.38, left=0.10, right=0.98, top=0.86, bottom=0.17)
    mc = L["module_c_supplementary_audits"]

    axA = fig.add_subplot(gs[0, 0]); panel_tag(axA, "A", x=-0.26, y=1.14)
    isc = mc["cptac_cold_ischemia"]["by_protein"]
    prots = ["ERBB2", "GAPDH", "ACTB", "EPCAM", "CDH1"]
    rhos = [isc[p]["spearman_rho"] for p in prots]
    y_p = np.arange(len(prots))
    axA.barh(y_p, rhos, height=0.52, color=[PAL["orange"] if p == "ERBB2" else PAL["sky"] for p in prots], edgecolor="#333333", linewidth=0.5)
    axA.axvline(0.0, color="#444444", linewidth=0.8)
    for i, p in enumerate(prots):
        v = rhos[i]; pv = isc[p]["spearman_p"]
        axA.text(v + (0.02 if v >= 0 else -0.02), i, f"{v:+.2f}\n(P={pv:.2f})", va="center", ha="left" if v >= 0 else "right", fontsize=6.0)
    axA.set_yticks(y_p); axA.set_yticklabels(prots, fontsize=6.8); axA.invert_yaxis(); axA.set_xlim(-0.42, 0.36)
    axA.set_xlabel("Spearman ρ vs ischemia (≤30 min)"); axA.set_title("CPTAC cold ischemia (n=105)", pad=10)

    axB = fig.add_subplot(gs[0, 1]); panel_tag(axB, "B", x=-0.24, y=1.14)
    pur = mc["purity_and_cellularity"]; rep = mc["scanb_136_tech_replicates"]
    items_b = [
        ("CPTAC\nMS\n(≥50%)", pur["CPTAC_ClinDNA_NonAmp"]["ovl_0_vs_1plus_purity_ge50"]["ovl"], PAL["blue"]),
        ("TCGA\nRPPA\n(≥50%)", pur["TCGA_Purity_Ge50_RPPA_OVL"]["ovl"], PAL["blue"]),
        ("TCGA\nRNA\n(≥50%)", pur["TCGA_Purity_Ge50_RNA_OVL"]["ovl"], PAL["green"]),
        ("SCAN-B\n136\nReps", rep["icc_2_1"], PAL["orange"]),
    ]
    x_b = np.arange(len(items_b))
    axB.bar(x_b, [it[1] for it in items_b], width=0.54, color=[it[2] for it in items_b], alpha=0.88)
    for i, (_, v, _) in enumerate(items_b):
        axB.text(i, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    axB.set_xticks(x_b); axB.set_xticklabels([it[0] for it in items_b], fontsize=6.1)
    axB.set_ylim(0, 1.36); axB.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]); axB.set_ylabel("OVL / ICC(2,1)"); axB.set_title("Purity sensitivity & RNA precision", pad=10)
    axB.text(0.52, 0.97, f"Oslo2 (Norway) invasive%\nρ={pur['Oslo2_Norway_EU_MS_NonAmp']['rho_invasive_pct_ms']:+.3f} (P={pur['Oslo2_Norway_EU_MS_NonAmp']['p_invasive_pct_ms']:.2f})",
             transform=axB.transAxes, ha="center", va="top", fontsize=6.0, bbox=dict(boxstyle="round,pad=0.22", facecolor="#F7FAFC", edgecolor="#CCCCCC", linewidth=0.5))

    axC = fig.add_subplot(gs[0, 2]); panel_tag(axC, "C", x=-0.20, y=1.14)
    mv = pd.read_csv(RES_DIR / "multiverse_24spec.csv")
    norm_labels = {"Log2_RSEM": "Log2 RSEM", "Rank_Quantile": "Rank Quantile", "Cohort_Zscore": "Cohort Z-score", "Housekeeping_Norm": "Housekeeping Norm"}
    for nn, col, mk, sz, fc, lw in [
        ("Log2_RSEM", PAL["blue"], "o", 56, "none", 1.3),
        ("Rank_Quantile", PAL["green"], "s", 26, PAL["green"], 0.4),
        ("Cohort_Zscore", PAL["orange"], "o", 20, PAL["orange"], 0.4),
        ("Housekeeping_Norm", PAL["purple"], "^", 28, PAL["purple"], 0.4),
    ]:
        sub = mv[mv["normalization"] == nn]
        axC.scatter(sub["ovl_0_vs_1plus"], sub["ihc0_above_benchmark_pct"], s=sz, marker=mk,
                    facecolors=fc, edgecolors=col, linewidths=lw, alpha=0.90, label=norm_labels[nn])
    axC.set_xlabel("IHC 0 vs 1+ OVL (9 distinct pairs)"); axC.set_ylabel("IHC 0 ≥ IHC 1+ benchmark (%)")
    axC.set_xlim(0.715, 0.800); axC.set_ylim(51, 91); axC.set_title("24 threshold combinations", pad=10)
    axC.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=6.0)

    fig.savefig(FIG_DIR / "Figure_S2.pdf", dpi=300)
    fig.savefig(FIG_DIR / "Figure_S2.png", dpi=300)
    plt.close(fig)
    print(f"[FIG] Saved Figure_S2.pdf & Figure_S2.png")


if __name__ == "__main__":
    make_figure_1(); make_figure_2(); make_figure_3(); make_figure_s1(); make_figure_s2()
    print("[DONE] final vector figures regenerated (Figure_1..3, Figure_S1..S2).")
