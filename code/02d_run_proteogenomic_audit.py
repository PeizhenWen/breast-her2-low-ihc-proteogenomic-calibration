#!/usr/bin/env python3
"""
Unified final Reproducible Proteogenomic Analysis Engine for HER2-low.
Implements every adopted P0 & P1 empirical remediation on live local raw data:
  - Boundary-valid median-centered logit-transformed 2,000-bootstrap OVL 95% CIs (fixes CPTAC-TCGA degenerate CI).
  - Full 10x5 (50-fold) raw CV ledger, within-fold stratified bootstrap 95% CIs, vertically averaged within-fold ROC curves,
    null-model cross-fold splicing audit, matched n=309 TCGA P20 reference, and pure IHC 0/1+ (n=247) sensitivity.
  - Head-to-head external P20 portability (ERBB2+HR vs clinical IHC+HR vs IHC+ERBB2+HR) across n=208 granular-IHC
    patient-disjoint MS tumors (CPTAC-TCGA n=55, CPTAC Prospective n=65 [plus full n=87], Taiwan TSGH n=88).
  - 5-fold Cross-Conformal (CV+) Mondrian prediction sets (zero small-sample quantile overflow).
  - Native-scale Deming orthogonal regression (9 contrasts, 1,000-bootstrap CIs) & Taiwan TSGH Her2(%) (n=91) validation.
  - Six-target leave-Taiwan-out (Western-only), HER2 non-amplified (HR+/HER2- + TNBC), and subtype-stratified REML+KNHA & triage.
  - All-cold threshold multiverse (P50, P60, P70, P75, P80, P90; 5,000 permutations each).
  - AURORA Q1 crossing direction breakdown, METABRIC/SCAN-B Schoenfeld PH tests, CPTAC S039 exact reconciliation,
    4-core MS cohort clinical baseline table, and unrounded Python vs base-R v4.5.3 REML+KNHA parity across all models.
"""
import importlib.util
import json
import math
import subprocess
import sys
import tarfile
from collections import Counter
from pathlib import Path
from typing import Dict

import numpy as np
import openpyxl
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import argparse

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent

_parser = argparse.ArgumentParser(
    description="Reproducible multi-continental breast cancer HER2-low and six-target ADC proteogenomic audit."
)
_parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "raw",
                     help="Directory containing downloaded public cohort datasets (default: data/raw)")
_parser.add_argument("--adc-data-dir", type=Path, default=None,
                     help="Optional secondary raw data directory for multi-target MS cohorts (defaults to --data-dir)")
_parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results",
                     help="Output directory for JSON/CSV statistical ledgers (default: results)")
_ARGS, _ = _parser.parse_known_args()

DATA_DIR = _ARGS.data_dir.resolve()
ADC_DATA_DIR = (_ARGS.adc_data_dir or _ARGS.data_dir).resolve()
OUT_DIR = _ARGS.out_dir.resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(CODE_DIR))
from stats_core import (
    overlap_stats,
    cliffs_delta_ci,
    cohen_d_ci,
    deming_regression_ci,
    fold_isolated_cv_engine,
    cross_conformal_cvplus_mondrian,
    logistic_calibration_metrics,
    reml_knha_meta,
    perm_test_multitarget,
    bh_fdr,
    holm_bonferroni,
    bootstrap_auroc_ci,
    bootstrap_delta_auroc_ci,
)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


her2_loaders = _load_mod("her2_loaders_mod", CODE_DIR / "02a_cohort_loaders.py")
her2_loaders.RAW_DIR = DATA_DIR
adc_loaders = _load_mod("adc_loaders_mod", CODE_DIR / "02b_adc_cohort_loaders.py")
adc_loaders.RAW_DIR = ADC_DATA_DIR
adc_helpers = _load_mod("adc_helpers_mod", CODE_DIR / "02c_adc_proteomics_helpers.py")
adc_helpers.RAW_DIR = ADC_DATA_DIR

ADC_TARGETS = adc_loaders.ADC_TARGETS
TARGET_DISPLAY = adc_loaders.TARGET_DISPLAY
POS_CONTROLS = adc_loaders.POS_CONTROLS
NEG_CONTROLS = adc_loaders.NEG_CONTROLS
BENCH_GENES = ADC_TARGETS + POS_CONTROLS + NEG_CONTROLS


def verify_reml_knha_in_r_unrounded(csv_path: Path) -> Dict:
    r_code = r'''
args <- commandArgs(trailingOnly=TRUE)
df <- read.csv(args[1], stringsAsFactors=FALSE)
out <- list(r_version = R.version.string, models = list())
for (g in unique(df$key)) {
  sub <- df[df$key == g & is.finite(df$rho) & df$n >= 10, ]
  k <- nrow(sub)
  if (k < 2) next
  z <- atanh(pmin(pmax(sub$rho, -0.999999), 0.999999))
  v <- 1 / (sub$n - 3)
  w_fe <- 1 / v
  z_fe <- sum(w_fe * z) / sum(w_fe)
  s2_typ <- (k - 1) * sum(w_fe) / (sum(w_fe)^2 - sum(w_fe^2))
  neg_ll <- function(t2) {
    vi <- v + t2; wi <- 1 / vi; sw <- sum(wi); mu <- sum(wi * z) / sw
    0.5 * (sum(log(vi)) + log(sw) + sum(wi * (z - mu)^2))
  }
  max_t2 <- max(10 * var(z), 2.0)
  opt <- optimize(neg_ll, interval=c(0, max_t2), tol=1e-13)
  t2 <- if (opt$objective < neg_ll(0)) opt$minimum else 0
  if (t2 < 1e-10) t2 <- 0
  w_re <- 1 / (v + t2)
  z_re <- sum(w_re * z) / sum(w_re)
  v_re <- 1 / sum(w_re)
  q_kh <- sum(w_re * (z - z_re)^2) / (k - 1)
  se_kh <- sqrt(max(q_kh, 1e-12) * v_re)
  tc <- qt(0.975, df=k-1)
  p_kh <- 2 * pt(abs(z_re) / se_kh, df=k-1, lower.tail=FALSE)
  i2 <- if ((t2 + s2_typ) > 0) 100 * t2 / (t2 + s2_typ) else 0
  out$models[[g]] <- list(
    pooled_rho = tanh(z_re), ci_lo = tanh(z_re - tc * se_kh), ci_hi = tanh(z_re + tc * se_kh),
    p_knha = p_kh, tau2 = t2, I2_pct = i2
  )
}
cat(jsonlite::toJSON(out, auto_unbox=TRUE, digits=12))
'''
    r_script = OUT_DIR / "_verify_reml_knha.R"
    r_script.write_text(r_code, encoding="utf-8")
    proc = subprocess.run(["/opt/homebrew/bin/Rscript", str(r_script), str(csv_path)], capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def load_oslo2_age_cats() -> Dict[str, int]:
    p = DATA_DIR / "proteomics/johansson2019_sweden_ms_MOESM3_ESM.xlsx"
    wb = openpyxl.loadworkbook(p, read_only=True)
    ws = wb["Tumor annotations"]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()
    vals = [str(r[35]).strip() for r in rows[1:] if r[9] and str(r[9]).startswith("OSL")]
    return dict(Counter(vals))


def load_msk_breast_restricted_dna() -> Dict:
    tf = tarfile.open(DATA_DIR / "cbioportal/brca_msk_erbb2_2026.tar.gz", "r:gz")
    s = pd.read_csv(tf.extractfile("brca_msk_erbb2_2026/data_clinical_sample.txt"), sep="\t", comment="#")
    cna = pd.read_csv(tf.extractfile("brca_msk_erbb2_2026/data_cna.txt"), sep="\t")
    seg = pd.read_csv(tf.extractfile("brca_msk_erbb2_2026/data_cna_hg19.seg"), sep="\t")
    mut = pd.read_csv(tf.extractfile("brca_msk_erbb2_2026/data_mutations.txt"), sep="\t", comment="#", low_memory=False)
    tf.close()

    n_raw = int(len(s))
    non_bc = s[s["CANCER_TYPE"] != "Breast Cancer"]
    excl = {str(k): int(v) for k, v in non_bc["CANCER_TYPE"].fillna("Missing/Untagged").value_counts().items()}

    s_bc = s[s["CANCER_TYPE"] == "Breast Cancer"].drop_duplicates("PATIENT_ID").copy()
    assert s_bc["PATIENT_ID"].is_unique
    cna_e = cna[cna["Hugo_Symbol"] == "ERBB2"].drop(columns=["Hugo_Symbol", "Entrez_Gene_Id"], errors="ignore")
    gmap = {c: safe_float(cna_e[c].iloc[0]) for c in cna_e.columns} if len(cna_e) else {}
    s_bc["GISTIC_ERBB2"] = s_bc["SAMPLE_ID"].map(gmap)

    seg_e = seg[(seg["chrom"].astype(str) == "17") & (seg["loc.start"] <= 37886679) & (seg["loc.end"] >= 37844167)]
    s_bc["ERBB2_seg_log2"] = s_bc["SAMPLE_ID"].map(seg_e.groupby("ID")["seg.mean"].mean().to_dict())

    tumor = s_bc[s_bc["SAMPLE_CLASS"] == "Tumor"].copy()
    cfdna = s_bc[s_bc["SAMPLE_CLASS"] == "cfDNA"].copy()
    seg_t = tumor.dropna(subset=["ERBB2_seg_log2"]).copy()
    assert int(cfdna["ERBB2_seg_log2"].notna().sum()) == 0

    seg_t["seg_bin"] = np.where(seg_t["ERBB2_seg_log2"] > 0.15, "> +0.15", np.where(seg_t["ERBB2_seg_log2"] < -0.10, "< -0.10", "-0.10 to +0.15"))
    seg_t["gistic_bin"] = seg_t["GISTIC_ERBB2"].apply(lambda v: "+2" if v == 2 else "non-+2")
    ct = pd.crosstab(seg_t["gistic_bin"], seg_t["seg_bin"])

    mut_bc = mut[mut["Tumor_Sample_Barcode"].isin(set(s_bc["SAMPLE_ID"]))]
    mut_t = mut[mut["Tumor_Sample_Barcode"].isin(set(tumor["SAMPLE_ID"]))]
    mut_cf = mut[mut["Tumor_Sample_Barcode"].isin(set(cfdna["SAMPLE_ID"]))]
    mut_genes = {}
    for g in ["ERBB2", "PIK3CA", "TP53", "GATA3", "ESR1", "CDH1", "MAP3K1", "PTEN"]:
        na = int(mut_bc.loc[mut_bc["Hugo_Symbol"] == g, "Tumor_Sample_Barcode"].nunique())
        nt = int(mut_t.loc[mut_t["Hugo_Symbol"] == g, "Tumor_Sample_Barcode"].nunique())
        nc = int(mut_cf.loc[mut_cf["Hugo_Symbol"] == g, "Tumor_Sample_Barcode"].nunique())
        mut_genes[g] = {
            "n_all": na, "pct_all": round(na / len(s_bc) * 100.0, 1),
            "n_tumor": nt, "pct_tumor": round(nt / len(tumor) * 100.0, 1),
            "n_cfdna": nc, "pct_cfdna": round(nc / len(cfdna) * 100.0, 1),
        }

    return {
        "cohort": "MSK ERBB2 2026 (Breast-Restricted DNA Frequencies Only)",
        "survival_modeling_performed": False,
        "n_raw_public_release": n_raw, "n_excluded_non_breast_or_untagged": int(len(non_bc)), "excluded_breakdown": excl,
        "n_breast_confirmed_unique_patients": int(len(s_bc)),
        "n_tumor_tissue": int(len(tumor)), "n_cfdna": int(len(cfdna)),
        "tumor_gistic2_amp_n": int((tumor["GISTIC_ERBB2"] == 2).sum()),
        "tumor_gistic2_amp_pct": round(float((tumor["GISTIC_ERBB2"] == 2).mean() * 100.0), 1),
        "cfdna_cna_table_plus2_n": int((cfdna["GISTIC_ERBB2"] == 2).sum()),
        "cfdna_cna_table_plus2_pct": round(float((cfdna["GISTIC_ERBB2"] == 2).mean() * 100.0), 1),
        "n_tumor_with_hg19_seg": int(len(seg_t)), "n_cfdna_with_hg19_seg": 0,
        "segmented_gistic_crosstab": {
            "gistic_plus2": {k: int(ct.loc["+2", k]) for k in ("< -0.10", "-0.10 to +0.15", "> +0.15")},
            "gistic_non_plus2": {k: int(ct.loc["non-+2", k]) for k in ("< -0.10", "-0.10 to +0.15", "> +0.15")},
            "unconditional_total": {k: int(ct[k].sum()) for k in ("< -0.10", "-0.10 to +0.15", "> +0.15")},
            "unconditional_pct": {k: round(float(ct[k].sum() / len(seg_t) * 100.0), 1) for k in ("< -0.10", "-0.10 to +0.15", "> +0.15")},
        },
        "somatic_mutations": mut_genes,
    }


def _ihc_oh(t):
    return np.column_stack([(t == "IHC_1plus").astype(float), (t == "IHC_2plus_ISHneg").astype(float)])


def main():
    print("=" * 80)
    print("HER2-low final UNIFIED PROTEOGENOMIC CALIBRATION & CONCORDANCE ENGINE")
    print("=" * 80)

    tcga = her2_loaders.load_tcga()
    cptac = her2_loaders.load_cptac()
    taiwan = her2_loaders.load_taiwan()
    oslo2_a42 = her2_loaders.load_sweden_johansson()
    calgb_a42 = her2_loaders.load_calgb40601()
    ptrc_tnbc = her2_loaders.load_ptrc_tnbc()
    metabric = her2_loaders.load_metabric()
    korea_smc = her2_loaders.load_korea_smc()
    mbc = her2_loaders.load_mbcproject()
    aurora = her2_loaders.load_aurora()
    sb9206, _, scanb_gse = her2_loaders.load_scanb(skip_expr=False)
    scanb_prim = scanb_gse[~scanb_gse["is_replicate"]].copy()
    scanb_reps = scanb_gse[scanb_gse["is_replicate"]].copy()

    assert tcga["PATIENT_ID"].is_unique
    assert cptac["PATIENT_ID"].is_unique
    assert taiwan["ID"].is_unique
    assert oslo2_a42["Tumor_ID"].is_unique
    assert metabric["PATIENT_ID"].is_unique
    assert korea_smc["PATIENT_ID"].is_unique

    ptrc_tnbc = ptrc_tnbc[~ptrc_tnbc["Aliquot"].astype(str).str.contains("Pros BRCA CR", case=False, na=False)].copy()
    ptrc_tnbc["pt_id"] = ptrc_tnbc["Aliquot"].astype(str).apply(lambda s: s.split(":")[-1].split("_")[0].strip())
    n_ptrc_pts = int(ptrc_tnbc["pt_id"].nunique())

    tcga_pids = set(tcga["PATIENT_ID"].astype(str))
    cptac_pids = set(cptac["PATIENT_ID"].astype(str))
    cptac_clean_pids = set(cptac["pid_clean"].astype(str))
    cptac_tcga_overlap = len(tcga_pids & cptac_pids) + len(tcga_pids & cptac_clean_pids)
    assert cptac_tcga_overlap == 0

    u2g = adc_loaders.load_uniprot_map(ADC_DATA_DIR)
    m48_cptac = adc_loaders.load_cptac_prospective(ADC_DATA_DIR)
    m48_tcga = adc_loaders.load_tcga_cptac_and_rppa(ADC_DATA_DIR)
    m48_calgb = adc_loaders.load_calgb40601(ADC_DATA_DIR)
    m48_apollo = adc_loaders.load_apollo_brca(ADC_DATA_DIR)
    m48_taiwan = adc_loaders.load_taiwan_pdc000461(ADC_DATA_DIR, u2g)
    m48_korea = adc_loaders.load_korea_yonsei_pdc000695(ADC_DATA_DIR, u2g)
    m48_oslo2 = adc_loaders.load_sweden_johansson(ADC_DATA_DIR)
    m48_oslo2["name"] = "Oslo2_Norway_EU"
    m48_oslo2["region"] = "Europe (Norway)"
    m48_cell = adc_loaders.load_depmap_prism_gygi(ADC_DATA_DIR)

    # Harmonize clinical subtypes strictly against site-submitted S039 + Krug updated clinical HER2 status (CPTAC Prospective)
    # and TCGA FISH/GISTIC-resolved clinical HER2+ (CPTAC-TCGA) so Table S1, Module B, Module D S4C, and permutations are 100% consistent.
    cp_idx = cptac.set_index("PATIENT_ID")
    def _harm_cp_subtype(pid):
        r = cp_idx.loc[pid]
        if r["HER2_4tier"] == "HER2_Pos" or str(r["ERBB2_UPDATED_CLINICAL_STATUS"]).strip().lower() == "positive":
            return "HER2+"
        if r["HR_status"] == "HR+":
            return "HR+/HER2-"
        if r["HR_status"] == "HR-":
            return "TNBC"
        return "Other/Unknown"
    m48_cptac["clin"] = m48_cptac["clin"].copy()
    m48_cptac["clin"]["subtype"] = [_harm_cp_subtype(s) for s in m48_cptac["clin"].index]
    assert int((m48_cptac["clin"]["subtype"] == "HER2+").sum()) >= int((cptac["IHC_int"] == "3+").sum())
    assert int((m48_cptac["clin"]["subtype"] == "HER2+").sum()) == 29

    tc_idx = tcga.set_index("PATIENT_ID")
    def _harm_tc_subtype(sid):
        pid = str(sid)[:12]
        orig = m48_tcga["clin"].loc[sid, "subtype"]
        if pid in tc_idx.index:
            r = tc_idx.loc[pid]
            if r["HER2_4tier_gistic_resolved"] == "HER2_Pos" or str(r["IHC_HER2"]).strip().upper() == "POSITIVE":
                return "HER2+"
        return orig
    m48_tcga["clin"] = m48_tcga["clin"].copy()
    m48_tcga["clin"]["subtype"] = [_harm_tc_subtype(s) for s in m48_tcga["clin"].index]
    assert int((m48_tcga["clin"]["subtype"] == "HER2+").sum()) == 32

    ms7_cohorts = [m48_cptac, m48_tcga, m48_calgb, m48_apollo, m48_taiwan, m48_korea, m48_oslo2]
    for c in ms7_cohorts:
        assert c["prot"].columns.is_unique

    p173_a48_pids = set(str(s)[:12] for s in m48_tcga["prot"].columns)
    assert p173_a48_pids.issubset(tcga_pids)
    assert len(p173_a48_pids & cptac_pids) == 0

    msk_dna = load_msk_breast_restricted_dna()

    n_scanb_pts = int(sb9206["Patient"].nunique())
    n_calgb_pts = int(calgb_a42["Patient_ID"].nunique())
    n_mbc_pts = int(mbc["PATIENT_ID"].nunique())
    n_aurora_pts = int(aurora["PATIENT_ID"].nunique())
    n_apollo_pts = int(m48_apollo["prot"].shape[1])
    n_korea_ms_pts = int(m48_korea["prot"].shape[1])
    n_tw_ms_total = int(m48_taiwan["prot"].shape[1])
    n_tw_ms_erbb2 = int(taiwan["MS_ERBB2"].notna().sum())
    n_tw_paired = int(len(m48_taiwan["paired_ids"]))

    n_primary_records = (
        n_scanb_pts + int(len(tcga)) + int(len(cptac)) + int(len(taiwan)) + int(len(oslo2_a42))
        + n_calgb_pts + n_apollo_pts + n_korea_ms_pts + n_ptrc_pts
        + int(len(metabric)) + int(len(korea_smc)) + n_mbc_pts + n_aurora_pts
    )
    n_total_records = n_primary_records + msk_dna["n_breast_confirmed_unique_patients"]
    n_ms7_tumors = sum(int(c["prot"].shape[1]) for c in ms7_cohorts)
    n_ms_all_incl_ptrc = n_ms7_tumors + n_ptrc_pts
    n_ms5_paired = sum(45 if c["name"] == "Oslo2_Norway_EU" else len(c.get("paired_ids", c["prot"].columns)) for c in ms7_cohorts if c["has_rna"])

    # Four core multi-subtype clinical MS cohorts baseline summary
    p173_all = tcga[tcga["MS_ERBB2"].notna()]
    tw_ms118 = taiwan[taiwan["MS_TACSTD2"].notna() | taiwan["MS_ERBB2"].notna()]
    oslo_age_cats = load_oslo2_age_cats()

    def _stage_bucket(ser):
        out = Counter()
        for v in ser:
            if pd.isna(v):
                out["Missing"] += 1; continue
            s = str(v).strip().upper().replace("STAGE ", "")
            if s.startswith("IV"): out["IV"] += 1
            elif s.startswith("III"): out["III"] += 1
            elif s.startswith("II"): out["II"] += 1
            elif s.startswith("I"): out["I"] += 1
            else: out["Other/Missing"] += 1
        return dict(out)

    core4_baseline = {
        "CPTAC_TCGA_PDC000173": {
            "n_ms": int(len(p173_all)), "n_paired_rna": int(len(m48_tcga["prot"].columns)),
            "age_median": round(float(p173_all["age"].median()), 1),
            "age_iqr": [round(float(p173_all["age"].quantile(0.25)), 1), round(float(p173_all["age"].quantile(0.75)), 1)],
            "stage_buckets": _stage_bucket(p173_all["AJCC_PATHOLOGIC_TUMOR_STAGE"]),
            "hr_counts": {str(k): int(v) for k, v in p173_all["HR_status"].value_counts(dropna=False).items()},
            "ihc_counts": {str(k) if pd.notna(k) else "Missing": int(v) for k, v in p173_all["IHC_int"].value_counts(dropna=False).items()},
            "subtypes_m48": {str(k): int(v) for k, v in m48_tcga["clin"]["subtype"].value_counts().items()},
        },
        "CPTAC_Prospective_PDC000120": {
            "n_ms": int(len(cptac)), "n_paired_rna": int(len(m48_cptac["prot"].columns)),
            "age_median": round(float(pd.to_numeric(cptac["AGE"], errors="coerce").median()), 1),
            "age_iqr": [round(float(pd.to_numeric(cptac["AGE"], errors="coerce").quantile(0.25)), 1), round(float(pd.to_numeric(cptac["AGE"], errors="coerce").quantile(0.75)), 1)],
            "age_n_nonmissing": int(pd.to_numeric(cptac["AGE"], errors="coerce").notna().sum()),
            "stage_buckets": _stage_bucket(cptac["TUMOR_STAGE"]),
            "hr_counts": {str(k): int(v) for k, v in cptac["HR_status"].value_counts(dropna=False).items()},
            "ihc_counts": {str(k) if pd.notna(k) else "Missing": int(v) for k, v in cptac["IHC_int"].value_counts(dropna=False).items()},
            "subtypes_m48": {str(k): int(v) for k, v in m48_cptac["clin"]["subtype"].value_counts().items()},
        },
        "Taiwan_TSGH_PDC000461": {
            "n_clinical": int(len(taiwan)), "n_ms": int(len(tw_ms118)), "n_paired_rna": n_tw_paired, "n_erbb2_ms": n_tw_ms_erbb2,
            "age_median": round(float(tw_ms118["Age"].median()), 1),
            "age_iqr": [round(float(tw_ms118["Age"].quantile(0.25)), 1), round(float(tw_ms118["Age"].quantile(0.75)), 1)],
            "stage_buckets": _stage_bucket(tw_ms118["Stage"]),
            "grade_counts": {str(k): int(v) for k, v in tw_ms118["Grade"].value_counts().items()},
            "hr_counts": {str(k): int(v) for k, v in tw_ms118["HR_status"].value_counts(dropna=False).items()},
            "ihc_counts_all140": {str(k): int(v) for k, v in taiwan["IHC_int"].value_counts(dropna=False).items()},
            "ihc_counts_ms118": {str(k): int(v) for k, v in tw_ms118["IHC_int"].value_counts(dropna=False).items()},
            "subtypes_m48": {str(k): int(v) for k, v in m48_taiwan["clin"]["subtype"].value_counts().items()},
        },
        "Oslo2_Norway_Johansson2019": {
            "n_ms": int(len(oslo2_a42)), "n_paired_rna": 45,
            "age_categories": oslo_age_cats,
            "grade_counts": {str(k): int(v) for k, v in oslo2_a42["Grade"].value_counts().items()},
            "hr_counts": {str(k): int(v) for k, v in oslo2_a42["HR_status"].value_counts().items()},
            "her2_binary": {str(k): int(v) for k, v in oslo2_a42["HER2"].value_counts().items()},
            "pam50_counts": {str(k): int(v) for k, v in oslo2_a42["PAM50"].value_counts().items()},
            "subtypes_m48": {str(k): int(v) for k, v in m48_oslo2["clin"]["subtype"].value_counts().items()},
        },
    }

    # Strict non-amplified masks
    tcga_strict_na_mask = (
        tcga["HER2_4tier_gistic_resolved"].isin(["IHC_0", "IHC_1plus", "IHC_2plus_ISHneg"])
        & (tcga.get("IHC_HER2", pd.Series("", index=tcga.index)).astype(str).str.upper() != "POSITIVE")
        & tcga["GISTIC_ERBB2"].notna() & (tcga["GISTIC_ERBB2"] < 2)
        & tcga["HR_status"].isin(["HR+", "HR-"])
    )
    tc_nonamp = tcga[tcga_strict_na_mask].copy()

    cptac_clin_dna_na_mask = (
        (cptac["HER2_4tier"] != "HER2_Pos")
        & (cptac["ERBB2_UPDATED_CLINICAL_STATUS"].astype(str).str.lower() != "positive")
        & cptac["GISTIC_ERBB2"].notna() & (cptac["GISTIC_ERBB2"] < 2)
        & cptac["HR_status"].isin(["HR+", "HR-"])
    )
    cptac_na_primary = cptac[cptac_clin_dna_na_mask].copy()
    assert int((cptac_na_primary["HER2_4tier"] == "HER2_Pos").sum()) == 0
    assert int((cptac_na_primary["IHC_int"] == "3+").sum()) == 0
    cptac_pg_sens = cptac[(cptac["ERBB2_PROTEOGENOMIC_STATUS"].astype(str).str.lower() == "negative") & cptac["HR_status"].isin(["HR+", "HR-"])].copy()

    # Exact CPTAC S039 (PDC000120) reconciliation
    s039_her2_mask = (cptac["HER2_4tier"] == "HER2_Pos")
    krug_upd_pos_mask = (cptac["ERBB2_UPDATED_CLINICAL_STATUS"].astype(str).str.lower() == "positive")
    harm_her2_mask = s039_her2_mask | krug_upd_pos_mask
    cptac_s039_reconcil = {
        "total_cptac_pdc000120": int(len(cptac)),
        "granular_4tier_ihc_nonmissing_fig1a": int(cptac["IHC_int"].notna().sum()),
        "granular_4tier_ihc_breakdown_fig1a": {str(k): int(v) for k, v in cptac["IHC_int"].value_counts().items()},
        "missing_granular_ihc": int(cptac["IHC_int"].isna().sum()),
        "s039_clinical_her2_pos_n": int(s039_her2_mask.sum()),
        "krug_updated_pos_ungraded_n": int((krug_upd_pos_mask & ~s039_her2_mask).sum()),
        "krug_adjudicated_neg_among_s039_ihc3_n": int(((cptac["IHC_int"] == "3+") & (cptac["ERBB2_UPDATED_CLINICAL_STATUS"].astype(str).str.lower() == "negative")).sum()),
        "harmonized_clinical_her2_pos_n": int(harm_her2_mask.sum()),
        "harmonized_clinical_non_her2_pos_n": int((~harm_her2_mask).sum()),
        "strict_clin_dna_nonamp_n": int(len(cptac_na_primary)),
        "strict_clin_dna_nonamp_with_granular_ihc": int(cptac_na_primary["IHC_int"].notna().sum()),
        "strict_clin_dna_nonamp_without_granular_ihc": int(cptac_na_primary["IHC_int"].isna().sum()),
        "strict_clin_dna_nonamp_ihc_breakdown": {str(k): int(v) for k, v in cptac_na_primary["IHC_int"].value_counts().items()},
    }

    # MODULE A: IHC variation & OVL (2,000-bootstrap median-centered logit-scale 95% CIs!)
    def _ihc_pcts(ser):
        c = Counter(ser.dropna()); tot = sum(c.values())
        return {"n": int(tot), **{k: {"n": int(c.get(k, 0)), "pct": round(c.get(k, 0) / max(tot, 1) * 100.0, 1)} for k in ("0", "1+", "2+", "3+")}}

    ihc_drift = {
        "TCGA_US": _ihc_pcts(tcga["IHC_int"]),
        "CPTAC_US_S039": _ihc_pcts(cptac["IHC_int"]),
        "Taiwan_EastAsia_Dako": _ihc_pcts(taiwan["IHC_int"]),
        "Taiwan_EastAsia_Dako_MS118": _ihc_pcts(tw_ms118["IHC_int"]),
        "MBCProject_US_Primary_DX": _ihc_pcts(mbc.drop_duplicates("PATIENT_ID")["DX_IHC_int"]),
        "MBCProject_US_MetBiopsy_BX": _ihc_pcts(mbc["BX_IHC_int"]),
    }
    mat3 = np.array([[ihc_drift[k][t]["n"] for t in ("0", "1+", "2+", "3+")] for k in ("TCGA_US", "CPTAC_US_S039", "Taiwan_EastAsia_Dako")])
    chi2_3, p_3, df_3, _ = stats.chi2_contingency(mat3)
    mat3_ms = np.array([[ihc_drift[k][t]["n"] for t in ("0", "1+", "2+", "3+")] for k in ("TCGA_US", "CPTAC_US_S039", "Taiwan_EastAsia_Dako_MS118")])
    chi2_3ms, p_3ms, df_3ms, _ = stats.chi2_contingency(mat3_ms)
    mat4 = np.array([[ihc_drift[k][t]["n"] for t in ("0", "1+", "2+", "3+")] for k in ("TCGA_US", "CPTAC_US_S039", "Taiwan_EastAsia_Dako", "MBCProject_US_MetBiopsy_BX")])
    chi2_4, p_4, df_4, _ = stats.chi2_contingency(mat4)
    ihc_drift.update({
        "homogeneity_3primary_chi2": round(float(chi2_3), 2), "homogeneity_3primary_df": int(df_3), "homogeneity_3primary_p": float(p_3),
        "homogeneity_3primary_taiwan_ms118_chi2": round(float(chi2_3ms), 2), "homogeneity_3primary_taiwan_ms118_df": int(df_3ms), "homogeneity_3primary_taiwan_ms118_p": float(p_3ms),
        "homogeneity_4cohort_chi2": round(float(chi2_4), 2), "homogeneity_4cohort_df": int(df_4), "homogeneity_4cohort_p": float(p_4),
    })

    m_esr = tc_nonamp["log2_ERBB2"].notna() & tc_nonamp["log2_ESR1"].notna()
    sl_esr, it_esr = np.polyfit(tc_nonamp.loc[m_esr, "log2_ESR1"], tc_nonamp.loc[m_esr, "log2_ERBB2"], 1)
    tc_nonamp["erbb2_esr1_resid"] = tc_nonamp["log2_ERBB2"] - (sl_esr * tc_nonamp["log2_ESR1"] + it_esr)

    NB_OVL = 2000
    overlap_results = {
        "institutional_ihc_drift": ihc_drift,
        "TCGA_RNA_All": {
            "0_vs_1plus": overlap_stats(tc_nonamp.loc[tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_0", "log2_ERBB2"], tc_nonamp.loc[tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_1plus", "log2_ERBB2"], n_boot=NB_OVL),
            "1plus_vs_2plusISHneg": overlap_stats(tc_nonamp.loc[tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_1plus", "log2_ERBB2"], tc_nonamp.loc[tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_2plus_ISHneg", "log2_ERBB2"], n_boot=NB_OVL),
            "Low_vs_HER2Pos": overlap_stats(tc_nonamp.loc[tc_nonamp["HER2_4tier_gistic_resolved"].isin(["IHC_1plus", "IHC_2plus_ISHneg"]), "log2_ERBB2"], tcga.loc[tcga["HER2_4tier_gistic_resolved"] == "HER2_Pos", "log2_ERBB2"], n_boot=NB_OVL),
        },
        "TCGA_RNA_HRpos": {"0_vs_1plus": overlap_stats(tc_nonamp.loc[(tc_nonamp["HR_status"] == "HR+") & (tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_0"), "log2_ERBB2"], tc_nonamp.loc[(tc_nonamp["HR_status"] == "HR+") & (tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_1plus"), "log2_ERBB2"], n_boot=NB_OVL)},
        "TCGA_RNA_TNBC": {"0_vs_1plus": overlap_stats(tc_nonamp.loc[(tc_nonamp["HR_status"] == "HR-") & (tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_0"), "log2_ERBB2"], tc_nonamp.loc[(tc_nonamp["HR_status"] == "HR-") & (tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_1plus"), "log2_ERBB2"], n_boot=NB_OVL)},
        "TCGA_RNA_ESR1_Adjusted": {"esr1_slope": round(float(sl_esr), 4), "0_vs_1plus": overlap_stats(tc_nonamp.loc[tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_0", "erbb2_esr1_resid"], tc_nonamp.loc[tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_1plus", "erbb2_esr1_resid"], n_boot=NB_OVL)},
        "TCGA_RPPA_All": {
            "0_vs_1plus": overlap_stats(tc_nonamp.loc[tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_0", "RPPA_ERBB2"], tc_nonamp.loc[tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_1plus", "RPPA_ERBB2"], n_boot=NB_OVL),
            "1plus_vs_2plusISHneg": overlap_stats(tc_nonamp.loc[tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_1plus", "RPPA_ERBB2"], tc_nonamp.loc[tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_2plus_ISHneg", "RPPA_ERBB2"], n_boot=NB_OVL),
            "Low_vs_HER2Pos": overlap_stats(tc_nonamp.loc[tc_nonamp["HER2_4tier_gistic_resolved"].isin(["IHC_1plus", "IHC_2plus_ISHneg"]), "RPPA_ERBB2"], tcga.loc[tcga["HER2_4tier_gistic_resolved"] == "HER2_Pos", "RPPA_ERBB2"], n_boot=NB_OVL),
        },
        "TCGA_RPPA_HRpos": {"0_vs_1plus": overlap_stats(tc_nonamp.loc[(tc_nonamp["HR_status"] == "HR+") & (tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_0"), "RPPA_ERBB2"], tc_nonamp.loc[(tc_nonamp["HR_status"] == "HR+") & (tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_1plus"), "RPPA_ERBB2"], n_boot=NB_OVL)},
        "TCGA_RPPA_TNBC": {"0_vs_1plus": overlap_stats(tc_nonamp.loc[(tc_nonamp["HR_status"] == "HR-") & (tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_0"), "RPPA_ERBB2"], tc_nonamp.loc[(tc_nonamp["HR_status"] == "HR-") & (tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_1plus"), "RPPA_ERBB2"], n_boot=NB_OVL)},
        "CPTAC_TCGA_PDC000173_iTRAQ_MS": {
            "0_vs_1plus": overlap_stats(tc_nonamp.loc[tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_0", "MS_ERBB2"], tc_nonamp.loc[tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_1plus", "MS_ERBB2"], n_boot=NB_OVL),
            "Low_vs_HER2Pos": overlap_stats(tc_nonamp.loc[tc_nonamp["HER2_4tier_gistic_resolved"].isin(["IHC_1plus", "IHC_2plus_ISHneg"]), "MS_ERBB2"], tcga.loc[tcga["HER2_4tier_gistic_resolved"] == "HER2_Pos", "MS_ERBB2"], n_boot=NB_OVL),
        },
        "CPTAC_PDC000120_TMT10_MS": {
            "0_vs_1plus": overlap_stats(cptac_na_primary.loc[cptac_na_primary["HER2_4tier"] == "IHC_0", "MS_ERBB2"], cptac_na_primary.loc[cptac_na_primary["HER2_4tier"] == "IHC_1plus", "MS_ERBB2"], n_boot=NB_OVL),
            "0_vs_1plus_HRpos": overlap_stats(cptac_na_primary.loc[(cptac_na_primary["HR_status"] == "HR+") & (cptac_na_primary["HER2_4tier"] == "IHC_0"), "MS_ERBB2"], cptac_na_primary.loc[(cptac_na_primary["HR_status"] == "HR+") & (cptac_na_primary["HER2_4tier"] == "IHC_1plus"), "MS_ERBB2"], n_boot=NB_OVL),
            "Low_vs_HER2Pos": overlap_stats(cptac_na_primary.loc[cptac_na_primary["HER2_4tier"].isin(["IHC_1plus", "IHC_2plus_ISHneg", "IHC_2plus_UnkISH"]), "MS_ERBB2"], cptac.loc[cptac["HER2_4tier"] == "HER2_Pos", "MS_ERBB2"], n_boot=NB_OVL),
        },
        "Taiwan_PDC000461_TMT10_MS": {
            "1plus_vs_2plusISHneg": overlap_stats(taiwan.loc[taiwan["HER2_4tier"] == "IHC_1plus", "MS_ERBB2"], taiwan.loc[taiwan["HER2_4tier"] == "IHC_2plus_ISHneg", "MS_ERBB2"], n_boot=NB_OVL),
            "Low_vs_HER2Pos": overlap_stats(taiwan.loc[taiwan["HER2_4tier"].isin(["IHC_1plus", "IHC_2plus_ISHneg"]), "MS_ERBB2"], taiwan.loc[taiwan["HER2_4tier"] == "HER2_Pos", "MS_ERBB2"], n_boot=NB_OVL),
        },
        "MBCProject_Metastatic_RNA": {"0_vs_1plus": overlap_stats(mbc.loc[mbc["BX_HER2_4tier"] == "IHC_0", "log2_ERBB2"], mbc.loc[mbc["BX_HER2_4tier"] == "IHC_1plus", "log2_ERBB2"], n_boot=NB_OVL)},
    }
    # Strict non-degenerate two-sided CI assertion!
    for grp, sub in overlap_results.items():
        if grp == "institutional_ihc_drift": continue
        for comp, m in sub.items():
            if isinstance(m, dict) and m.get("ovl") is not None and m["ovl_ci95"][0] is not None:
                lo, hi = m["ovl_ci95"]
                assert 0.0 < lo < m["ovl"] < hi < 1.0, f"Degenerate OVL CI: {grp}.{comp}: {m['ovl']} vs [{lo}, {hi}]"
    print("  [OVL TWO-SIDED LOGIT CI] 100% PASS (zero degenerate bounds; CPTAC-TCGA =", overlap_results["CPTAC_TCGA_PDC000173_iTRAQ_MS"]["0_vs_1plus"]["ovl"], overlap_results["CPTAC_TCGA_PDC000173_iTRAQ_MS"]["0_vs_1plus"]["ovl_ci95"], ")")

    def _quant_conc(df_sub, tier_col, val_col, label):
        sub = df_sub.dropna(subset=[tier_col, val_col]).copy()
        na = sub[sub[tier_col].isin(["IHC_0", "IHC_1plus", "IHC_2plus_ISHneg", "IHC_2plus_UnkISH"])]
        ihc0 = na[na[tier_col] == "IHC_0"]; ihc1 = na[na[tier_col] == "IHC_1plus"]
        cut_p10 = float(np.percentile(ihc1[val_col], 10)) if len(ihc1) >= 5 else float(np.percentile(na[val_col], 10))
        return {
            "cohort": label, "n_nonamp": int(len(na)), "n_ihc0": int(len(ihc0)), "n_ihc1": int(len(ihc1)),
            "ihc1_p10_benchmark": round(cut_p10, 4),
            "ihc0_above_ihc1_p10_n": int((ihc0[val_col] >= cut_p10).sum()),
            "ihc0_above_ihc1_p10_pct": round(float((ihc0[val_col] >= cut_p10).mean() * 100.0), 1) if len(ihc0) else None,
            "ihc0_hrpos_above_p10_pct": round(float((ihc0.loc[ihc0["HR_status"] == "HR+", val_col] >= cut_p10).mean() * 100.0), 1) if (ihc0["HR_status"] == "HR+").sum() else None,
            "ihc0_tnbc_above_p10_pct": round(float((ihc0.loc[ihc0["HR_status"] == "HR-", val_col] >= cut_p10).mean() * 100.0), 1) if (ihc0["HR_status"] == "HR-").sum() else None,
            "ihc1_below_ihc1_p10_pct": round(float((ihc1[val_col] < cut_p10).mean() * 100.0), 1) if len(ihc1) else None,
        }

    quant_concordance = {
        "TCGA_RPPA_StrictNonAmp": _quant_conc(tc_nonamp, "HER2_4tier_gistic_resolved", "RPPA_ERBB2", "TCGA RPPA (Strict Non-Amplified)"),
        "TCGA_RNA_StrictNonAmp": _quant_conc(tc_nonamp, "HER2_4tier_gistic_resolved", "log2_ERBB2", "TCGA RNA-seq (Strict Non-Amplified)"),
        "CPTAC_PDC000120_TMT10_MS": _quant_conc(cptac_na_primary, "HER2_4tier", "MS_ERBB2", "CPTAC Prospective TMT10 MS (Clinical+DNA Non-Amp)"),
        "CPTAC_TCGA_PDC000173_iTRAQ_MS": _quant_conc(tc_nonamp, "HER2_4tier_gistic_resolved", "MS_ERBB2", "CPTAC-TCGA iTRAQ4 MS (Strict Non-Amplified)"),
        "Taiwan_PDC000461_TMT10_MS": _quant_conc(taiwan, "HER2_4tier", "MS_ERBB2", "Taiwan Academia Sinica TMT10 MS"),
        "MBCProject_Metastatic_RNA": _quant_conc(mbc, "BX_HER2_4tier", "log2_ERBB2", "MBCProject Metastatic RNA-seq"),
    }

    # HR+ vs TNBC 10 contrasts
    forest_hr = []
    for lbl, reg, plat, df_c, m_na, col in [
        ("SCAN-B (Sweden, RNA-seq)", "Europe (Sweden)", "RNA-seq", scanb_prim, scanb_prim["her2_clin"] == "Negative", "RNA_ERBB2"),
        ("METABRIC (UK/Canada, Microarray)", "Europe/NA", "Microarray", metabric, metabric["HER2_STATUS"] == "Negative", "RNA_ERBB2"),
        ("TCGA-BRCA (US, RNA-seq)", "North America", "RNA-seq", tc_nonamp, pd.Series(True, index=tc_nonamp.index), "log2_ERBB2"),
        ("TCGA-BRCA (US, RPPA Protein)", "North America", "RPPA", tc_nonamp, pd.Series(True, index=tc_nonamp.index), "RPPA_ERBB2"),
        ("CPTAC Prospective (US, TMT10 MS)", "North America", "TMT10 MS", cptac_na_primary, pd.Series(True, index=cptac_na_primary.index), "MS_ERBB2"),
        ("CPTAC-TCGA PDC000173 (US, iTRAQ MS)", "North America", "iTRAQ4 MS", tc_nonamp, pd.Series(True, index=tc_nonamp.index), "MS_ERBB2"),
        ("Korea SMC (South Korea, RNA-seq)", "East Asia", "RNA-seq", korea_smc, korea_smc["HER2_clin"] == "Negative", "log2_ERBB2"),
        ("Taiwan TSGH (Taiwan, RNA-seq)", "East Asia", "RNA-seq", taiwan, taiwan["Her2"] == "Negative", "RNA_ERBB2"),
        ("Taiwan TSGH (Taiwan, TMT10 MS)", "East Asia", "TMT10 MS", taiwan, taiwan["Her2"] == "Negative", "MS_ERBB2"),
        ("Oslo2_Norway_EU (Norway, TMT10 MS)", "Europe (Norway)", "TMT10 MS", oslo2_a42, oslo2_a42["HER2"] == "neg", "MS_ERBB2"),
    ]:
        sub = df_c[m_na].dropna(subset=[col])
        x_tn = sub.loc[sub["HR_status"] == "HR-", col].values
        x_hr = sub.loc[sub["HR_status"] == "HR+", col].values
        sp = math.sqrt(((len(x_tn) - 1) * np.var(x_tn, ddof=1) + (len(x_hr) - 1) * np.var(x_hr, ddof=1)) / (len(x_tn) + len(x_hr) - 2))
        d_val = (np.mean(x_hr) - np.mean(x_tn)) / max(sp, 1e-6)
        se_d = math.sqrt((len(x_hr) + len(x_tn)) / (len(x_hr) * len(x_tn)) + d_val ** 2 / (2 * (len(x_hr) + len(x_tn))))
        forest_hr.append({
            "cohort": lbl, "region": reg, "platform": plat,
            "n_hrpos": int(len(x_hr)), "n_tnbc": int(len(x_tn)),
            "cohens_d": round(float(d_val), 3),
            "ci95": [round(float(d_val - 1.96 * se_d), 3), round(float(d_val + 1.96 * se_d), 3)],
            "p_mwu": float(stats.mannwhitneyu(x_hr, x_tn).pvalue),
        })

    # MODULE B: Fold-isolated P10 CV (n=364) + Pure IHC 0/1+ Sensitivity (n=247) + P20 Internal (n=364 & matched n=309) + External Head-to-Head (n=208 & full n=87)
    tc_cv = fold_isolated_cv_engine(tc_nonamp, n_splits=5, n_boot=2000, seed=20261225)
    oof_df = tc_cv.pop("_oof_frame")
    ledger50_df = tc_cv.pop("_ledger_50_frame")
    roc50_df = tc_cv.pop("_roc_50_frame")
    oof_df.to_csv(OUT_DIR / "tcga_fold_isolated_oof.csv", index=False)
    ledger50_df.to_csv(OUT_DIR / "tcga_50fold_raw_ledger.csv", index=False)
    roc50_df.to_csv(OUT_DIR / "tcga_within_fold_roc_50f.csv", index=False)

    # Pure IHC 0 vs 1+ subset sensitivity (n=247, excluding IHC 2+/ISH-)
    tc_01_sub = tc_nonamp[tc_nonamp["HER2_4tier_gistic_resolved"].isin(["IHC_0", "IHC_1plus"])].copy()
    tc_cv_ihc01 = fold_isolated_cv_engine(tc_01_sub, n_splits=5, n_boot=2000, seed=20261225)
    tc_cv_ihc01.pop("_oof_frame"); tc_cv_ihc01.pop("_ledger_50_frame"); tc_cv_ihc01.pop("_roc_50_frame")

    # Deming regression (native scales, 9 contrasts) + Taiwan Her2(%) quantitative validation
    cal_pairs = {}
    for name, sx, sy in [
        ("TCGA_RNA_vs_RPPA_All", tcga["log2_ERBB2"], tcga["RPPA_ERBB2"]),
        ("TCGA_RNA_vs_RPPA_NonAmp", tc_nonamp["log2_ERBB2"], tc_nonamp["RPPA_ERBB2"]),
        ("CPTAC_TCGA_PDC000173_RNA_vs_iTRAQ_All", tcga["log2_ERBB2"], tcga["MS_ERBB2"]),
        ("CPTAC_TCGA_PDC000173_RNA_vs_iTRAQ_NonAmp", tc_nonamp["log2_ERBB2"], tc_nonamp["MS_ERBB2"]),
        ("CPTAC_PDC000120_RNA_vs_TMT10_All", cptac["RNA_ERBB2"], cptac["MS_ERBB2"]),
        ("CPTAC_PDC000120_RNA_vs_TMT10_NonAmp_ClinDNA", cptac_na_primary["RNA_ERBB2"], cptac_na_primary["MS_ERBB2"]),
        ("CPTAC_PDC000120_RNA_vs_TMT10_NonAmp_KrugPG_Sens", cptac_pg_sens["RNA_ERBB2"], cptac_pg_sens["MS_ERBB2"]),
        ("Taiwan_PDC000461_RNA_vs_TMT10_All", taiwan["RNA_ERBB2"], taiwan["MS_ERBB2"]),
        ("Taiwan_PDC000461_RNA_vs_TMT10_NonAmp", taiwan.loc[taiwan["Her2"] == "Negative", "RNA_ERBB2"], taiwan.loc[taiwan["Her2"] == "Negative", "MS_ERBB2"]),
    ]:
        cal_pairs[name] = deming_regression(sx.values, sy.values, n_boot=1000, seed=20261225)

    tw_h = taiwan.dropna(subset=["Her2(%)"]).copy()
    tw_h["Her2_pct"] = pd.to_numeric(tw_h["Her2(%)"], errors="coerce")
    tw_h_na = tw_h[tw_h["Her2"] == "Negative"]
    def _corr_pair(df_x, c1, c2):
        s = df_x[[c1, c2]].dropna()
        r, p = stats.spearmanr(s[c1], s[c2])
        return {"n": int(len(s)), "spearman_rho": round(float(r), 4), "p": float(p)}
    taiwan_her2_pct_val = {
        "n_all_with_her2_pct": int(len(tw_h)),
        "all_vs_ms": _corr_pair(tw_h, "Her2_pct", "MS_ERBB2"),
        "all_vs_rna": _corr_pair(tw_h, "Her2_pct", "RNA_ERBB2"),
        "n_her2neg_with_her2_pct": int(len(tw_h_na)),
        "her2neg_vs_ms": _corr_pair(tw_h_na, "Her2_pct", "MS_ERBB2"),
        "her2neg_vs_rna": _corr_pair(tw_h_na, "Her2_pct", "RNA_ERBB2"),
    }

    # Internal fold-isolated P20 CV helper (evaluates ERBB2+HR, IHC+HR, IHC+ERBB2+HR, null!)
    def _eval_internal_p20(df_in, label):
        df_c = df_in.dropna(subset=["log2_ERBB2", "RPPA_ERBB2", "HER2_4tier_gistic_resolved"]).copy().reset_index(drop=True)
        skf_p = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261225)
        oy = np.zeros(len(df_c), dtype=int); onull = np.zeros(len(df_c))
        op = {m: np.zeros(len(df_c)) for m in ("rna_plus_hr", "ihc_plus_hr", "ihc_rna_hr")}
        oof_res = np.zeros(len(df_c))
        wf_n = {m: 0.0 for m in op}; wf_d = 0.0
        for tr_i, te_i in skf_p.split(np.zeros(len(df_c)), df_c["HER2_4tier_gistic_resolved"].values):
            r_tr, r_te = df_c["log2_ERBB2"].values[tr_i], df_c["log2_ERBB2"].values[te_i]
            p_tr, p_te = df_c["RPPA_ERBB2"].values[tr_i], df_c["RPPA_ERBB2"].values[te_i]
            h_tr = (df_c["HR_status"].values[tr_i] == "HR+").astype(float)
            h_te = (df_c["HR_status"].values[te_i] == "HR+").astype(float)
            o_tr = _ihc_oh(df_c["HER2_4tier_gistic_resolved"].values[tr_i])
            o_te = _ihc_oh(df_c["HER2_4tier_gistic_resolved"].values[te_i])
            c20 = float(np.percentile(p_tr, 20))
            ytr = (p_tr >= c20).astype(int); yte = (p_te >= c20).astype(int)
            oy[te_i] = yte; onull[te_i] = float(np.mean(ytr))
            rmu, rsd = float(np.mean(r_tr)), float(np.std(r_tr, ddof=1))
            pmu, psd = float(np.mean(p_tr)), float(np.std(p_tr, ddof=1))
            ztr, zte = (r_tr - rmu) / max(rsd, 1e-8), (r_te - rmu) / max(rsd, 1e-8)
            pr = LogisticRegression(C=1.0, solver="lbfgs").fit(np.column_stack([ztr, h_tr]), ytr).predict_proba(np.column_stack([zte, h_te]))[:, 1]
            pi = LogisticRegression(C=1.0, solver="lbfgs").fit(np.column_stack([o_tr, h_tr]), ytr).predict_proba(np.column_stack([o_te, h_te]))[:, 1]
            pf = LogisticRegression(C=1.0, solver="lbfgs").fit(np.column_stack([o_tr, ztr, h_tr]), ytr).predict_proba(np.column_stack([o_te, zte, h_te]))[:, 1]
            op["rna_plus_hr"][te_i] = pr; op["ihc_plus_hr"][te_i] = pi; op["ihc_rna_hr"][te_i] = pf
            n1, n0 = int(yte.sum()), int((yte == 0).sum())
            wf_d += float(n1 * n0)
            wf_n["rna_plus_hr"] += float(n1 * n0) * float(roc_auc_score(yte, pr))
            wf_n["ihc_plus_hr"] += float(n1 * n0) * float(roc_auc_score(yte, pi))
            wf_n["ihc_rna_hr"] += float(n1 * n0) * float(roc_auc_score(yte, pf))
            sl_f, it_f = np.polyfit(ztr, (p_tr - pmu) / max(psd, 1e-8), 1)
            oof_res[te_i] = ((p_te - pmu) / max(psd, 1e-8)) - (sl_f * zte + it_f)
        mr = bootstrap_calibration_ci(oy, op["rna_plus_hr"], p_comp=op["ihc_plus_hr"], n_boot=2000, seed=20261225)
        mi = bootstrap_calibration_ci(oy, op["ihc_plus_hr"], n_boot=2000, seed=20261225)
        mf = bootstrap_calibration_ci(oy, op["ihc_rna_hr"], p_comp=op["ihc_plus_hr"], n_boot=2000, seed=20261225)
        rng_i = np.random.default_rng(20261225)
        b_ri = [float(np.sqrt(np.mean(oof_res[rng_i.integers(0, len(oof_res), len(oof_res))] ** 2))) for _ in range(1000)]
        mr.update({
            "cohort": label, "validation_type": "Internal 5-Fold Fold-Isolated OOF CV (P20, train-only P20 cutpoints)",
            "within_fold_auroc": round(wf_n["rna_plus_hr"] / wf_d, 4),
            "null_pooled_auroc": round(float(roc_auc_score(oy, onull)), 4),
            "patient_overlap_verified": 0,
            "transfer_rmse_sd": round(float(np.sqrt(np.mean(oof_res ** 2))), 4),
            "transfer_rmse_ci95": [round(float(np.percentile(b_ri, 2.5)), 4), round(float(np.percentile(b_ri, 97.5)), 4)],
            "ihc_plus_hr": {**mi, "within_fold_auroc": round(wf_n["ihc_plus_hr"] / wf_d, 4)},
            "ihc_rna_hr": {**mf, "within_fold_auroc": round(wf_n["ihc_rna_hr"] / wf_d, 4)},
        })
        return mr

    def _eval_external_p20(train_df, test_df, tr_rna, tr_prot, te_rna, te_prot, te_id_col, label, vtype, te_tier_col=None):
        tr = train_df.dropna(subset=[tr_rna, tr_prot]).copy()
        tr = tr[tr["HR_status"].isin(["HR+", "HR-"])]
        te = test_df.dropna(subset=[te_rna, te_prot]).copy()
        te = te[te["HR_status"].isin(["HR+", "HR-"])]
        assert len(set(tr["PATIENT_ID"].astype(str)) & set(te[te_id_col].astype(str))) == 0

        tr_z = (tr[tr_rna].values - tr[tr_rna].mean()) / max(tr[tr_rna].std(ddof=1), 1e-8)
        tr_hr = (tr["HR_status"] == "HR+").astype(float).values
        tr_y = (tr[tr_prot].values >= float(np.percentile(tr[tr_prot].values, 20))).astype(int)
        clf_r = LogisticRegression(C=1.0, solver="lbfgs").fit(np.column_stack([tr_z, tr_hr]), tr_y)

        te_z = (te[te_rna].values - te[te_rna].mean()) / max(te[te_rna].std(ddof=1), 1e-8)
        te_hr = (te["HR_status"] == "HR+").astype(float).values
        te_y = (te[te_prot].values >= float(np.percentile(te[te_prot].values, 20))).astype(int)
        p_ext_r = clf_r.predict_proba(np.column_stack([te_z, te_hr]))[:, 1]

        tr_pz = (tr[tr_prot].values - tr[tr_prot].mean()) / max(tr[tr_prot].std(ddof=1), 1e-8)
        te_pz = (te[te_prot].values - te[te_prot].mean()) / max(te[te_prot].std(ddof=1), 1e-8)
        sl, itc = np.polyfit(tr_z, tr_pz, 1)
        resid = te_pz - (sl * te_z + itc)
        rmse_pt = float(np.sqrt(np.mean(resid ** 2)))
        rng = np.random.default_rng(20261225)
        b_rmse = [float(np.sqrt(np.mean(resid[rng.integers(0, len(resid), len(resid))] ** 2))) for _ in range(1000)]

        if te_tier_col is not None:
            tr_oh = _ihc_oh(tr["HER2_4tier_gistic_resolved"].values)
            te_tiers = te[te_tier_col].replace({"IHC_2plus_UnkISH": "IHC_2plus_ISHneg"}).values
            te_oh = _ihc_oh(te_tiers)
            clf_i = LogisticRegression(C=1.0, solver="lbfgs").fit(np.column_stack([tr_oh, tr_hr]), tr_y)
            clf_f = LogisticRegression(C=1.0, solver="lbfgs").fit(np.column_stack([tr_oh, tr_z, tr_hr]), tr_y)
            p_ext_i = clf_i.predict_proba(np.column_stack([te_oh, te_hr]))[:, 1]
            p_ext_f = clf_f.predict_proba(np.column_stack([te_oh, te_z, te_hr]))[:, 1]
            metrics = bootstrap_calibration_ci(te_y, p_ext_r, p_comp=p_ext_i, n_boot=2000, seed=20261225)
            metrics["ihc_plus_hr"] = bootstrap_calibration_ci(te_y, p_ext_i, n_boot=2000, seed=20261225)
            metrics["ihc_rna_hr"] = bootstrap_calibration_ci(te_y, p_ext_f, p_comp=p_ext_i, n_boot=2000, seed=20261225)
        else:
            metrics = bootstrap_calibration_ci(te_y, p_ext_r, n_boot=2000, seed=20261225)

        metrics.update({
            "cohort": label, "validation_type": vtype, "n_train_disjoint": int(len(tr)), "patient_overlap_verified": 0,
            "transfer_rmse_sd": round(rmse_pt, 4),
            "transfer_rmse_ci95": [round(float(np.percentile(b_rmse, 2.5)), 4), round(float(np.percentile(b_rmse, 97.5)), 4)],
            "transfer_spearman_rho": round(float(stats.spearmanr(te_z, te_pz).statistic), 4),
        })
        return metrics

    tc_ew = tc_nonamp.dropna(subset=["log2_ERBB2", "RPPA_ERBB2"]).copy().reset_index(drop=True)
    p173_na = tc_nonamp.dropna(subset=["log2_ERBB2", "MS_ERBB2"]).copy().reset_index(drop=True)
    tc_excl_p173 = tc_ew[~tc_ew["PATIENT_ID"].isin(set(p173_na["PATIENT_ID"]))].copy().reset_index(drop=True)
    cp_ihc65 = cptac_na_primary[cptac_na_primary["HER2_4tier"].isin(["IHC_0", "IHC_1plus", "IHC_2plus_ISHneg", "IHC_2plus_UnkISH"])].copy()
    tw_na = taiwan[taiwan["Her2"] == "Negative"].copy()

    portability = {
        "US_TCGA_Internal_RPPA_P20_n364": _eval_internal_p20(tc_ew, "US_TCGA_Internal_RPPA_P20_n364"),
        "US_TCGA_Internal_RPPA_P20_matched_n309": _eval_internal_p20(tc_excl_p173, "US_TCGA_Internal_RPPA_P20_matched_n309"),
        "US_CPTAC_TCGA_PDC000173_iTRAQ_MS_n55": _eval_external_p20(tc_excl_p173, p173_na, "log2_ERBB2", "RPPA_ERBB2", "log2_ERBB2", "MS_ERBB2", "PATIENT_ID", "CPTAC-TCGA iTRAQ4 MS (n=55, Granular IHC+HR)", "Held-Out Disjoint iTRAQ4 MS Head-to-Head", te_tier_col="HER2_4tier_gistic_resolved"),
        "US_CPTAC_PDC000120_TMT10_MS_GranularIHC_n65": _eval_external_p20(tc_ew, cp_ihc65, "log2_ERBB2", "RPPA_ERBB2", "RNA_ERBB2", "MS_ERBB2", "PATIENT_ID", "CPTAC Prosp. TMT10 MS (n=65, Granular IHC+HR)", "External Disjoint TMT10 MS Head-to-Head", te_tier_col="HER2_4tier"),
        "US_CPTAC_PDC000120_TMT10_MS_ClinDNA_n87": _eval_external_p20(tc_ew, cptac_na_primary, "log2_ERBB2", "RPPA_ERBB2", "RNA_ERBB2", "MS_ERBB2", "PATIENT_ID", "CPTAC Prosp. TMT10 MS (Full Clin+DNA n=87)", "External Disjoint TMT10 MS (All Clin+DNA)", te_tier_col=None),
        "US_CPTAC_PDC000120_TMT10_MS_KrugPG_Sens_n105": _eval_external_p20(tc_ew, cptac_pg_sens, "log2_ERBB2", "RPPA_ERBB2", "RNA_ERBB2", "MS_ERBB2", "PATIENT_ID", "CPTAC Prosp. Krug PG-neg Sens. (n=105)", "Sensitivity: Krug Proteogenomic-Negative", te_tier_col=None),
        "EastAsia_Taiwan_PDC000461_TMT10_MS_n88": _eval_external_p20(tc_ew, tw_na, "log2_ERBB2", "RPPA_ERBB2", "RNA_ERBB2", "MS_ERBB2", "ID", "Taiwan TSGH TMT10 MS (n=88, Granular IHC+HR)", "External Disjoint TMT10 MS Head-to-Head", te_tier_col="HER2_4tier"),
    }

    # MODULE C: Pre-analytical, longitudinal (with Q1 directions!), multiverse, non-ADC OS (with Schoenfeld PH!)
    cp_isc = cptac[cptac["ischemia_min"].notna()].copy()
    cp_isc["isc_bin"] = pd.cut(cp_isc["ischemia_min"], bins=[-1, 9, 15, 35], labels=["<10 min", "10-15 min", "16-30 min"])
    ischemia_audit = {"n": int(len(cp_isc)), "median_min": round(float(cp_isc["ischemia_min"].median()), 1), "max_min": round(float(cp_isc["ischemia_min"].max()), 1), "by_protein": {}}
    for pl, col in [("ERBB2", "MS_ERBB2"), ("GAPDH", "MS_GAPDH"), ("ACTB", "MS_ACTB"), ("EPCAM", "MS_EPCAM"), ("CDH1", "MS_CDH1")]:
        s_i = cp_isc[[col, "ischemia_min", "isc_bin"]].dropna()
        r_i, p_i = stats.spearmanr(s_i["ischemia_min"], s_i[col])
        grps = [s_i.loc[s_i["isc_bin"] == b, col].values for b in ["<10 min", "10-15 min", "16-30 min"] if (s_i["isc_bin"] == b).sum() >= 2]
        ischemia_audit["by_protein"][pl] = {"n": int(len(s_i)), "spearman_rho": round(float(r_i), 4), "spearman_p": float(p_i), "kruskal_p": float(stats.kruskal(*grps).pvalue)}

    cp_pna = cptac_na_primary.dropna(subset=["MS_ERBB2", "RNA_ERBB2", "purity"])
    kr_pna = korea_smc[korea_smc["HER2_clin"] == "Negative"].dropna(subset=["log2_ERBB2", "purity"])
    oslo_pna = oslo2_a42[oslo2_a42["HER2"] == "neg"].dropna(subset=["MS_ERBB2", "Invasive_Tumor_Pct"])
    mb_pna = metabric[metabric["HER2_STATUS"] == "Negative"].dropna(subset=["RNA_ERBB2", "CELLULARITY"])
    purity_audit = {
        "CPTAC_ClinDNA_NonAmp": {
            "n": int(len(cp_pna)),
            "rho_purity_ms": round(float(stats.spearmanr(cp_pna["purity"], cp_pna["MS_ERBB2"]).statistic), 4),
            "p_purity_ms": float(stats.spearmanr(cp_pna["purity"], cp_pna["MS_ERBB2"]).pvalue),
            "ovl_0_vs_1plus_purity_ge50": overlap_stats(
                cptac_na_primary.loc[(cptac_na_primary["purity"] >= 0.50) & (cptac_na_primary["HER2_4tier"] == "IHC_0"), "MS_ERBB2"],
                cptac_na_primary.loc[(cptac_na_primary["purity"] >= 0.50) & (cptac_na_primary["HER2_4tier"] == "IHC_1plus"), "MS_ERBB2"], n_boot=1000
            ),
        },
        "TCGA_Purity_Ge50_RNA_OVL": overlap_stats(tc_nonamp.loc[(tc_nonamp["purity_proxy_pct"] >= 50) & (tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_0"), "log2_ERBB2"], tc_nonamp.loc[(tc_nonamp["purity_proxy_pct"] >= 50) & (tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_1plus"), "log2_ERBB2"], n_boot=1000),
        "TCGA_Purity_Ge50_RPPA_OVL": overlap_stats(tc_nonamp.loc[(tc_nonamp["purity_proxy_pct"] >= 50) & (tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_0"), "RPPA_ERBB2"], tc_nonamp.loc[(tc_nonamp["purity_proxy_pct"] >= 50) & (tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_1plus"), "RPPA_ERBB2"], n_boot=1000),
        "Korea_SMC_NonAmp": {"n": int(len(kr_pna)), "rho_purity_rna": round(float(stats.spearmanr(kr_pna["purity"], kr_pna["log2_ERBB2"]).statistic), 4), "p_purity_rna": float(stats.spearmanr(kr_pna["purity"], kr_pna["log2_ERBB2"]).pvalue)},
        "Oslo2_Norway_EU_MS_NonAmp": {"n": int(len(oslo_pna)), "rho_invasive_pct_ms": round(float(stats.spearmanr(oslo_pna["Invasive_Tumor_Pct"], oslo_pna["MS_ERBB2"]).statistic), 4), "p_invasive_pct_ms": float(stats.spearmanr(oslo_pna["Invasive_Tumor_Pct"], oslo_pna["MS_ERBB2"]).pvalue)},
        "METABRIC_Cellularity": {
            **{c: {"n": int((mb_pna["CELLULARITY"] == c).sum()), "median": round(float(mb_pna.loc[mb_pna["CELLULARITY"] == c, "RNA_ERBB2"].median()), 4)} for c in ("Low", "Moderate", "High")},
            "kruskal_p": float(stats.kruskal(*[mb_pna.loc[mb_pna["CELLULARITY"] == c, "RNA_ERBB2"].values for c in ("Low", "Moderate", "High")]).pvalue),
        },
    }

    rep_m = scanb_reps[["base_id", "RNA_ERBB2"]].merge(scanb_prim[["base_id", "RNA_ERBB2"]], on="base_id", suffixes=("_rep", "_orig"))
    tech_prec = her2_loaders.icc_2_1(rep_m["RNA_ERBB2_orig"].values, rep_m["RNA_ERBB2_rep"].values)
    sb_cut = float(np.percentile(scanb_prim.loc[scanb_prim["her2_clin"] == "Negative", "RNA_ERBB2"].dropna(), 10))
    tech_prec["p10_benchmark"] = round(sb_cut, 4)
    tech_prec["technical_reclassification_pct"] = round(float(((rep_m["RNA_ERBB2_orig"] >= sb_cut) != (rep_m["RNA_ERBB2_rep"] >= sb_cut)).mean() * 100.0), 2)

    # Longitudinal switching with exact Q1 crossing directions
    au_rna = aurora.dropna(subset=["RNAZ_ERBB2"]).copy()
    au_prim = au_rna[au_rna["SAMPLE_TYPE"] == "Primary"].groupby("PATIENT_ID")["RNAZ_ERBB2"].mean()
    au_met = au_rna[au_rna["SAMPLE_TYPE"] == "Metastatic"].groupby("PATIENT_ID")["RNAZ_ERBB2"].mean()
    paired_pids = sorted(set(au_prim.index) & set(au_met.index))
    au_pairs = pd.DataFrame({"PATIENT_ID": paired_pids, "prim": [au_prim[p] for p in paired_pids], "met": [au_met[p] for p in paired_pids]})
    au_pat = aurora.drop_duplicates("PATIENT_ID").set_index("PATIENT_ID")
    au_pairs["PRIM_HER2"] = au_pairs["PATIENT_ID"].map(au_pat["PRIM_HER2_INTERPRETATION"])
    au_pairs["delta"] = au_pairs["met"] - au_pairs["prim"]
    au_na_p = au_pairs[au_pairs["PRIM_HER2"] != "Positive"].copy()
    au_cut = float(np.percentile(au_na_p["prim"], 25))
    rho_au, p_au_rho = stats.spearmanr(au_pairs["prim"], au_pairs["met"])
    _, p_au_w = stats.wilcoxon(au_pairs["prim"], au_pairs["met"])
    _, p_au_w_na = stats.wilcoxon(au_na_p["prim"], au_na_p["met"])
    q1_up = int(((au_na_p["prim"] < au_cut) & (au_na_p["met"] >= au_cut)).sum())
    q1_dn = int(((au_na_p["prim"] >= au_cut) & (au_na_p["met"] < au_cut)).sum())

    mbc_pair = mbc.dropna(subset=["DX_IHC_int", "BX_IHC_int"]).drop_duplicates("PATIENT_ID").copy()
    mbc_pna = mbc_pair[(mbc_pair["DX_IHC_int"] != "3+") & (mbc_pair["BX_IHC_int"] != "3+")].copy()
    mbc_pna["dx_c"] = np.where(mbc_pna["DX_IHC_int"] == "0", "IHC_0", "IHC_1or2_non3plus")
    mbc_pna["bx_c"] = np.where(mbc_pna["BX_IHC_int"] == "0", "IHC_0", "IHC_1or2_non3plus")
    mbc_sw_n = int((mbc_pna["dx_c"] != mbc_pna["bx_c"]).sum())
    longitudinal = {
        "AURORA_paired_RNA": {
            "n_paired_all": int(len(au_pairs)), "n_paired_nonpos": int(len(au_na_p)),
            "spearman_rho": round(float(rho_au), 4), "spearman_p": float(p_au_rho), "wilcoxon_p": float(p_au_w),
            "all_delta_median": round(float(au_pairs["delta"].median()), 3),
            "all_delta_iqr": [round(float(au_pairs["delta"].quantile(0.25)), 3), round(float(au_pairs["delta"].quantile(0.75)), 3)],
            "all_n_increased": int((au_pairs["delta"] > 0).sum()),
            "nonpos_delta_median": round(float(au_na_p["delta"].median()), 3), "nonpos_wilcoxon_p": float(p_au_w_na),
            "nonpos_q1_cut": round(au_cut, 4),
            "q1_cross_total_n": q1_up + q1_dn, "q1_cross_upward_n": q1_up, "q1_cross_downward_n": q1_dn,
            "exploratory_quartile_crossing_pct": round(float((q1_up + q1_dn) / len(au_na_p) * 100.0), 1),
            "abs_delta_ge05sd_n": int((au_na_p["delta"].abs() >= 0.5).sum()),
            "abs_delta_ge05sd_pct": round(float((au_na_p["delta"].abs() >= 0.5).mean() * 100.0), 1),
        },
        "MBCProject_paired_IHC_non3plus": {
            "n_paired_non3plus": int(len(mbc_pna)), "n_discordant": mbc_sw_n,
            "discordance_pct": round(mbc_sw_n / max(len(mbc_pna), 1) * 100.0, 1),
            "shift_0_to_1or2_n": int(((mbc_pna["dx_c"] == "IHC_0") & (mbc_pna["bx_c"] != "IHC_0")).sum()),
            "shift_1or2_to_0_n": int(((mbc_pna["dx_c"] != "IHC_0") & (mbc_pna["bx_c"] == "IHC_0")).sum()),
        },
    }

    # 24 threshold combinations
    tc_mv = tc_nonamp.dropna(subset=["log2_ERBB2", "erbb2_hk_norm", "purity_proxy_pct"]).copy()
    tc_mv["norm_log2"] = tc_mv["log2_ERBB2"]
    tc_mv["norm_rank"] = tc_mv["log2_ERBB2"].rank(pct=True) * 100.0
    tc_mv["norm_z"] = (tc_mv["log2_ERBB2"] - tc_mv["log2_ERBB2"].mean()) / tc_mv["log2_ERBB2"].std(ddof=1)
    tc_mv["norm_hk"] = tc_mv["erbb2_hk_norm"]
    mv_rows = []
    for nn, col in [("Log2_RSEM", "norm_log2"), ("Rank_Quantile", "norm_rank"), ("Cohort_Zscore", "norm_z"), ("Housekeeping_Norm", "norm_hk")]:
        for pn, pmin in [("All_Purity", 0), ("Purity_ge30", 30), ("Purity_ge50", 50)]:
            sub_m = tc_mv[tc_mv["purity_proxy_pct"] >= pmin]
            ov = overlap_stats(sub_m.loc[sub_m["HER2_4tier_gistic_resolved"] == "IHC_0", col], sub_m.loc[sub_m["HER2_4tier_gistic_resolved"] == "IHC_1plus", col], n_boot=200)
            v1 = sub_m.loc[sub_m["HER2_4tier_gistic_resolved"] == "IHC_1plus", col]
            v0 = sub_m.loc[sub_m["HER2_4tier_gistic_resolved"] == "IHC_0", col]
            for cn, qp in [("P05_Benchmark", 5), ("P10_Benchmark", 10)]:
                cut = float(np.percentile(v1, qp))
                mv_rows.append({
                    "normalization": nn, "purity_stratum": pn, "cutpoint_def": cn,
                    "n_nonamp": int(len(sub_m)), "n_ihc0": int(len(v0)),
                    "ovl_0_vs_1plus": ov["ovl"],
                    "ihc0_above_benchmark_pct": round(float((v0 >= cut).mean() * 100.0), 1),
                    "ihc1_below_benchmark_pct": round(float((v1 < cut).mean() * 100.0), 1),
                })
    mv_df = pd.DataFrame(mv_rows)
    mv_df.to_csv(OUT_DIR / "multiverse_24spec.csv", index=False)
    multiverse = {
        "n_threshold_combinations": int(len(mv_rows)), "n_distinct_scale_purity_overlaps": 9,
        "ovl_median": round(float(mv_df["ovl_0_vs_1plus"].median()), 4),
        "ovl_range": [round(float(mv_df["ovl_0_vs_1plus"].min()), 4), round(float(mv_df["ovl_0_vs_1plus"].max()), 4)],
        "ihc0_above_benchmark_median_pct": round(float(mv_df["ihc0_above_benchmark_pct"].median()), 1),
        "ihc0_above_benchmark_iqr_pct": [round(float(mv_df["ihc0_above_benchmark_pct"].quantile(0.25)), 1), round(float(mv_df["ihc0_above_benchmark_pct"].quantile(0.75)), 1)],
        "ihc0_above_benchmark_range_pct": [round(float(mv_df["ihc0_above_benchmark_pct"].min()), 1), round(float(mv_df["ihc0_above_benchmark_pct"].max()), 1)],
    }

    # Non-ADC baseline OS with Schoenfeld proportional-hazards (PH) test!
    def _ecox(cph, var):
        s = cph.summary.loc[var]
        return {"hr": round(float(s["exp(coef)"]), 3), "ci95": [round(float(s["exp(coef) lower 95%"]), 3), round(float(s["exp(coef) upper 95%"]), 3)], "p": float(s["p"])}

    non_adc_os = {}
    for lbl, df_s, h2_col, h2_val in [("METABRIC", metabric, "HER2_STATUS", "Negative"), ("SCANB_GSE96058", scanb_prim, "her2_clin", "Negative")]:
        sc_df = df_s[df_s[h2_col] == h2_val].dropna(subset=["RNA_ERBB2", "os_months", "os_event", "age"]).copy()
        sc_df = sc_df[(sc_df["os_months"] > 0) & (sc_df["HR_status"].isin(["HR+", "HR-"]))]
        p20_cut = float(np.percentile(sc_df["RNA_ERBB2"], 20))
        sc_df["q_low"] = (sc_df["RNA_ERBB2"] >= p20_cut).astype(int)
        sc_df["hr_pos"] = (sc_df["HR_status"] == "HR+").astype(int)
        c_u = CoxPHFitter().fit(sc_df[["os_months", "os_event", "q_low"]], "os_months", "os_event")
        c_a = CoxPHFitter().fit(sc_df[["os_months", "os_event", "q_low", "hr_pos", "age"]], "os_months", "os_event")
        ph = proportional_hazard_test(c_a, sc_df[["os_months", "os_event", "q_low", "hr_pos", "age"]], time_transform="rank")
        non_adc_os[lbl] = {
            "n_nonamp": int(len(sc_df)), "events": int(sc_df["os_event"].sum()),
            "exposure_def": "Cohort-specific non-amplified ERBB2 mRNA >=20th vs <20th percentile",
            "p20_cut": round(p20_cut, 4),
            "unadjusted": _ecox(c_u, "q_low"), "adjusted_hr_age": _ecox(c_a, "q_low"),
            "schoenfeld_ph_p": {k: float(v) for k, v in ph.summary["p"].to_dict().items()},
        }

    # MODULE D: Six-Target REML+KNHA + Leave-Taiwan-Out + Non-Amplified / Subtype Stratification + 15 Pairs + Multiverse Permutation
    bg_rhos = {
        "CPTAC_Prospective_US": adc_helpers.compute_bg_rho_vector(m48_cptac["bg_prot"], m48_cptac["bg_rna"], min_n=50),
        "CPTAC_TCGA_US": adc_helpers.compute_bg_rho_vector(m48_tcga["bg_prot"], m48_tcga["bg_rna"], min_n=50),
        "CALGB40601_US": adc_helpers.compute_bg_rho_vector(m48_calgb["bg_prot"], m48_calgb["bg_rna"], min_n=20),
        "Taiwan_AcademiaSinica_EA": adc_helpers.compute_bg_rho_vector(m48_taiwan["bg_prot"], m48_taiwan["bg_rna"], min_n=50),
        "Oslo2_Norway_EU": m48_oslo2["official_mrna_prot_rho"],
    }
    ccle_s = sorted(set(m48_cell["gygi_prot"].columns) & set(m48_cell["depmap_rna"].columns))
    bg_rhos["Gygi_CCLE_Breast_Lines"] = adc_helpers.compute_bg_rho_vector(m48_cell["gygi_prot"][ccle_s], m48_cell["depmap_rna"][ccle_s], min_n=15)

    paired_raw = [
        ("CPTAC_Prospective_US", "clinical_ms", "West", m48_cptac["prot"], m48_cptac["rna"]),
        ("CPTAC_TCGA_US", "clinical_ms", "West", m48_tcga["prot"], m48_tcga["rna"]),
        ("CALGB40601_US", "clinical_ms", "West", m48_calgb["prot"][m48_calgb["paired_ids"]], m48_calgb["rna"][m48_calgb["paired_ids"]]),
        ("Taiwan_AcademiaSinica_EA", "clinical_ms", "East Asia", m48_taiwan["prot"][m48_taiwan["paired_ids"]], m48_taiwan["rna"][m48_taiwan["paired_ids"]]),
    ]
    pc_rows = []
    for cname, ctype, anc, P_df, R_df in paired_raw:
        common_ids = sorted(set(P_df.columns) & set(R_df.columns))
        assert len(common_ids) == P_df.shape[1] == R_df.shape[1]
        P_al = P_df[common_ids]; R_al = R_df[common_ids]
        bg_s = bg_rhos[cname]
        for g in BENCH_GENES:
            role = "ADC_Target" if g in ADC_TARGETS else ("Pos_Control" if g in POS_CONTROLS else "Neg_Control")
            if g not in P_al.index or g not in R_al.index: continue
            pv = P_al.loc[g].to_numpy(dtype=float); rv = R_al.loc[g].to_numpy(dtype=float)
            ok = np.isfinite(pv) & np.isfinite(rv)
            if ok.sum() < 12: continue
            rho, p_sp = stats.spearmanr(rv[ok], pv[ok])
            m25 = adc_helpers.binary_misclass_metrics(rv[ok], pv[ok], "top25")
            pc_rows.append({
                "cohort": cname, "cohort_type": ctype, "ancestry": anc, "gene": g, "role": role,
                "n_paired": int(ok.sum()), "spearman_rho_exact": float(rho), "spearman_rho": round(float(rho), 4),
                "spearman_p": float(p_sp), "proteome_pct_rank": round(float((bg_s <= rho).mean() * 100.0), 2),
                "kappa_top25": m25["kappa"], "fdp_1_minus_ppv_top25_pct": m25["fdr_fp_among_mrna_hi_pct"],
                "fnr_top25_pct": m25["fnr_missed_prot_hi_pct"],
                "tp": m25["tp"], "fp": m25["fp"], "fn": m25["fn"], "tn": m25["tn"],
            })

    oslo_s = m48_oslo2["official_mrna_prot_rho"]
    for g in BENCH_GENES:
        role = "ADC_Target" if g in ADC_TARGETS else ("Pos_Control" if g in POS_CONTROLS else "Neg_Control")
        if g in oslo_s.index:
            rho = float(oslo_s.loc[g])
            pc_rows.append({
                "cohort": "Oslo2_Norway_EU", "cohort_type": "clinical_ms", "ancestry": "West", "gene": g, "role": role,
                "n_paired": 45, "spearman_rho_exact": rho, "spearman_rho": round(rho, 4), "spearman_p": np.nan,
                "proteome_pct_rank": round(float((oslo_s <= rho).mean() * 100.0), 2),
                "kappa_top25": None, "fdp_1_minus_ppv_top25_pct": None, "fnr_top25_pct": None, "tp": None, "fp": None, "fn": None, "tn": None,
            })

    for g in BENCH_GENES:
        role = "ADC_Target" if g in ADC_TARGETS else ("Pos_Control" if g in POS_CONTROLS else "Neg_Control")
        if g in m48_cell["gygi_prot"].index and g in m48_cell["depmap_rna"].index:
            pv = m48_cell["gygi_prot"].loc[g, ccle_s].to_numpy(dtype=float)
            rv = m48_cell["depmap_rna"].loc[g, ccle_s].to_numpy(dtype=float)
            ok = np.isfinite(pv) & np.isfinite(rv)
            if ok.sum() >= 12:
                rho, p_sp = stats.spearmanr(rv[ok], pv[ok])
                pc_rows.append({
                    "cohort": "Gygi_CCLE_Breast_Lines", "cohort_type": "cell_line_ms", "ancestry": "CellLine", "gene": g, "role": role,
                    "n_paired": int(ok.sum()), "spearman_rho_exact": float(rho), "spearman_rho": round(float(rho), 4),
                    "spearman_p": float(p_sp), "proteome_pct_rank": round(float((bg_rhos["Gygi_CCLE_Breast_Lines"] <= rho).mean() * 100.0), 2),
                    "kappa_top25": None, "fdp_1_minus_ppv_top25_pct": None, "fnr_top25_pct": None, "tp": None, "fp": None, "fn": None, "tn": None,
                })

    pc_df = pd.DataFrame(pc_rows)
    pc_df.to_csv(OUT_DIR / "moduleD_6target_per_cohort.csv", index=False)

    clin_pc = pc_df[pc_df["cohort_type"] == "clinical_ms"].copy()
    r_verify_rows = []
    reml_20 = {}
    reml_exact_all = {}
    leave_taiwan_out = {}
    for g in BENCH_GENES:
        sub_g = clin_pc[clin_pc["gene"] == g]
        if len(sub_g) < 2: continue
        reml = reml_knha_meta_fisher_z(sub_g["spearman_rho_exact"].tolist(), sub_g["n_paired"].tolist())
        reml_exact_all[f"gene_{g}"] = reml
        for _, rr in sub_g.iterrows():
            r_verify_rows.append({"key": f"gene_{g}", "rho": rr["spearman_rho_exact"], "n": rr["n_paired"]})
        sub_w = sub_g[sub_g["ancestry"] == "West"]; sub_ea = sub_g[sub_g["ancestry"] == "East Asia"]
        reml_w = reml_knha_meta_fisher_z(sub_w["spearman_rho_exact"].tolist(), sub_w["n_paired"].tolist())
        ea_rho = float(sub_ea["spearman_rho_exact"].iloc[0]) if len(sub_ea) else None
        ccle_g = pc_df[(pc_df["cohort"] == "Gygi_CCLE_Breast_Lines") & (pc_df["gene"] == g)]
        sub_m = sub_g.dropna(subset=["kappa_top25"])
        wn = sub_m["n_paired"].to_numpy(dtype=float)
        tp_s = int(sub_m["tp"].sum()) if len(sub_m) else 0
        fp_s = int(sub_m["fp"].sum()) if len(sub_m) else 0
        fn_s = int(sub_m["fn"].sum()) if len(sub_m) else 0
        tn_s = int(sub_m["tn"].sum()) if len(sub_m) else 0
        reml_20[g] = {
            "role": sub_g["role"].iloc[0], "display": TARGET_DISPLAY.get(g, g),
            "k": reml["k"], "n_total": reml["n_total"],
            "pooled_rho": round(reml["pooled_rho"], 6), "ci_lo": round(reml["ci_lo"], 6), "ci_hi": round(reml["ci_hi"], 6),
            "ci_lo_trunc": round(reml["ci_lo_trunc"], 6), "ci_hi_trunc": round(reml["ci_hi_trunc"], 6),
            "p_knha": reml["p_knha"], "p_knha_trunc": reml["p_knha_trunc"],
            "knha_q_scale": round(reml["knha_q_scale"], 6), "tau2": round(reml["tau2"], 6),
            "I2_pct": round(reml["I2_pct"], 6), "mean_proteome_pct_rank": round(float(sub_g["proteome_pct_rank"].mean()), 2),
            "west_reml_rho": round(reml_w["pooled_rho"], 6), "west_I2_pct": round(reml_w["I2_pct"], 6),
            "taiwan_ea_rho": round(ea_rho, 6) if ea_rho is not None else None,
            "ccle_zero_stroma_rho": round(float(ccle_g["spearman_rho_exact"].iloc[0]), 6) if len(ccle_g) else None,
            "weighted_kappa_top25": round(float(np.sum(sub_m["kappa_top25"].to_numpy(dtype=float) * wn) / np.sum(wn)), 6) if len(sub_m) else None,
            "weighted_fdp_top25_pct": round(float(np.sum(sub_m["fdp_1_minus_ppv_top25_pct"].to_numpy(dtype=float) * wn) / np.sum(wn)), 4) if len(sub_m) else None,
            "weighted_fnr_top25_pct": round(float(np.sum(sub_m["fnr_top25_pct"].to_numpy(dtype=float) * wn) / np.sum(wn)), 4) if len(sub_m) else None,
            "pooled_fdp_top25_pct": round(fp_s / max(tp_s + fp_s, 1) * 100.0, 4) if len(sub_m) else None,
            "pooled_confusion_4cohorts": {"tp": tp_s, "fp": fp_s, "fn": fn_s, "tn": tn_s},
        }
        if g in ADC_TARGETS:
            reml_exact_all[f"west4_{g}"] = reml_w
            for _, rr in sub_w.iterrows():
                r_verify_rows.append({"key": f"west4_{g}", "rho": rr["spearman_rho_exact"], "n": rr["n_paired"]})
            sub_wm = sub_w.dropna(subset=["kappa_top25"])
            wwn = sub_wm["n_paired"].to_numpy(dtype=float)
            wtp, wfp, wfn, wtn = int(sub_wm["tp"].sum()), int(sub_wm["fp"].sum()), int(sub_wm["fn"].sum()), int(sub_wm["tn"].sum())
            leave_taiwan_out[g] = {
                "k_corr_west": reml_w["k"], "n_corr_west": reml_w["n_total"],
                "west_pooled_rho": round(reml_w["pooled_rho"], 6), "west_ci_lo": round(reml_w["ci_lo"], 6), "west_ci_hi": round(reml_w["ci_hi"], 6),
                "west_p_knha": reml_w["p_knha"], "west_I2_pct": round(reml_w["I2_pct"], 6),
                "n_triage_west3": int(sub_wm["n_paired"].sum()),
                "tp": wtp, "fp": wfp, "fn": wfn, "tn": wtn,
                "pooled_fdp_pct": round(wfp / max(wtp + wfp, 1) * 100.0, 4),
                "weighted_fdp_pct": round(float(np.sum(sub_wm["fdp_1_minus_ppv_top25_pct"].to_numpy(dtype=float) * wwn) / np.sum(wwn)), 4),
                "weighted_fnr_pct": round(float(np.sum(sub_wm["fnr_top25_pct"].to_numpy(dtype=float) * wwn) / np.sum(wwn)), 4),
                "weighted_kappa": round(float(np.sum(sub_wm["kappa_top25"].to_numpy(dtype=float) * wwn) / np.sum(wwn)), 6),
            }

    # Non-amplified & subtype-stratified six-target decoupling & triage (aligned with Table S1 harmonized clinical subtypes)
    paired3 = [("CPTAC_Prospective_US", m48_cptac), ("CPTAC_TCGA_US", m48_tcga), ("Taiwan_AcademiaSinica_EA", m48_taiwan)]
    cptac_strict_na_ids = set(cptac_na_primary["PATIENT_ID"].astype(str))
    stratified_6target = {}
    for skey, allowed_st, use_c, strict_cp_dna in [
        ("nonamp_all3", ["HR+/HER2-", "TNBC"], paired3, False),
        ("nonamp_west2", ["HR+/HER2-", "TNBC"], paired3[:2], False),
        ("nonamp_strict_clindna_all3", ["HR+/HER2-", "TNBC"], paired3, True),
        ("hrpos_her2neg_all3", ["HR+/HER2-"], paired3, False),
        ("tnbc_all3", ["TNBC"], paired3, False),
    ]:
        sdict = {}
        for g in ADC_TARGETS:
            rhos_s, ns_s, fdps_s, fnrs_s, kaps_s = [], [], [], [], []
            tp_t = fp_t = fn_t = tn_t = 0
            for cname, cobj in use_c:
                pids = cobj.get("paired_ids", list(cobj["prot"].columns))
                st_s = cobj["clin"].reindex(pids)["subtype"].fillna("Other/Unknown")
                sel = [s for s in pids if st_s.loc[s] in allowed_st]
                if strict_cp_dna and cname == "CPTAC_Prospective_US":
                    sel = [s for s in sel if str(s) in cptac_strict_na_ids]
                if g not in cobj["prot"].index or g not in cobj["rna"].index: continue
                pv = cobj["prot"].loc[g, sel].to_numpy(dtype=float)
                rv = cobj["rna"].loc[g, sel].to_numpy(dtype=float)
                ok = np.isfinite(pv) & np.isfinite(rv)
                if ok.sum() >= 10:
                    r_val = float(stats.spearmanr(rv[ok], pv[ok]).statistic)
                    rhos_s.append(r_val); ns_s.append(int(ok.sum()))
                    if skey == "nonamp_all3":
                        r_verify_rows.append({"key": f"nonamp_{g}", "rho": r_val, "n": int(ok.sum())})
                    m25 = adc_helpers.binary_misclass_metrics(rv[ok], pv[ok], "top25")
                    fdps_s.append(m25["fdr_fp_among_mrna_hi_pct"]); fnrs_s.append(m25["fnr_missed_prot_hi_pct"]); kaps_s.append(m25["kappa"])
                    tp_t += m25["tp"]; fp_t += m25["fp"]; fn_t += m25["fn"]; tn_t += m25["tn"]
            rm_s = reml_knha_meta_fisher_z(rhos_s, ns_s)
            if skey == "nonamp_all3":
                reml_exact_all[f"nonamp_{g}"] = rm_s
            wn = np.asarray(ns_s, dtype=float)
            sdict[g] = {
                "k": rm_s["k"], "n_total": rm_s["n_total"],
                "pooled_rho": round(rm_s["pooled_rho"], 6), "ci_lo": round(rm_s["ci_lo"], 6), "ci_hi": round(rm_s["ci_hi"], 6),
                "I2_pct": round(rm_s["I2_pct"], 6), "p_knha": rm_s["p_knha"],
                "weighted_fdp_pct": round(float(np.sum(np.asarray(fdps_s) * wn) / np.sum(wn)), 4),
                "pooled_fdp_pct": round(fp_t / max(tp_t + fp_t, 1) * 100.0, 4),
                "weighted_fnr_pct": round(float(np.sum(np.asarray(fnrs_s) * wn) / np.sum(wn)), 4),
                "weighted_kappa": round(float(np.sum(np.asarray(kaps_s) * wn) / np.sum(wn)), 6),
                "tp": tp_t, "fp": fp_t, "fn": fn_t, "tn": tn_t,
            }
        stratified_6target[skey] = sdict

    # CPTAC mechanistic drivers
    clin_cp = m48_cptac["clin"]
    pur_v = clin_cp["ESTIMATE_TUMORPURITY"].to_numpy(dtype=float)
    str_v = clin_cp["ESTIMATE_STROMAL_SCORE"].to_numpy(dtype=float)
    imm_v = clin_cp["ESTIMATE_IMMUNE_SCORE"].to_numpy(dtype=float)
    mech_direct = {}
    for g in ADC_TARGETS:
        pv = m48_cptac["prot"].loc[g].to_numpy(dtype=float)
        rv = m48_cptac["rna"].loc[g].to_numpy(dtype=float)
        cv_g = m48_cptac["cna"].loc[g].to_numpy(dtype=float) if g in m48_cptac["cna"].index else np.full_like(pv, np.nan)
        ok = np.isfinite(pv) & np.isfinite(rv)
        ok_c = ok & np.isfinite(cv_g)
        r_cr = float(stats.spearmanr(cv_g[ok_c], rv[ok_c]).statistic)
        r_cp = float(stats.spearmanr(cv_g[ok_c], pv[ok_c]).statistic)
        pr_adj, p_adj, n_adj = adc_helpers.partial_spearman(rv, pv, np.column_stack([pur_v, str_v, imm_v]))
        mech_direct[g] = {
            "n_cptac": int(ok.sum()), "raw_rho": round(float(stats.spearmanr(rv[ok], pv[ok]).statistic), 4),
            "cna_to_mrna_rho": round(r_cr, 4), "cna_to_prot_rho": round(r_cp, 4),
            "cna_buffering_delta": round(r_cr - r_cp, 4),
            "purity_stroma_immune_partial_rho": round(pr_adj, 4), "partial_p": float(p_adj), "partial_n": int(n_adj),
        }

    # 7 clinical MS profiles & 15-pair REML+KNHA + BH
    ms7_recs = []
    for c in ms7_cohorts:
        Z = adc_loaders.robust_mad_z(c["prot"])
        pct_df = c["prot"].loc[[g for g in ADC_TARGETS if g in c["prot"].index]].rank(axis=1, pct=True) * 100.0
        for sid in c["prot"].columns:
            row = {"cohort": c["name"], "ancestry": c["ancestry_group"], "sample_id": sid, "subtype": c["clin"].loc[sid, "subtype"] if sid in c["clin"].index else "Other/Unknown"}
            for g in ADC_TARGETS:
                row[f"{g}_z"] = float(Z.loc[g, sid]) if g in Z.index and np.isfinite(Z.loc[g, sid]) else np.nan
                row[f"{g}_pct"] = float(pct_df.loc[g, sid]) if g in pct_df.index and np.isfinite(pct_df.loc[g, sid]) else np.nan
            ms7_recs.append(row)
    ms7_df = pd.DataFrame(ms7_recs)
    ms7_df.to_csv(OUT_DIR / "moduleD_all7ms_profiles.csv", index=False)

    pair_rows = []
    for i, g1 in enumerate(ADC_TARGETS):
        for j in range(i + 1, len(ADC_TARGETS)):
            g2 = ADC_TARGETS[j]
            rs_c, ns_c = [], []
            for cn, grp in ms7_df.groupby("cohort"):
                v1, v2 = grp[f"{g1}_z"].to_numpy(dtype=float), grp[f"{g2}_z"].to_numpy(dtype=float)
                ok = np.isfinite(v1) & np.isfinite(v2)
                if ok.sum() >= 10:
                    r_val = float(stats.spearmanr(v1[ok], v2[ok]).statistic)
                    rs_c.append(r_val); ns_c.append(int(ok.sum()))
                    r_verify_rows.append({"key": f"pair_{g1}_{g2}", "rho": r_val, "n": int(ok.sum())})
            rm_p = reml_knha_meta_fisher_z(rs_c, ns_c)
            reml_exact_all[f"pair_{g1}_{g2}"] = rm_p
            pair_rows.append({
                "gene1": g1, "gene2": g2, "pair": f"{g1}–{g2}", "k": rm_p["k"], "n_total": rm_p["n_total"],
                "pooled_rho": round(rm_p["pooled_rho"], 6), "ci_lo": round(rm_p["ci_lo"], 6), "ci_hi": round(rm_p["ci_hi"], 6),
                "p_knha": rm_p["p_knha"], "p_knha_trunc": rm_p["p_knha_trunc"],
                "tau2": round(rm_p["tau2"], 6), "I2_pct": round(rm_p["I2_pct"], 6),
                "n_cohorts_pos_dir": int(sum(r > 0 for r in rs_c)),
            })
    pair_df = pd.DataFrame(pair_rows)
    pair_df["q_bh"] = bh_fdr(pair_df["p_knha"].to_numpy(dtype=float))
    pair_df["q_bh_trunc"] = bh_fdr(pair_df["p_knha_trunc"].to_numpy(dtype=float))
    pair_df["sig_bh_005"] = pair_df["q_bh"] < 0.05
    pair_df["sig_bh_trunc_005"] = pair_df["q_bh_trunc"] < 0.05
    pair_df.to_csv(OUT_DIR / "moduleD_15pairs_reml_bh.csv", index=False)

    # 5,000-permutation null at P75 + All-Cold Threshold Multiverse (P50, P60, P70, P75, P80, P90)
    MULTI4 = {"CPTAC_Prospective_US", "CPTAC_TCGA_US", "Taiwan_AcademiaSinica_EA", "Oslo2_Norway_EU"}
    df_m4 = ms7_df[ms7_df["cohort"].isin(MULTI4)].copy()
    perm_res = permutation_null_coexpression(df_m4, ADC_TARGETS, n_perm=5000, seed=20261225)
    np.save(OUT_DIR / "perm_5000_ge2_samples.npy", perm_res.pop("_perm_ge2_samples"))

    pcols = [f"{g}_pct" for g in ADC_TARGETS]
    sub_m4 = df_m4.dropna(subset=pcols).copy().reset_index(drop=True)
    sub_m4["subtype_clean"] = sub_m4["subtype"].fillna("Other/Unknown").astype(str)
    m4_strata = [grp.index.to_numpy() for _, grp in sub_m4.groupby(["cohort", "subtype_clean"], sort=True)]
    all_cold_multiverse = []
    for pct_cut in [50, 60, 70, 75, 80, 90]:
        H = (sub_m4[pcols].to_numpy(dtype=float) >= float(pct_cut)).astype(int)
        obs_c = H.sum(axis=1)
        obs_0 = float(np.mean(obs_c == 0)); obs_ge2 = float(np.mean(obs_c >= 2)); obs_var = float(np.var(obs_c, ddof=1))
        rng_mv = np.random.default_rng(20261225)
        p0_a = np.empty(5000); pge2_a = np.empty(5000); pvar_a = np.empty(5000)
        for b in range(5000):
            Hp = H.copy()
            for idx in m4_strata:
                if len(idx) <= 1: continue
                for j in range(6):
                    Hp[idx, j] = rng_mv.permutation(Hp[idx, j])
            s = Hp.sum(axis=1)
            p0_a[b] = np.mean(s == 0); pge2_a[b] = np.mean(s >= 2); pvar_a[b] = np.var(s, ddof=1)
        all_cold_multiverse.append({
            "percentile_cutoff": pct_cut, "n": int(len(sub_m4)),
            "obs_0_n": int((obs_c == 0).sum()), "obs_0_pct": round(obs_0 * 100.0, 2),
            "null_0_mean_pct": round(float(p0_a.mean() * 100.0), 2), "null_0_sd_pct": round(float(p0_a.std() * 100.0), 2),
            "diff_0_pp": round((obs_0 - float(p0_a.mean())) * 100.0, 2),
            "p_0_one_sided": round(float((1 + np.sum(p0_a >= obs_0)) / 5001.0), 4),
            "obs_var": round(obs_var, 4), "null_var_mean": round(float(pvar_a.mean()), 4),
            "variance_ratio": round(obs_var / float(pvar_a.mean()), 3),
            "p_var_one_sided": round(float((1 + np.sum(pvar_a >= obs_var)) / 5001.0), 4),
            "obs_ge2_pct": round(obs_ge2 * 100.0, 2), "null_ge2_mean_pct": round(float(pge2_a.mean() * 100.0), 2),
            "p_ge2_one_sided": round(float((1 + np.sum(pge2_a >= obs_ge2)) / 5001.0), 4),
        })

    # Exploratory payload axis
    payload_per_cohort = []
    for c in ms7_cohorts:
        Z = adc_loaders.robust_mad_z(c["prot"])
        t1_pos = [g for g in ["ABCG2", "TDP1", "PARP1"] if g in Z.index]
        t1_neg = [g for g in ["SLFN11", "TOP1"] if g in Z.index]
        mt_pos = [g for g in ["TUBB3", "MAPT", "ABCB1", "ABCC1"] if g in Z.index]
        t1 = pd.concat([Z.loc[g] for g in t1_pos] + [-Z.loc[g] for g in t1_neg], axis=1).mean(axis=1)
        mt = pd.concat([Z.loc[g] for g in mt_pos], axis=1).mean(axis=1)
        ok = t1.notna() & mt.notna()
        r_ax, p_ax = stats.spearmanr(t1[ok], mt[ok])
        payload_per_cohort.append({
            "cohort": c["name"], "ancestry": c["ancestry_group"], "n": int(ok.sum()),
            "n_top1_genes": len(t1_pos) + len(t1_neg), "n_mt_genes": len(mt_pos),
            "spearman_rho_exact": float(r_ax), "spearman_rho": round(float(r_ax), 4), "p": float(p_ax),
        })
        r_verify_rows.append({"key": "payload_axis", "rho": float(r_ax), "n": int(ok.sum())})
    pay_reml = reml_knha_meta_fisher_z([x["spearman_rho_exact"] for x in payload_per_cohort], [x["n"] for x in payload_per_cohort])
    reml_exact_all["payload_axis"] = pay_reml
    pay_dl = adc_helpers.dl_meta_fisher_z([x["spearman_rho_exact"] for x in payload_per_cohort], [x["n"] for x in payload_per_cohort])

    # Unrounded base-R parity across ALL 48 REML+KNHA models (20 primary + 6 west4 + 6 nonamp + 15 pairs + 1 payload)!
    rv_csv = OUT_DIR / "reml_knha_r_input.csv"
    pd.DataFrame(r_verify_rows).to_csv(rv_csv, index=False)
    r_out = verify_reml_knha_in_r_unrounded(rv_csv)
    r_ver = r_out["r_version"]
    diffs = {k: 0.0 for k in ("pooled_rho", "ci_lo", "ci_hi", "tau2", "I2_pct", "p_knha")}
    for mkey, py_d in reml_exact_all.items():
        rd = r_out["models"][mkey]
        for fk in diffs:
            diffs[fk] = max(diffs[fk], abs(float(py_d[fk]) - float(rd[fk])))
    print(f"  [UNROUNDED BASE-R PARITY ({r_ver}), {len(reml_exact_all)} models] max diffs: { {k: f'{v:.2e}' for k, v in diffs.items()} }")
    assert all((v < 1e-4 if k == "I2_pct" else v < 1e-7) for k, v in diffs.items())

    # Export clean plotting CSVs to OUT_DIR
    tc_nonamp[["PATIENT_ID", "HR_status", "IHC_int", "HER2_4tier_gistic_resolved", "log2_ERBB2", "RPPA_ERBB2", "MS_ERBB2", "purity_proxy_pct"]].to_csv(OUT_DIR / "plot_tcga_nonamp.csv", index=False)
    tcga[["PATIENT_ID", "HR_status", "IHC_int", "HER2_4tier_gistic_resolved", "log2_ERBB2", "RPPA_ERBB2", "MS_ERBB2"]].to_csv(OUT_DIR / "plot_tcga_all.csv", index=False)
    cptac[["PATIENT_ID", "HR_status", "IHC_int", "HER2_4tier", "ERBB2_UPDATED_CLINICAL_STATUS", "RNA_ERBB2", "MS_ERBB2", "purity", "ischemia_min"]].to_csv(OUT_DIR / "plot_cptac.csv", index=False)
    au_pairs.to_csv(OUT_DIR / "plot_aurora_paired.csv", index=False)
    pd.DataFrame(forest_hr).to_csv(OUT_DIR / "plot_forest_hr.csv", index=False)

    # CPTAC-TCGA KDE bandwidth sensitivity
    x0 = tc_nonamp.loc[tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_0", "MS_ERBB2"].dropna().values
    x1 = tc_nonamp.loc[tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_1plus", "MS_ERBB2"].dropna().values
    pad = 1.0 * max(x0.std(ddof=1), x1.std(ddof=1), 0.1)
    grid = np.linspace(min(x0.min(), x1.min()) - pad, max(x0.max(), x1.max()) + pad, 400)
    bw_sens = {"n0": int(len(x0)), "n1": int(len(x1))}
    for key, bw in [("scott_default", "scott"), ("silverman", "silverman"), ("scott_075x", lambda k: k.scotts_factor() * 0.75), ("scott_125x", lambda k: k.scotts_factor() * 1.25)]:
        fa = stats.gaussian_kde(x0, bw_method=bw)(grid)
        fb = stats.gaussian_kde(x1, bw_method=bw)(grid)
        bw_sens[key] = round(float(np.trapz(np.minimum(fa, fb), grid)), 4)

    stats_ledger = {
        "meta": {
            "study": "HER2-Low Assay Variation and Six-Target ADC Proteogenomic Concordance in Breast Cancer",
            "random_seed": 20261225,
            "r_version_verified": r_ver,
            "n_reml_models_verified": len(reml_exact_all),
            "unrounded_base_r_max_diffs": {k: float(f"{v:.2e}") for k, v in diffs.items()},
            "cptac_tcga_id_overlap": int(cptac_tcga_overlap),
        },
        "cohort_summary": {
            "n_total_cohorts": 14, "n_primary_proteogenomic_cohorts": 13,
            "n_primary_cohort_records": n_primary_records, "n_total_cohort_records_incl_msk_supp": n_total_records,
            "n_continents": 3, "n_ms7_core_tumors": n_ms7_tumors, "n_ms_all_incl_ptrc": n_ms_all_incl_ptrc,
            "n_ms5_paired_rna_tumors": n_ms5_paired, "n_tcga_rppa_tumors": int(tcga["RPPA_ERBB2"].notna().sum()),
            "taiwan_reconciliation": {"n_clinical": int(len(taiwan)), "n_ms_total": n_tw_ms_total, "n_ms_erbb2": n_tw_ms_erbb2, "n_paired_ms_rna": n_tw_paired},
            "cptac_s039_reconciliation": cptac_s039_reconcil,
            "core4_ms_clinical_baseline": core4_baseline,
        },
        "module_a_ihc_variation_and_overlap": {
            "overlap_results": overlap_results, "quant_concordance": quant_concordance,
            "forest_hr_effect": forest_hr, "cptac_tcga_kde_bandwidth_sensitivity": bw_sens,
        },
        "module_b_fold_isolated_cv_and_portability": {
            "tcga_primary_strict_nonamp_cv": tc_cv,
            "tcga_pure_ihc01_subset_cv": tc_cv_ihc01,
            "mrna_protein_calibration_deming": cal_pairs,
            "taiwan_her2_pct_validation": taiwan_her2_pct_val,
            "external_portability": portability,
        },
        "module_c_supplementary_audits": {
            "cptac_cold_ischemia": ischemia_audit, "purity_and_cellularity": purity_audit,
            "scanb_136_tech_replicates": tech_prec, "longitudinal_switching": longitudinal,
            "multiverse_24spec": multiverse, "non_adc_baseline_os": non_adc_os,
            "msk_breast_restricted_dna": msk_dna,
        },
        "module_d_six_target_adc": {
            "reml_knha_20gene_decoupling": reml_20,
            "leave_taiwan_out_western_sensitivity": leave_taiwan_out,
            "nonamp_and_subtype_stratified_6target": stratified_6target,
            "coexpression_15pairs_reml_bh": pair_df.to_dict(orient="records"),
            "permutation_5000_null_ge2": perm_res,
            "all_cold_threshold_multiverse_p50_p90": all_cold_multiverse,
            "exploratory_payload_axis": {
                "caveat": "Strictly descriptive baseline bulk proteomic axis correlation; substantial inter-cohort heterogeneity precludes inferring absence of clinical sequential ADC cross-resistance.",
                "per_cohort": [{k: v for k, v in x.items() if k != "spearman_rho_exact"} for x in payload_per_cohort],
                "reml_knha": {k: (round(v, 4) if isinstance(v, float) and k != "p_knha" else v) for k, v in pay_reml.items()},
                "dl_comparison": pay_dl,
            },
            "cptac_mechanistic_drivers": mech_direct,
        },
    }

    txt = json.dumps(stats_ledger, indent=2, ensure_ascii=False)
    (OUT_DIR / "master_results.json").write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
