#!/usr/bin/env python3
"""
Stage 1 Full Reproducible Statistical & Diagnostic Calibration Engine
for HER2-low proteogenomic calibration study: HER2-Low & HER2-Ultralow Quantitative Transcriptomic-Proteomic
Calibration & T-DXd Eligibility Reclassification Across Multi-Continental Cohorts.

Strict methodological guards enforced:
  - 100% REAL downloaded open data from data/raw/ (ZERO simulated counts).
  - Strict HR-stratified modeling (HR+/HER2- vs TNBC analyzed separately + ESR1-adjusted).
  - Strict modality boundary: mRNA-to-MS/RPPA calibration & non-ADC DCA exclusively in
    RNA-seq/microarray/MS/RPPA cohorts; brca_msk_erbb2_2026 (sole MSK study; 0% MSK-vs-MSK)
    strictly dedicated to orthogonal DNA-level ERBB2 copy-number/mutation calibration &
    real-world T-DXd survival benchmarking.
  - Strict SCAN-B deduplication: GSE96058 (N=3,273 + 136 tech reps) is explicitly recorded
    as nested within SCAN-B v4 Staaf 2022 clinical registry (N=9,206) — never double-counted.
  - All frozen numbers written to results/master_results.json + CSV summary tables.
"""
import argparse
import gzip
import json
import math
import re
import tarfile
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
from scipy import stats
from scipy.integrate import trapezoid
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
RES_DIR = BASE_DIR / "results"
TAB_DIR = BASE_DIR / "work/05_tables"
RES_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(20261213)


# ===========================================================================
# 1. Exact Biostatistical Primitives
# ===========================================================================
def safe_float(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except Exception:
        return np.nan


def overlap_stats(x, y, n_boot=600, seed=42):
    """Nonparametric KDE Overlap Coefficient (OVL), Bhattacharyya (BC), AUROC, Cliff's delta, MWU."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    nx, ny = len(x), len(y)
    if nx < 3 or ny < 3:
        return {"n_x": nx, "n_y": ny, "ovl": None, "bc": None, "auroc": None, "p_mwu": None}

    def _kde_ovl_bc(a, b):
        lo = min(a.min(), b.min()) - 1.0 * max(np.std(a), np.std(b), 0.1)
        hi = max(a.max(), b.max()) + 1.0 * max(np.std(a), np.std(b), 0.1)
        grid = np.linspace(lo, hi, 400)
        try:
            fa = stats.gaussian_kde(a)(grid)
            fb = stats.gaussian_kde(b)(grid)
        except Exception:
            fa = stats.norm.pdf(grid, np.mean(a), max(np.std(a, ddof=1), 1e-4))
            fb = stats.norm.pdf(grid, np.mean(b), max(np.std(b, ddof=1), 1e-4))
        ovl = float(np.clip(trapezoid(np.minimum(fa, fb), grid), 0.0, 1.0))
        bc = float(np.clip(trapezoid(np.sqrt(np.maximum(fa * fb, 0.0)), grid), 0.0, 1.0))
        return ovl, bc

    ovl, bc = _kde_ovl_bc(x, y)
    u_stat, p_mwu = stats.mannwhitneyu(y, x, alternative="two-sided")
    auroc = float(u_stat / (nx * ny))
    cliffs_d = float(2.0 * auroc - 1.0)
    sp = math.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / max(nx + ny - 2, 1))
    cohens_d = float((np.mean(y) - np.mean(x)) / sp) if sp > 1e-9 else 0.0

    rng = np.random.default_rng(seed)
    ovl_b, auc_b = [], []
    for _ in range(n_boot):
        xb = rng.choice(x, size=nx, replace=True)
        yb = rng.choice(y, size=ny, replace=True)
        o_i, _ = _kde_ovl_bc(xb, yb)
        ovl_b.append(o_i)
        try:
            u_i, _ = stats.mannwhitneyu(yb, xb, alternative="two-sided")
            auc_b.append(u_i / (nx * ny))
        except Exception:
            pass

    return {
        "n_x": int(nx),
        "n_y": int(ny),
        "median_x": round(float(np.median(x)), 4),
        "iqr_x": [round(float(np.percentile(x, 25)), 4), round(float(np.percentile(x, 75)), 4)],
        "median_y": round(float(np.median(y)), 4),
        "iqr_y": [round(float(np.percentile(y, 25)), 4), round(float(np.percentile(y, 75)), 4)],
        "ovl": round(ovl, 4),
        "ovl_ci95": [round(float(np.percentile(ovl_b, 2.5)), 4), round(float(np.percentile(ovl_b, 97.5)), 4)],
        "bc": round(bc, 4),
        "bhattacharyya_dist": round(float(-math.log(max(bc, 1e-12))), 4),
        "auroc": round(auroc, 4),
        "auroc_ci95": [round(float(np.percentile(auc_b, 2.5)), 4), round(float(np.percentile(auc_b, 97.5)), 4)],
        "cliffs_delta": round(cliffs_d, 4),
        "cohens_d": round(cohens_d, 4),
        "p_mwu": float(p_mwu),
    }


def deming_regression(x, y, lam=1.0, n_boot=600, seed=42):
    """Orthogonal Deming regression (slope, intercept, 95% bootstrap CI) + Pearson/Spearman/R2."""
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x[mask], dtype=float), np.asarray(y[mask], dtype=float)
    n = len(x)
    if n < 8:
        return {"n": int(n), "slope": None}

    def _fit(a, b):
        mx, my = np.mean(a), np.mean(b)
        sxx = np.var(a, ddof=1)
        syy = np.var(b, ddof=1)
        sxy = np.cov(a, b, ddof=1)[0, 1]
        if abs(sxy) < 1e-12:
            slope = 0.0
        else:
            disc = (syy - lam * sxx) ** 2 + 4 * lam * (sxy ** 2)
            slope = (syy - lam * sxx + math.sqrt(disc)) / (2 * sxy)
        intercept = my - slope * mx
        return float(slope), float(intercept)

    slope, intercept = _fit(x, y)
    xz = (x - np.mean(x)) / max(np.std(x, ddof=1), 1e-9)
    yz = (y - np.mean(y)) / max(np.std(y, ddof=1), 1e-9)
    z_slope, _ = _fit(xz, yz)
    r_p, p_p = stats.pearsonr(x, y)
    r_s, p_s = stats.spearmanr(x, y)
    # OLS R2 & RMSE
    ols_slope, ols_int = np.polyfit(x, y, 1)
    y_hat = ols_slope * x + ols_int
    rmse = float(np.sqrt(np.mean((y - y_hat) ** 2)))

    rng = np.random.default_rng(seed)
    sb, ib, r2b = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        s_i, i_i = _fit(x[idx], y[idx])
        sb.append(s_i)
        ib.append(i_i)
        try:
            r2b.append(stats.pearsonr(x[idx], y[idx])[0] ** 2)
        except Exception:
            pass

    return {
        "n": int(n),
        "deming_slope": round(slope, 4),
        "deming_slope_ci95": [round(float(np.percentile(sb, 2.5)), 4), round(float(np.percentile(sb, 97.5)), 4)],
        "z_deming_slope": round(float(z_slope), 4),
        "deming_intercept": round(intercept, 4),
        "deming_intercept_ci95": [round(float(np.percentile(ib, 2.5)), 4), round(float(np.percentile(ib, 97.5)), 4)],
        "ols_slope": round(float(ols_slope), 4),
        "ols_intercept": round(float(ols_int), 4),
        "pearson_r": round(float(r_p), 4),
        "pearson_p": float(p_p),
        "r2": round(float(r_p ** 2), 4),
        "r2_ci95": [round(float(np.percentile(r2b, 2.5)), 4), round(float(np.percentile(r2b, 97.5)), 4)],
        "spearman_rho": round(float(r_s), 4),
        "spearman_p": float(p_s),
        "rmse": round(rmse, 4),
    }


def passing_bablok(x, y, max_n=400, seed=42):
    """Exact Passing-Bablok nonparametric regression (with subsampling safeguard only if n>400)."""
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x[mask], dtype=float), np.asarray(y[mask], dtype=float)
    n = len(x)
    if n < 8:
        return {"n": int(n), "pb_slope": None}
    if n > max_n:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_n, replace=False)
        x_s, y_s = x[idx], y[idx]
    else:
        x_s, y_s = x, y
    m = len(x_s)
    dx = x_s[:, None] - x_s[None, :]
    dy = y_s[:, None] - y_s[None, :]
    tri = np.triu_indices(m, k=1)
    dx_u, dy_u = dx[tri], dy[tri]
    valid = (np.abs(dx_u) > 1e-10) | (np.abs(dy_u) > 1e-10)
    dx_u, dy_u = dx_u[valid], dy_u[valid]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(np.abs(dx_u) > 1e-10, dy_u / dx_u, np.sign(dy_u) * np.inf)
    s = s[np.abs(s + 1.0) > 1e-9]
    s = np.sort(s)
    K = int(np.sum(s < -1.0))
    N_s = len(s)
    idx_med = (N_s - 1) // 2 + K
    idx_med = min(max(idx_med, 0), N_s - 1)
    slope = float(s[idx_med])
    # Exact Passing-Bablok 95% CI
    C_gamma = 1.95996 * math.sqrt(m * (m - 1) * (2 * m + 5) / 18.0)
    M1 = int(round((N_s - C_gamma) / 2.0))
    M2 = N_s - M1 - 1
    lo_idx = min(max(M1 + K, 0), N_s - 1)
    hi_idx = min(max(M2 + K, 0), N_s - 1)
    intercept = float(np.median(y - slope * x))
    return {
        "n": int(n),
        "pb_slope": round(slope, 4),
        "pb_slope_ci95": [round(float(s[lo_idx]), 4), round(float(s[hi_idx]), 4)],
        "pb_intercept": round(intercept, 4),
    }


def calibration_audit(y_true, p_pred, n_bins=10):
    """Exact AUROC, Brier Score, ECE, CITL, and Calibration Slope."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(p_pred, dtype=float), 1e-5, 1.0 - 1e-5)
    mask = np.isfinite(p) & np.isfinite(y)
    y, p = y[mask], p[mask]
    n = len(y)
    if n < 10 or len(np.unique(y)) < 2:
        return {"n": int(n), "auroc": None}
    auc = float(roc_auc_score(y, p))
    brier = float(brier_score_loss(y, p))
    # ECE (equal-mass quantile bins)
    qs = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    ece = 0.0
    for i in range(len(qs) - 1):
        lo, hi = qs[i], qs[i + 1]
        m = (p >= lo) & (p <= hi if i == len(qs) - 2 else p < hi)
        if m.sum() > 0:
            ece += (m.sum() / n) * abs(y[m].mean() - p[m].mean())
    # Logistic recalibration: logit(y) ~ a + b * logit(p)
    lp = logit(p).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs")
    lr.fit(lp, y)
    cal_slope = float(lr.coef_[0][0])
    # CITL: logistic intercept with slope fixed at 1 -> solve mean(expit(a + lp)) = mean(y)
    a_grid = np.linspace(-6, 6, 12001)
    # Fast Newton-Raphson for exact CITL
    a = 0.0
    for _ in range(30):
        pr = expit(a + lp.ravel())
        g = np.sum(y - pr)
        h = np.sum(pr * (1.0 - pr))
        if h < 1e-12:
            break
        step = g / h
        a += step
        if abs(step) < 1e-8:
            break
    citl = float(a)
    return {
        "n": int(n),
        "events": int(y.sum()),
        "event_rate": round(float(y.mean()), 4),
        "auroc": round(auc, 4),
        "brier": round(brier, 4),
        "ece": round(float(ece), 4),
        "citl": round(citl, 4),
        "cal_slope": round(cal_slope, 4),
    }


def compute_dca(y_true, p_dict, thresholds):
    """Exact Vickers & Elkin (2006) Decision Curve Analysis."""
    y = np.asarray(y_true, dtype=int)
    n = len(y)
    prev = float(y.mean())
    out = []
    for pt in thresholds:
        w = pt / (1.0 - pt)
        nb_all = prev - (1.0 - prev) * w
        nb_best_def = max(nb_all, 0.0)
        row = {"pt": round(float(pt), 3), "nb_treat_all": round(nb_all, 5), "nb_treat_none": 0.0}
        for name, p in p_dict.items():
            pred = (np.asarray(p) >= pt).astype(int)
            tp = int(np.sum((pred == 1) & (y == 1)))
            fp = int(np.sum((pred == 1) & (y == 0)))
            nb = (tp / n) - (fp / n) * w
            row[f"nb_{name}"] = round(float(nb), 5)
            row[f"avoided_vs_best_default_per1000_{name}"] = round(float((nb - nb_best_def) / w * 1000.0), 1)
            row[f"avoided_per1000_{name}"] = round(float((nb - nb_all) / w * 1000.0), 1)
        out.append(row)
    return out


def compute_rmst(t, e, tau=36.0):
    """Exact KM Restricted Mean Survival Time up to tau months."""
    kmf = KaplanMeierFitter()
    kmf.fit(t, event_observed=e)
    sf = kmf.survival_function_["KM_estimate"]
    times = np.asarray(sf.index, dtype=float)
    vals = np.asarray(sf.values, dtype=float)
    mask = times <= tau
    t_u = times[mask]
    v_u = vals[mask]
    if len(t_u) == 0 or t_u[0] > 0:
        t_u = np.concatenate([[0.0], t_u])
        v_u = np.concatenate([[1.0], v_u])
    if t_u[-1] < tau:
        t_u = np.concatenate([t_u, [tau]])
        v_u = np.concatenate([v_u, [v_u[-1]]])
    # Step-function integral (left-continuous survival curve)
    rmst = float(np.sum(np.diff(t_u) * v_u[:-1]))
    return rmst


def rmst_comparison(t1, e1, t2, e2, tau=36.0, n_boot=500, seed=42):
    r1 = compute_rmst(t1, e1, tau)
    r2 = compute_rmst(t2, e2, tau)
    diff = r2 - r1
    lr = logrank_test(t1, t2, event_observed_A=e1, event_observed_B=e2)
    rng = np.random.default_rng(seed)
    t1, e1 = np.asarray(t1, float), np.asarray(e1, int)
    t2, e2 = np.asarray(t2, float), np.asarray(e2, int)
    diffs = []
    for _ in range(n_boot):
        i1 = rng.integers(0, len(t1), len(t1))
        i2 = rng.integers(0, len(t2), len(t2))
        diffs.append(compute_rmst(t2[i2], e2[i2], tau) - compute_rmst(t1[i1], e1[i1], tau))
    return {
        "tau_months": tau,
        "rmst_g1": round(r1, 2),
        "rmst_g2": round(r2, 2),
        "rmst_diff": round(diff, 2),
        "rmst_diff_ci95": [round(float(np.percentile(diffs, 2.5)), 2), round(float(np.percentile(diffs, 97.5)), 2)],
        "logrank_p": float(lr.p_value),
    }


def icc_2_1(x1, x2):
    """Exact two-way random effects absolute-agreement ICC(2,1) + within-subject SD_tech."""
    m = np.isfinite(x1) & np.isfinite(x2)
    a, b = np.asarray(x1[m], float), np.asarray(x2[m], float)
    n = len(a)
    Y = np.column_stack([a, b])
    k = 2
    grand = Y.mean()
    row_means = Y.mean(axis=1)
    col_means = Y.mean(axis=0)
    ssr = k * np.sum((row_means - grand) ** 2)
    ssc = n * np.sum((col_means - grand) ** 2)
    sse = np.sum((Y - row_means[:, None] - col_means[None, :] + grand) ** 2)
    msr = ssr / (n - 1)
    msc = ssc / (k - 1)
    mse = sse / ((n - 1) * (k - 1))
    icc = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    sd_tech = float(np.sqrt(np.mean((a - b) ** 2) / 2.0))
    mad = float(np.median(np.abs(a - b)))
    return {
        "n_pairs": int(n),
        "icc_2_1": round(float(icc), 4),
        "sd_tech": round(sd_tech, 4),
        "mad_tech": round(mad, 4),
        "pearson_r": round(float(stats.pearsonr(a, b)[0]), 4),
    }


def parse_ihc_score(val):
    if pd.isna(val):
        return None
    s = str(val).strip().upper()
    if s in ("0", "0.0", "0+", "SCORE 0"):
        return "0"
    if s in ("1", "1.0", "1+"):
        return "1+"
    if s in ("2", "2.0", "2+"):
        return "2+"
    if s in ("3", "3.0", "3+"):
        return "3+"
    return None


def classify_her2_4tier(ihc, fish=None, overall=None):
    """ASCO/CAP clinical 4-tier classification: IHC 0, IHC 1+, IHC 2+/ISH-, HER2+ (3+ or ISH+)."""
    sc = parse_ihc_score(ihc)
    f_str = str(fish).strip().upper() if pd.notna(fish) else ""
    o_str = str(overall).strip().upper() if pd.notna(overall) else ""
    if sc == "3+" or "POS" in f_str:
        return "HER2_Pos"
    if sc == "2+":
        if "NEG" in f_str or "NOT AMP" in f_str or "NEG" in o_str:
            return "IHC_2plus_ISHneg"
        if "POS" in o_str:
            return "HER2_Pos"
        return "IHC_2plus_UnkISH"
    if sc == "1+":
        return "IHC_1plus"
    if sc == "0":
        return "IHC_0"
    return None


def zscore(series):
    s = pd.to_numeric(series, errors="coerce")
    return (s - s.mean()) / (s.std(ddof=1) if s.std(ddof=1) > 1e-9 else 1.0)


def rank_pct(series):
    s = pd.to_numeric(series, errors="coerce")
    return s.rank(pct=True)


# ===========================================================================
# 2. Cohort Loaders (100% Real Public Data!)
# ===========================================================================
def load_tcga():
    p = pd.read_csv(RAW_DIR / "cbioportal/brca_tcga_clinical_patient.tsv", sep="\t", low_memory=False)
    s = pd.read_csv(RAW_DIR / "cbioportal/brca_tcga_clinical_sample.tsv", sep="\t", low_memory=False)
    pan_p = pd.read_csv(RAW_DIR / "cbioportal/brca_tcga_pan_can_atlas_2018_clinical_patient.tsv", sep="\t", low_memory=False)
    rna = pd.read_csv(RAW_DIR / "cbioportal/brca_tcga_mrna_rsem.tsv", sep="\t")
    rppa = pd.read_csv(RAW_DIR / "cbioportal/brca_tcga_rppa.tsv", sep="\t")
    gistic = pd.read_csv(RAW_DIR / "cbioportal/brca_tcga_gistic.tsv", sep="\t")
    lcna = pd.read_csv(RAW_DIR / "cbioportal/brca_tcga_linear_cna.tsv", sep="\t")
    p173 = pd.read_csv(RAW_DIR / "proteomics/PDC000173_quant_selected_genes.tsv", sep="\t")

    # Keep primary tumor samples (one per unique patient, prefer -01)
    rna["is_prim"] = rna["SAMPLE_ID"].str.endswith("-01")
    rna = rna.sort_values(["PATIENT_ID", "is_prim"], ascending=[True, False]).drop_duplicates("PATIENT_ID")
    rppa["is_prim"] = rppa["SAMPLE_ID"].str.endswith("-01")
    rppa = rppa.sort_values(["PATIENT_ID", "is_prim"], ascending=[True, False]).drop_duplicates("PATIENT_ID")
    gistic["is_prim"] = gistic["SAMPLE_ID"].str.endswith("-01")
    gistic = gistic.sort_values(["PATIENT_ID", "is_prim"], ascending=[True, False]).drop_duplicates("PATIENT_ID")
    lcna["is_prim"] = lcna["SAMPLE_ID"].str.endswith("-01")
    lcna = lcna.sort_values(["PATIENT_ID", "is_prim"], ascending=[True, False]).drop_duplicates("PATIENT_ID")

    # Parse PDC000173 iTRAQ4 MS -> PATIENT_ID
    ms_recs = {}
    genes_173 = p173.iloc[:, 0].astype(str).values
    for col in p173.columns[1:]:
        after = col.split(":")[-1]
        parts = after.split("-")
        if len(parts) >= 2:
            pid = f"TCGA-{parts[0]}-{parts[1]}"
            vals = pd.to_numeric(p173[col], errors="coerce").values
            for g, v in zip(genes_173, vals):
                if np.isfinite(v):
                    ms_recs.setdefault(pid, {}).setdefault(g, []).append(float(v))
    ms_df = pd.DataFrame([
        {"PATIENT_ID": pid, **{f"MS_{g}": float(np.mean(vs)) for g, vs in gd.items()}}
        for pid, gd in ms_recs.items()
    ])

    df = p.merge(pan_p[["PATIENT_ID", "SUBTYPE", "OS_MONTHS", "OS_STATUS", "PFS_MONTHS", "PFS_STATUS"]].rename(
        columns={"OS_MONTHS": "PAN_OS_MONTHS", "OS_STATUS": "PAN_OS_STATUS"}), on="PATIENT_ID", how="left")
    rna_cols = [c for c in rna.columns if c not in ("SAMPLE_ID", "is_prim")]
    df = df.merge(rna[rna_cols].rename(columns={c: f"RNA_{c}" for c in rna_cols if c != "PATIENT_ID"}), on="PATIENT_ID", how="left")
    rppa_cols = [c for c in rppa.columns if c not in ("SAMPLE_ID", "is_prim")]
    df = df.merge(rppa[rppa_cols].rename(columns={c: f"RPPA_{c}" for c in rppa_cols if c != "PATIENT_ID"}), on="PATIENT_ID", how="left")
    df = df.merge(gistic[["PATIENT_ID", "ERBB2"]].rename(columns={"ERBB2": "GISTIC_ERBB2"}), on="PATIENT_ID", how="left")
    df = df.merge(lcna[["PATIENT_ID", "ERBB2"]].rename(columns={"ERBB2": "LCNA_ERBB2"}), on="PATIENT_ID", how="left")
    df = df.merge(ms_df, on="PATIENT_ID", how="left")

    # Log2(RSEM + 1)
    for g in ["ERBB2", "ESR1", "PGR", "GAPDH", "ACTB", "EPCAM", "CDH1", "KRT19", "PTPRC", "CD3D", "FAP", "COL1A1", "GRB7", "MKI67"]:
        if f"RNA_{g}" in df.columns:
            df[f"log2_{g}"] = np.log2(pd.to_numeric(df[f"RNA_{g}"], errors="coerce").clip(lower=0) + 1.0)

    # Tumor purity proxy from epithelial vs stromal+immune genes (rank-scaled 0-100%)
    ep = df[["log2_EPCAM", "log2_CDH1", "log2_KRT19"]].mean(axis=1)
    st = df[["log2_PTPRC", "log2_CD3D", "log2_FAP", "log2_COL1A1"]].mean(axis=1)
    df["purity_proxy_pct"] = (ep - st).rank(pct=True) * 100.0

    # Housekeeping normalized ERBB2
    df["hk_mean"] = df[["log2_GAPDH", "log2_ACTB"]].mean(axis=1)
    df["erbb2_hk_norm"] = df["log2_ERBB2"] - df["hk_mean"]

    # Clinical ER/PR/HR & HER2 4-tier
    er_pos = df["ER_STATUS_BY_IHC"].astype(str).str.upper().eq("POSITIVE")
    pr_pos = df.get("PR_STATUS_BY_IHC", pd.Series("", index=df.index)).astype(str).str.upper().eq("POSITIVE")
    er_neg = df["ER_STATUS_BY_IHC"].astype(str).str.upper().eq("NEGATIVE")
    pr_neg = df.get("PR_STATUS_BY_IHC", pd.Series("", index=df.index)).astype(str).str.upper().eq("NEGATIVE")
    df["HR_status"] = np.where(er_pos | pr_pos, "HR+", np.where(er_neg & pr_neg, "HR-", "Unknown"))
    df["IHC_int"] = df["HER2_IHC_SCORE"].apply(parse_ihc_score)
    df["HER2_4tier"] = [
        classify_her2_4tier(ihc, fish, ov)
        for ihc, fish, ov in zip(df["HER2_IHC_SCORE"], df.get("HER2_FISH_STATUS", pd.Series(None, index=df.index)), df.get("IHC_HER2", pd.Series(None, index=df.index)))
    ]
    # Also resolve IHC 2+ with missing FISH using GISTIC_ERBB2 (non-amplified if GISTIC <= 1, amplified if GISTIC == 2) as sensitivity
    df["HER2_4tier_gistic_resolved"] = df["HER2_4tier"]
    mask_2unk = df["HER2_4tier"] == "IHC_2plus_UnkISH"
    df.loc[mask_2unk & (df["GISTIC_ERBB2"] < 2), "HER2_4tier_gistic_resolved"] = "IHC_2plus_ISHneg"
    df.loc[mask_2unk & (df["GISTIC_ERBB2"] == 2), "HER2_4tier_gistic_resolved"] = "HER2_Pos"

    # OS survival
    df["os_months"] = pd.to_numeric(df["PAN_OS_MONTHS"].fillna(df.get("OS_MONTHS")), errors="coerce")
    df["os_event"] = df["PAN_OS_STATUS"].fillna(df.get("OS_STATUS")).astype(str).str.startswith("1").astype(float)
    df.loc[df["os_months"].isna(), "os_event"] = np.nan
    df["age"] = pd.to_numeric(df.get("AGE"), errors="coerce")
    return df


def load_cptac():
    p = pd.read_csv(RAW_DIR / "cbioportal/brca_cptac_2020_clinical_patient.tsv", sep="\t")
    s = pd.read_csv(RAW_DIR / "cbioportal/brca_cptac_2020_clinical_sample.tsv", sep="\t")
    rna = pd.read_csv(RAW_DIR / "cbioportal/brca_cptac_2020_mrna.tsv", sep="\t")
    ms = pd.read_csv(RAW_DIR / "cbioportal/brca_cptac_2020_ms_protein.tsv", sep="\t")
    gistic = pd.read_csv(RAW_DIR / "cbioportal/brca_cptac_2020_gistic.tsv", sep="\t")
    s039 = pd.read_excel(RAW_DIR / "proteomics/PDC000120_S039_BRCA_prospective_clinical_data_r2.xlsx",
                         sheet_name="BRCA_propective_clinical_data", header=8)

    # Collapse S039 to one row per Participant_ID (preferring non-null HER2 IHC score)
    s039["pid_clean"] = s039["Participant_ID"].astype(str).str.strip()
    s039["ihc_parsed"] = s039["HER2_ERBB2_Status_IHC_Positivity_Score"].apply(parse_ihc_score)
    s039_best = s039.sort_values("ihc_parsed", na_position="last").drop_duplicates("pid_clean")

    df = p.merge(s.drop(columns=["PATIENT_ID"]), left_on="PATIENT_ID", right_on="SAMPLE_ID", how="left")
    df["pid_clean"] = df["PATIENT_ID"].astype(str).str.replace("^X", "", regex=True)
    df = df.merge(
        s039_best[["pid_clean", "HER2_ERBB2_Status_by_IHC", "HER2_ERBB2_Statusr_IHC_Percent_Positive",
                   "HER2_ERBB2_Status_IHC_Positivity_Score", "HER2_ERBB2_Status_by_FISH",
                   "HER2_ERBB2_Status_FISH_Centromere17_Ratio"]],
        on="pid_clean", how="left"
    )
    rna_cols = [c for c in rna.columns if c != "SAMPLE_ID"]
    ms_cols = [c for c in ms.columns if c != "SAMPLE_ID"]
    df = df.merge(rna[rna_cols].rename(columns={c: f"RNA_{c}" for c in rna_cols if c != "PATIENT_ID"}), on="PATIENT_ID", how="left")
    df = df.merge(ms[ms_cols].rename(columns={c: f"MS_{c}" for c in ms_cols if c != "PATIENT_ID"}), on="PATIENT_ID", how="left")
    df = df.merge(gistic[["PATIENT_ID", "ERBB2"]].rename(columns={"ERBB2": "GISTIC_ERBB2"}), on="PATIENT_ID", how="left")

    df["IHC_int"] = df["HER2_ERBB2_Status_IHC_Positivity_Score"].apply(parse_ihc_score)
    df["HER2_4tier"] = [
        classify_her2_4tier(ihc, fish, ov)
        for ihc, fish, ov in zip(df["HER2_ERBB2_Status_IHC_Positivity_Score"],
                                 df["HER2_ERBB2_Status_by_FISH"],
                                 df["ERBB2_UPDATED_CLINICAL_STATUS"])
    ]
    er_pos = df["ER_UPDATED_CLINICAL_STATUS"].astype(str).str.upper().eq("POSITIVE")
    pr_pos = df["PR_CLINICAL_STATUS"].astype(str).str.upper().eq("POSITIVE")
    df["HR_status"] = np.where(er_pos | pr_pos, "HR+", np.where(df["ER_UPDATED_CLINICAL_STATUS"].astype(str).str.upper().eq("NEGATIVE"), "HR-", "Unknown"))
    df["purity"] = pd.to_numeric(df["ESTIMATE_TUMORPURITY"], errors="coerce")
    df["ischemia_min"] = pd.to_numeric(df["ISCHEMIA_TIME_IN_MINUTES"], errors="coerce")
    return df


def load_taiwan():
    clin = pd.read_csv(RAW_DIR / "proteomics/taiwan_pdc000461_clinical_140.csv")
    rna = pd.read_csv(RAW_DIR / "proteomics/taiwan_pdc000461_rna_selected.csv")
    ms = pd.read_csv(RAW_DIR / "proteomics/taiwan_pdc000461_ms_selected.csv")

    # Transpose RNA (Gene -> columns) indexed by patient ID
    rna_t = rna.set_index("Gene").T
    rna_t.index.name = "ID"
    rna_t = rna_t.apply(pd.to_numeric, errors="coerce").reset_index()
    rna_t = rna_t.rename(columns={c: f"RNA_{c}" for c in rna_t.columns if c != "ID"})

    # Transpose MS (Gene -> columns) indexed by Batch ms_key
    ms_t = ms.drop(columns=["Accession"]).set_index("Gene").T
    ms_t.index.name = "ms_key"
    ms_t = ms_t.apply(pd.to_numeric, errors="coerce").reset_index()
    ms_t = ms_t.rename(columns={c: f"MS_{c}" for c in ms_t.columns if c != "ms_key"})

    clin["ms_key"] = clin["Batch Number"].astype(str).str.strip().str.replace("-", "r", regex=False)
    df = clin.merge(rna_t, on="ID", how="left").merge(ms_t, on="ms_key", how="left")
    df["IHC_int"] = df["Her2_ DAKO score"].apply(parse_ihc_score)
    df["HER2_4tier"] = [
        classify_her2_4tier(ihc, fish, ov)
        for ihc, fish, ov in zip(df["Her2_ DAKO score"], df["Her2_FISH"], df["Her2"])
    ]
    er_pos = df["ER"].astype(str).str.upper().str.startswith("POS")
    pr_pos = df["PR"].astype(str).str.upper().str.startswith("POS")
    df["HR_status"] = np.where(er_pos | pr_pos, "HR+", "HR-")
    df["age"] = pd.to_numeric(df["Age"], errors="coerce")
    return df


def load_sweden_johansson():
    wb = openpyxl.loadworkbook(RAW_DIR / "proteomics/johansson2019_sweden_ms_MOESM3_ESM.xlsx", read_only=True)
    ws_a = wb["Tumor annotations"]
    rows_a = list(ws_a.iter_rows(values_only=True))
    hdr_a = rows_a[0]
    # Columns 9..44 are tumor-level annotations
    ann_recs = []
    for r in rows_a[1:]:
        tid = r[9]
        if tid and str(tid).startswith("OSL"):
            ann_recs.append({
                "Tumor_ID": str(tid),
                "TMT_set": int(r[10]),
                "TMT_tag": str(r[11]),
                "Grade": r[12],
                "HER2": str(r[15]).strip().lower() if r[15] is not None else "unknown",
                "ER": str(r[16]).strip().lower() if r[16] is not None else "unknown",
                "PR": str(r[17]).strip().lower() if r[17] is not None else "unknown",
                "PAM50": str(r[20]) if r[20] is not None else "Unknown",
                "Age": safe_float(r[35]),
                "Invasive_Tumor_Pct": safe_float(r[39]),
                "Stroma_Pct": safe_float(r[41]),
                "Lymphocytes_Pct": safe_float(r[42]),
            })
    ann = pd.DataFrame(ann_recs)
    ann["col_key"] = [f"Set {s} TMT10Tag_{t}" for s, t in zip(ann["TMT_set"], ann["TMT_tag"])]

    ws_q = wb["1 Prot FDR 9995 quant"]
    q_header = None
    gene_vals = {}
    want = {"ERBB2", "ESR1", "PGR", "GAPDH", "ACTB", "EPCAM", "CDH1", "GRB7", "TACSTD2", "ERBB3", "NECTIN4", "SLC39A6", "CD276"}
    for i, r in enumerate(ws_q.iter_rows(values_only=True)):
        if i == 2:
            q_header = list(r)
        elif i > 2 and r[0] in want:
            gene_vals[r[0]] = r
    wb.close()

    col_idx = {str(c).strip(): j for j, c in enumerate(q_header) if c is not None}
    for g, r in gene_vals.items():
        ann[f"MS_{g}"] = [np.log2(safe_float(r[col_idx[ck]])) if ck in col_idx and safe_float(r[col_idx[ck]]) > 0 else np.nan for ck in ann["col_key"]]
    ann["HR_status"] = np.where((ann["ER"] == "pos") | (ann["PR"] == "pos"), "HR+", "HR-")
    return ann


def load_calgb40601():
    df = pd.read_excel(RAW_DIR / "proteomics/PDC000582_sample_table_CRMpaper.xlsx", sheet_name="TableS2B sample data")
    er_pos = (pd.to_numeric(df["ER_status"], errors="coerce") == 1) | df["ER_status"].astype(str).str.upper().str.startswith("POS")
    pr_pos = (pd.to_numeric(df["PR_status"], errors="coerce") == 1) | df["PR_status"].astype(str).str.upper().str.startswith("POS")
    df["HR_status"] = np.where(er_pos | pr_pos, "HR+", "HR-")
    return df


def load_ptrc_tnbc():
    q = pd.read_csv(RAW_DIR / "proteomics/PDC000408_quant_selected_genes.tsv", sep="\t")
    q_t = q.set_index(q.columns[0]).T.apply(pd.to_numeric, errors="coerce").reset_index().rename(columns={"index": "Aliquot"})
    return q_t


def load_metabric():
    p = pd.read_csv(RAW_DIR / "cbioportal/brca_metabric_clinical_patient.tsv", sep="\t")
    s = pd.read_csv(RAW_DIR / "cbioportal/brca_metabric_clinical_sample.tsv", sep="\t")
    rna = pd.read_csv(RAW_DIR / "cbioportal/brca_metabric_mrna_microarray.tsv", sep="\t")
    gistic = pd.read_csv(RAW_DIR / "cbioportal/brca_metabric_gistic.tsv", sep="\t")
    df = p.merge(s.drop(columns=["PATIENT_ID"]), left_on="PATIENT_ID", right_on="SAMPLE_ID", how="left")
    rna_cols = [c for c in rna.columns if c != "SAMPLE_ID"]
    df = df.merge(rna[rna_cols].rename(columns={c: f"RNA_{c}" for c in rna_cols if c != "PATIENT_ID"}), on="PATIENT_ID", how="left")
    df = df.merge(gistic[["PATIENT_ID", "ERBB2"]].rename(columns={"ERBB2": "GISTIC_ERBB2"}), on="PATIENT_ID", how="left")
    er_pos = df["ER_STATUS"].astype(str).str.upper().eq("POSITIVE")
    pr_pos = df["PR_STATUS"].astype(str).str.upper().eq("POSITIVE")
    df["HR_status"] = np.where(er_pos | pr_pos, "HR+", np.where(df["ER_STATUS"].astype(str).str.upper().eq("NEGATIVE"), "HR-", "Unknown"))
    df["os_months"] = pd.to_numeric(df["OS_MONTHS"], errors="coerce")
    df["os_event"] = df["OS_STATUS"].astype(str).str.startswith("1").astype(float)
    df.loc[df["os_months"].isna(), "os_event"] = np.nan
    df["rfs_months"] = pd.to_numeric(df["RFS_MONTHS"], errors="coerce")
    df["rfs_event"] = df["RFS_STATUS"].astype(str).str.startswith("1").astype(float)
    df.loc[df["rfs_months"].isna(), "rfs_event"] = np.nan
    df["age"] = pd.to_numeric(df["AGE_AT_DIAGNOSIS"], errors="coerce")
    return df


def load_korea_smc():
    p = pd.read_csv(RAW_DIR / "cbioportal/brca_smc_2018_clinical_patient.tsv", sep="\t")
    s = pd.read_csv(RAW_DIR / "cbioportal/brca_smc_2018_clinical_sample.tsv", sep="\t")
    rna = pd.read_csv(RAW_DIR / "cbioportal/brca_smc_2018_mrna_tpm.tsv", sep="\t")
    df = p.merge(s.drop(columns=["PATIENT_ID"]), left_on="PATIENT_ID", right_on="SAMPLE_ID", how="left")
    rna_cols = [c for c in rna.columns if c != "SAMPLE_ID"]
    df = df.merge(rna[rna_cols].rename(columns={c: f"RNA_{c}" for c in rna_cols if c != "PATIENT_ID"}), on="PATIENT_ID", how="left")
    for g in ["ERBB2", "ESR1", "PGR", "GAPDH", "ACTB"]:
        if f"RNA_{g}" in df.columns:
            df[f"log2_{g}"] = np.log2(pd.to_numeric(df[f"RNA_{g}"], errors="coerce").clip(lower=0) + 1.0)
    df["HER2_clin"] = np.where(df["SUBTYPE_CONSENSUS"].astype(str).str.contains("HER2+"), "Positive", "Negative")
    df["HR_status"] = np.where(df["SUBTYPE_CONSENSUS"].astype(str).str.contains("ER+"), "HR+", "HR-")
    df["purity"] = pd.to_numeric(df["TUMOR_PURITY"], errors="coerce")
    df["age"] = pd.to_numeric(df["AGE"], errors="coerce")
    return df


def load_mbcproject():
    p = pd.read_csv(RAW_DIR / "cbioportal/brca_mbcproject_2022_clinical_patient.tsv", sep="\t", low_memory=False)
    s = pd.read_csv(RAW_DIR / "cbioportal/brca_mbcproject_2022_clinical_sample.tsv", sep="\t", low_memory=False)
    rna = pd.read_csv(RAW_DIR / "cbioportal/brca_mbcproject_2022_mrna.tsv", sep="\t")
    df = s.merge(p, on="PATIENT_ID", how="left")
    rna_cols = [c for c in rna.columns if c != "PATIENT_ID"]
    df = df.merge(rna[rna_cols].rename(columns={c: f"RNA_{c}" for c in rna_cols if c != "SAMPLE_ID"}), on="SAMPLE_ID", how="left")
    if "RNA_ERBB2" in df.columns:
        df["log2_ERBB2"] = np.log2(pd.to_numeric(df["RNA_ERBB2"], errors="coerce").clip(lower=0) + 1.0)
    df["DX_IHC_int"] = df["DX_HER2IHC"].apply(parse_ihc_score)
    df["BX_IHC_int"] = df["BX_HER2IHC"].apply(parse_ihc_score)
    df["BX_HER2_4tier"] = [
        classify_her2_4tier(ihc, fish, ov)
        for ihc, fish, ov in zip(df["BX_HER2IHC"], df["BX_HER2FISH"], df["BX_HER2OVERALL"])
    ]
    df["DX_HER2_4tier"] = [
        classify_her2_4tier(ihc, None, ov)
        for ihc, ov in zip(df["DX_HER2IHC"], df["DX_HER2OVERALL"])
    ]
    df["HR_status"] = np.where(df["DX_ER"].astype(str).str.upper().eq("POSITIVE") | df["BX_ER"].astype(str).str.upper().eq("POSITIVE"), "HR+", "HR-")
    return df


def load_aurora():
    p = pd.read_csv(RAW_DIR / "cbioportal/brca_aurora_2023_clinical_patient.tsv", sep="\t")
    s = pd.read_csv(RAW_DIR / "cbioportal/brca_aurora_2023_clinical_sample.tsv", sep="\t")
    rna = pd.read_csv(RAW_DIR / "cbioportal/brca_aurora_2023_mrna_z.tsv", sep="\t")
    cna = pd.read_csv(RAW_DIR / "cbioportal/brca_aurora_2023_log2cna.tsv", sep="\t")
    # Strict sole-MSK firewall: exclude the 4 MSK-enrolled patients from AURORA US Network!
    msk_mask = p["PARTICIPATING_SITE"].astype(str).str.contains("Memorial Sloan Kettering", case=False, na=False)
    p = p[~msk_mask].copy()
    s = s[s["PATIENT_ID"].isin(p["PATIENT_ID"])].copy()
    df = s.merge(p, on="PATIENT_ID", how="left")
    rna_cols = [c for c in rna.columns if c != "PATIENT_ID"]
    df = df.merge(rna[rna_cols].rename(columns={c: f"RNAZ_{c}" for c in rna_cols if c != "SAMPLE_ID"}), on="SAMPLE_ID", how="left")
    df = df.merge(cna[["SAMPLE_ID", "ERBB2"]].rename(columns={"ERBB2": "CNA_ERBB2"}), on="SAMPLE_ID", how="left")
    df["PRIM_IHC_int"] = df["PRIM_HER2"].apply(parse_ihc_score)
    df["HR_status"] = np.where(df["PRIM_ER"].astype(str).str.upper().eq("POSITIVE") | df["PRIM_PR"].astype(str).str.upper().eq("POSITIVE"), "HR+", "HR-")
    return df


def load_msk_tdxd_dna():
    tf = tarfile.open(RAW_DIR / "cbioportal/brca_msk_erbb2_2026.tar.gz", "r:gz")
    p = pd.read_csv(tf.extractfile("brca_msk_erbb2_2026/data_clinical_patient.txt"), sep="\t", comment="#")
    s = pd.read_csv(tf.extractfile("brca_msk_erbb2_2026/data_clinical_sample.txt"), sep="\t", comment="#")
    cna = pd.read_csv(tf.extractfile("brca_msk_erbb2_2026/data_cna.txt"), sep="\t")
    seg = pd.read_csv(tf.extractfile("brca_msk_erbb2_2026/data_cna_hg19.seg"), sep="\t")
    mut = pd.read_csv(tf.extractfile("brca_msk_erbb2_2026/data_mutations.txt"), sep="\t", comment="#", low_memory=False)
    tf.close()

    df = s.merge(p, on="PATIENT_ID", how="left")
    erbb2_g = cna[cna["Hugo_Symbol"] == "ERBB2"].iloc[0, 1:].to_dict()
    df["GISTIC_ERBB2"] = df["SAMPLE_ID"].map(erbb2_g).apply(safe_float)

    # Continuous DNA ERBB2 locus seg.mean (chr17:37,844,167-37,886,679 hg19)
    s17 = seg[(seg["chrom"].astype(str) == "17") & (seg["loc.start"] <= 37886679) & (seg["loc.end"] >= 37844167)].copy()
    s17["overlap_bp"] = np.minimum(s17["loc.end"], 37886679) - np.maximum(s17["loc.start"], 37844167)
    s17 = s17.sort_values("overlap_bp", ascending=False).drop_duplicates("ID")
    df["ERBB2_seg_log2"] = df["SAMPLE_ID"].map(s17.set_index("ID")["seg.mean"].to_dict())

    # Purity-adjusted absolute DNA copy number estimate: CN = (2^(seg_log2+1) - 2*(1-p)) / p
    df["purity_frac"] = pd.to_numeric(df["TUMOR_PURITY"], errors="coerce") / 100.0
    raw_cn = 2.0 * (2.0 ** df["ERBB2_seg_log2"])
    df["ERBB2_abs_cn_est"] = np.where(
        df["purity_frac"].notna() & (df["purity_frac"] >= 0.15) & df["ERBB2_seg_log2"].notna(),
        np.clip((raw_cn - 2.0 * (1.0 - df["purity_frac"])) / df["purity_frac"], 0.0, 20.0),
        np.nan
    )

    # Somatic ERBB2, PIK3CA, TP53, ESR1 mutations
    for g in ["ERBB2", "PIK3CA", "TP53", "ESR1", "TOP1"]:
        mut_sids = set(mut[mut["Hugo_Symbol"] == g]["Tumor_Sample_Barcode"])
        df[f"MUT_{g}"] = df["SAMPLE_ID"].isin(mut_sids).astype(int)

    df["os_months"] = pd.to_numeric(df["OS_MONTHS"], errors="coerce")
    df["os_event"] = df["OS_STATUS"].astype(str).str.startswith("1").astype(int)
    return df


def load_scanb(skip_expr=False):
    # 1. Staaf 2022 clinical table (N=9,206)
    sb9206 = pd.read_excel(RAW_DIR / "scanb/scanb_staaf2022_clinical_MOESM2_ESM.xlsx", sheet_name="SCANB.9206")

    # 2. GSE96058 clinical metadata (3,273 primary + 136 technical replicates = 3,409)
    meta_rows = []
    for plat in ("GPL11154", "GPL18573"):
        p_sm = RAW_DIR / f"scanb/GSE96058-{plat}_series_matrix.txt.gz"
        titles = []
        geo_ids = []
        chars = {}
        with gzip.open(p_sm, "rt", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if ln.startswith("!Sample_title"):
                    titles = [x.strip().strip('"') for x in ln.rstrip("\n").split("\t")[1:]]
                elif ln.startswith("!Sample_geo_accession"):
                    geo_ids = [x.strip().strip('"') for x in ln.rstrip("\n").split("\t")[1:]]
                elif ln.startswith("!Sample_characteristics_ch1"):
                    parts = [x.strip().strip('"') for x in ln.rstrip("\n").split("\t")[1:]]
                    if parts and ":" in parts[0]:
                        k = parts[0].split(":", 1)[0].strip().lower()
                        vals = [x.split(":", 1)[1].strip() if ":" in x else x for x in parts]
                        if k not in chars:
                            chars[k] = vals
        for i, title in enumerate(titles):
            rec = {"sample_title": title, "geo_accession": geo_ids[i] if i < len(geo_ids) else "", "platform": plat}
            for k, vals in chars.items():
                rec[k] = vals[i] if i < len(vals) else ""
            meta_rows.append(rec)
    gse_meta = pd.DataFrame(meta_rows)

    expr_path = RAW_DIR / "scanb/GSE96058_selected_genes_3409.csv"
    if skip_expr and not expr_path.exists():
        return sb9206, gse_meta, None

    expr = pd.read_csv(expr_path, index_col=0)
    expr_t = expr.T.apply(pd.to_numeric, errors="coerce")
    expr_t.index.name = "sample_title"
    expr_t = expr_t.reset_index()
    expr_t = expr_t.rename(columns={c: f"RNA_{c}" for c in expr_t.columns if c != "sample_title"})

    gse = gse_meta.merge(expr_t, on="sample_title", how="inner")
    gse["is_replicate"] = gse["sample_title"].str.contains("repl", case=False, na=False)
    gse["base_id"] = gse["sample_title"].str.replace("repl$", "", regex=True)
    gse["age"] = pd.to_numeric(gse.get("age at diagnosis"), errors="coerce")
    gse["tumor_size_mm"] = pd.to_numeric(gse.get("tumor size"), errors="coerce")
    gse["os_months"] = pd.to_numeric(gse.get("overall survival days"), errors="coerce") / 30.4375
    gse["os_event"] = pd.to_numeric(gse.get("overall survival event"), errors="coerce")
    gse["her2_clin"] = np.where(gse.get("her2 status").astype(str) == "1", "Positive",
                                np.where(gse.get("her2 status").astype(str) == "0", "Negative", "Unknown"))
    er_pos = gse.get("er status").astype(str) == "1"
    pr_pos = gse.get("pgr status").astype(str) == "1"
    er_neg = gse.get("er status").astype(str) == "0"
    pr_neg = gse.get("pgr status").astype(str) == "0"
    gse["HR_status"] = np.where(er_pos | pr_pos, "HR+", np.where(er_neg & pr_neg, "HR-", "Unknown"))
    return sb9206, gse_meta, gse


# ===========================================================================
# 3. Main Analytical Modules
# ===========================================================================
def fit_gmm_erbb2(vals, seed=42):
    """Fit 2-component GMM (Non-Amplified vs Amplified) on continuous ERBB2."""
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    gmm = GaussianMixture(n_components=2, covariance_type="full", random_state=seed, n_init=10)
    gmm.fit(v.reshape(-1, 1))
    means = gmm.means_.ravel()
    sds = np.sqrt(gmm.covariances_.ravel())
    weights = gmm.weights_.ravel()
    order = np.argsort(means)
    lo, hi = order[0], order[1]
    # Posterior probability of belonging to amplified (upper) component
    # Find intersection threshold where P(hi | x) = 0.5
    grid = np.linspace(means[lo], means[hi], 2000)
    p_hi = gmm.predict_proba(grid.reshape(-1, 1))[:, hi]
    cross_idx = int(np.argmin(np.abs(p_hi - 0.5)))
    amp_thresh = float(grid[cross_idx])
    return {
        "n": int(len(v)),
        "nonamp_mean": round(float(means[lo]), 4),
        "nonamp_sd": round(float(sds[lo]), 4),
        "nonamp_weight": round(float(weights[lo]), 4),
        "amp_mean": round(float(means[hi]), 4),
        "amp_sd": round(float(sds[hi]), 4),
        "amp_weight": round(float(weights[hi]), 4),
        "amp_threshold": round(amp_thresh, 4),
        "bic_2comp": round(float(gmm.bic(v.reshape(-1, 1))), 2),
        "bic_1comp": round(float(GaussianMixture(1, random_state=seed).fit(v.reshape(-1, 1)).bic(v.reshape(-1, 1))), 2),
        "_gmm": gmm,
        "_hi_idx": int(hi),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-scanb-expr", action="store_true", help="Dry-test 12 cohorts before GSE96058 completes")
    args = ap.parse_args()

    print("=" * 76)
    print("HER2-LOW PROTEOGENOMIC STUDY (HER2Low) — FULL MULTI-CONTINENTAL QUANTITATIVE HER2 CALIBRATION ENGINE")
    print("=" * 76)

    # Load all real public cohorts
    tcga = load_tcga()
    cptac = load_cptac()
    taiwan = load_taiwan()
    sweden_ms = load_sweden_johansson()
    calgb = load_calgb40601()
    ptrc_tnbc = load_ptrc_tnbc()
    metabric = load_metabric()
    korea = load_korea_smc()
    mbc = load_mbcproject()
    aurora = load_aurora()
    msk = load_msk_tdxd_dna()
    sb9206, gse_meta, scanb_gse = load_scanb(skip_expr=args.skip_scanb_expr)

    # Primary (non-replicate) SCAN-B GSE96058 & paired technical replicates
    scanb_prim = scanb_gse[~scanb_gse["is_replicate"]].copy() if scanb_gse is not None else None
    scanb_reps = scanb_gse[scanb_gse["is_replicate"]].copy() if scanb_gse is not None else None

    results = {"meta": {"topic_id": "HER2Low", "article": "HER2-low proteogenomic study", "random_seed": 20261213}}

    # -----------------------------------------------------------------------
    # MODULE 1: Harmonized Multi-Continental Cohort Summary (Table 1)
    # -----------------------------------------------------------------------
    print("\n[1/7] Building Harmonized Multi-Continental Cohort Ledger (Table 1)...")
    sb9206_fuc = sb9206[sb9206["Follow.up.cohort"] == True]
    n_tcga_ihc = int(tcga["IHC_int"].notna().sum())
    n_cptac_ihc = int(cptac["IHC_int"].notna().sum())
    n_tw_ihc = int(taiwan["IHC_int"].notna().sum())
    n_mbc_unique_pts = int(mbc["PATIENT_ID"].nunique())
    n_aurora_unique_pts = int(aurora["PATIENT_ID"].nunique())
    n_calgb_pts = int(calgb["Patient_ID"].nunique())
    n_ptrc_tnbc = int(len(ptrc_tnbc))

    # Deduplicated total unique breast cancer patients across all independent non-overlapping cohorts:
    # SCAN-B v4 clinical (N=9,206; GSE96058 N=3,273 RNA-seq nested inside SCAN-B — NOT double counted!),
    # TCGA (N=1,101; PDC000173 N=105 nested inside TCGA — NOT double counted!),
    # CPTAC Prospective PDC000120 (N=122), Taiwan PDC000461 (N=140), Sweden Johansson (N=45),
    # CALGB40601 PDC000582 (N=59 unique pts / 75 biopsies), PTRC TNBC PDC000408 (N=30 quantified aliquots),
    # METABRIC (N=2,509), Korea SMC (N=187), MBCProject (N=301 pts / 379 samples), AURORA (N=55 pts / 155 samples),
    # MSK T-DXd Targeted DNA (N=272).
    n_total_unique_patients = (
        int(sb9206["Patient"].nunique()) + int(len(tcga)) + int(len(cptac)) + int(len(taiwan)) +
        int(len(sweden_ms)) + n_calgb_pts + n_ptrc_tnbc + int(len(metabric)) +
        int(len(korea)) + n_mbc_unique_pts + n_aurora_unique_pts + int(len(msk))
    )
    n_ms_total_tumors = (
        int(cptac["MS_ERBB2"].notna().sum()) + int(tcga["MS_ERBB2"].notna().sum()) +
        int(taiwan["MS_ERBB2"].notna().sum()) + int(sweden_ms["MS_ERBB2"].notna().sum()) +
        int(calgb["ERBB2_protein"].notna().sum()) + int(ptrc_tnbc["ERBB2"].notna().sum())
    )
    n_ms_unique_patients = (
        int(cptac["MS_ERBB2"].notna().sum()) + int(tcga["MS_ERBB2"].notna().sum()) +
        int(taiwan["MS_ERBB2"].notna().sum()) + int(sweden_ms["MS_ERBB2"].notna().sum()) +
        int(calgb.dropna(subset=["ERBB2_protein"])["Patient_ID"].nunique()) + int(ptrc_tnbc["ERBB2"].notna().sum())
    )
    print(f"  Deduplicated Unique Patients Across 12 Independent Studies (3 Continents): N = {n_total_unique_patients:,}")
    print(f"  Total Quantitative MS Proteome Biopsies (Unique Patients):               n = {n_ms_total_tumors} ({n_ms_unique_patients} pts)")

    cohorts_table = [
        {
            "cohort": "SCAN-B v4 (Clinical) / GSE96058 (RNA-seq)",
            "region": "Europe (Sweden)",
            "setting": "Early (Population-Based)",
            "n_patients": int(sb9206["Patient"].nunique()),
            "n_rna": int(len(scanb_prim)) if scanb_prim is not None else 0,
            "n_tech_replicates": int(len(scanb_reps)) if scanb_reps is not None else 0,
            "n_protein_ms_or_rppa": 0,
            "n_granular_ihc": 0,
            "her2_neg_n": int((sb9206_fuc["HER2"] == "Negative").sum()),
            "her2_pos_n": int((sb9206_fuc["HER2"] == "Positive").sum()),
            "hr_pos_pct": round(float((sb9206_fuc["ER"] == "Positive").mean() * 100), 1),
            "platform": "Illumina RNA-seq (log2 FPKM) + PAM50/ROR",
            "role": "Population ERBB2 distribution, technical precision (136 reps), non-ADC prognosis & DCA",
        },
        {
            "cohort": "TCGA-BRCA + CPTAC-TCGA (PDC000173)",
            "region": "North America (US)",
            "setting": "Early/Primary",
            "n_patients": int(len(tcga)),
            "n_rna": int(tcga["log2_ERBB2"].notna().sum()),
            "n_protein_ms_or_rppa": int(tcga["RPPA_ERBB2"].notna().sum()),
            "n_ms": int(tcga["MS_ERBB2"].notna().sum()),
            "n_granular_ihc": n_tcga_ihc,
            "ihc_dist": {k: int(v) for k, v in Counter(tcga["IHC_int"].dropna()).items()},
            "hr_pos_pct": round(float((tcga["HR_status"] == "HR+").sum() / max((tcga["HR_status"] != "Unknown").sum(), 1) * 100), 1),
            "platform": "RNA-seq (RSEM) + RPPA + iTRAQ4 MS + IHC 0/1+/2+/3+ & FISH",
            "role": "Primary 4-tier IHC vs RNA-seq vs RPPA vs iTRAQ4 MS calibration engine",
        },
        {
            "cohort": "CPTAC Prospective BI (PDC000120)",
            "region": "North America (US)",
            "setting": "Early/Primary",
            "n_patients": int(len(cptac)),
            "n_rna": int(cptac["RNA_ERBB2"].notna().sum()),
            "n_protein_ms_or_rppa": int(cptac["MS_ERBB2"].notna().sum()),
            "n_granular_ihc": n_cptac_ihc,
            "ihc_dist": {k: int(v) for k, v in Counter(cptac["IHC_int"].dropna()).items()},
            "hr_pos_pct": round(float((cptac["HR_status"] == "HR+").sum() / max((cptac["HR_status"] != "Unknown").sum(), 1) * 100), 1),
            "platform": "RNA-seq + TMT10 MS + S039 IHC 0/1+/2+/3+ + Purity & Ischemia",
            "role": "Antibody-independent TMT10 MS calibration & purity/cold-ischemia audit",
        },
        {
            "cohort": "Taiwan Academia Sinica / TSGH (PDC000461)",
            "region": "East Asia (Taiwan)",
            "setting": "Early/Primary",
            "n_patients": int(len(taiwan)),
            "n_rna": int(taiwan["RNA_ERBB2"].notna().sum()),
            "n_protein_ms_or_rppa": int(taiwan["MS_ERBB2"].notna().sum()),
            "n_granular_ihc": n_tw_ihc,
            "ihc_dist": {k: int(v) for k, v in Counter(taiwan["IHC_int"].dropna()).items()},
            "hr_pos_pct": round(float((taiwan["HR_status"] == "HR+").mean() * 100), 1),
            "platform": "RNA-seq + TMT10 MS + Dako HercepTest IHC 0/1+/2+/3+ & FISH",
            "role": "East Asian cross-continental MS/RNA external validation & IHC drift proof",
        },
        {
            "cohort": "Sweden Oslo2/Stockholm (Johansson 2019)",
            "region": "Europe (Sweden)",
            "setting": "Early/Primary",
            "n_patients": int(len(sweden_ms)),
            "n_rna": 0,
            "n_protein_ms_or_rppa": int(sweden_ms["MS_ERBB2"].notna().sum()),
            "n_granular_ihc": 0,
            "hr_pos_pct": round(float((sweden_ms["HR_status"] == "HR+").mean() * 100), 1),
            "platform": "TMT10 MS (9,995 proteins) + Pathology Cellularity",
            "role": "European MS proteome external replication & tumor-cellularity check",
        },
        {
            "cohort": "PTRC CALGB40601 Trial (PDC000582)",
            "region": "North America (US)",
            "setting": "Neoadjuvant Clinical Trial (HER2+)",
            "n_patients": n_calgb_pts,
            "n_samples": int(len(calgb)),
            "n_rna": int(calgb["ERBB2_RNA"].notna().sum()),
            "n_protein_ms_or_rppa": int(calgb["ERBB2_protein"].notna().sum()),
            "n_granular_ihc": 0,
            "hr_pos_pct": round(float((calgb.drop_duplicates("Patient_ID")["HR_status"] == "HR+").mean() * 100), 1),
            "platform": "RNA-seq + TMT16 MS + DNA CNA + pCR",
            "role": "Clinical-trial positive-control upper-range MS-RNA calibration anchor",
        },
        {
            "cohort": "PTRC TNBC Proteome (PDC000408)",
            "region": "North America (US)",
            "setting": "Early/Primary TNBC",
            "n_patients": n_ptrc_tnbc,
            "n_rna": 0,
            "n_protein_ms_or_rppa": int(ptrc_tnbc["ERBB2"].notna().sum()),
            "n_granular_ihc": 0,
            "hr_pos_pct": 0.0,
            "platform": "TMT11 MS Proteome",
            "role": "TNBC lower-dynamic-range MS baseline anchor",
        },
        {
            "cohort": "METABRIC (brca_metabric)",
            "region": "Europe/North America (UK/Canada)",
            "setting": "Early/Primary (20-yr Follow-up)",
            "n_patients": int(len(metabric)),
            "n_rna": int(metabric["RNA_ERBB2"].notna().sum()),
            "n_protein_ms_or_rppa": 0,
            "n_granular_ihc": 0,
            "hr_pos_pct": round(float((metabric["HR_status"] == "HR+").sum() / max((metabric["HR_status"] != "Unknown").sum(), 1) * 100), 1),
            "platform": "Illumina HT-12 Microarray + SNP6 CNA + Cellularity + 20-yr OS/RFS",
            "role": "Cross-platform microarray replication, cellularity audit & 20-yr prognostic calibration",
        },
        {
            "cohort": "Korea SMC (brca_smc_2018)",
            "region": "East Asia (South Korea)",
            "setting": "Early/Primary (Enriched Young Asian)",
            "n_patients": int(len(korea)),
            "n_rna": int(korea["log2_ERBB2"].notna().sum()),
            "n_protein_ms_or_rppa": 0,
            "n_granular_ihc": 0,
            "hr_pos_pct": round(float((korea["HR_status"] == "HR+").mean() * 100), 1),
            "platform": "RNA-seq (TPM) + IHC Subtype + Tumor Purity",
            "role": "East Asian transcriptomic threshold portability & purity replication",
        },
        {
            "cohort": "MBCProject (brca_mbcproject_2022)",
            "region": "North America (US)",
            "setting": "Metastatic",
            "n_patients": n_mbc_unique_pts,
            "n_samples": int(len(mbc)),
            "n_rna": int(mbc["log2_ERBB2"].notna().sum()),
            "n_protein_ms_or_rppa": 0,
            "n_granular_ihc": int(mbc["BX_IHC_int"].notna().sum()),
            "ihc_dist": {k: int(v) for k, v in Counter(mbc["BX_IHC_int"].dropna()).items()},
            "hr_pos_pct": round(float((mbc["HR_status"] == "HR+").mean() * 100), 1),
            "platform": "RNA-seq + Paired Primary (DX) & Metastatic Biopsy (BX) IHC 0/1+/2+/3+",
            "role": "Metastatic granular IHC calibration & paired primary-to-metastatic IHC switching",
        },
        {
            "cohort": "AURORA US Network (brca_aurora_2023)",
            "region": "North America (US)",
            "setting": "Matched Primary-Metastasis",
            "n_patients": n_aurora_unique_pts,
            "n_samples": int(len(aurora)),
            "n_rna": int(aurora["RNAZ_ERBB2"].notna().sum()),
            "n_protein_ms_or_rppa": 0,
            "n_granular_ihc": int(aurora.drop_duplicates("PATIENT_ID")["PRIM_IHC_int"].notna().sum()),
            "hr_pos_pct": round(float((aurora.drop_duplicates("PATIENT_ID")["HR_status"] == "HR+").mean() * 100), 1),
            "platform": "Matched Primary-Metastasis RNA-seq + DNA log2CNA + Tumor Nuclei%",
            "role": "Spatial/temporal primary-to-metastasis ERBB2 quantitative trajectory & switching",
        },
        {
            "cohort": "MSK HER2-Low/Null T-DXd (brca_msk_erbb2_2026 — Sole MSK Cohort)",
            "region": "North America (US)",
            "setting": "Metastatic T-DXd Treated (Targeted DNA Only)",
            "n_patients": int(len(msk)),
            "n_rna": 0,
            "n_protein_ms_or_rppa": 0,
            "n_granular_ihc": 0,
            "platform": "MSK-IMPACT / MSK-ACCESS Targeted DNA (hg19.seg CNA + GISTIC + Mutations) + OS",
            "role": "Orthogonal DNA-level ERBB2 copy-number calibration & real-world T-DXd survival anchor",
        },
    ]
    results["cohort_summary"] = {
        "n_independent_studies": len(cohorts_table),
        "n_continents": 3,
        "n_total_unique_patients_dedup": n_total_unique_patients,
        "n_ms_proteome_cohorts": 6,
        "n_ms_proteome_tumors": n_ms_total_tumors,
        "n_ms_proteome_unique_patients": n_ms_unique_patients,
        "n_aurora_msk_excluded": 4,
        "n_rppa_tumors": int(tcga["RPPA_ERBB2"].notna().sum()),
        "cohorts": cohorts_table,
    }

    # -----------------------------------------------------------------------
    # MODULE 2: IHC 0 vs 1+ vs 2+/ISH- Quantitative Overlap & Drift (HR-Stratified!)
    # -----------------------------------------------------------------------
    print("\n[2/7] Computing Granular IHC 0 vs 1+ vs 2+/ISH- Overlap (HR-Stratified & ESR1-Adjusted)...")
    # Institutional IHC drift comparison across TCGA (US), CPTAC S039 (US), Taiwan TSGH (East Asia Dako), MBCProject (US Met)
    def ihc_pcts(series):
        c = Counter(series.dropna())
        tot = sum(c.values())
        return {"n": tot, **{k: {"n": int(c.get(k, 0)), "pct": round(c.get(k, 0) / max(tot, 1) * 100, 1)} for k in ("0", "1+", "2+", "3+")}}

    ihc_drift = {
        "TCGA_US": ihc_pcts(tcga["IHC_int"]),
        "CPTAC_US_S039": ihc_pcts(cptac["IHC_int"]),
        "Taiwan_EastAsia_Dako": ihc_pcts(taiwan["IHC_int"]),
        "MBCProject_US_Primary_DX": ihc_pcts(mbc.drop_duplicates("PATIENT_ID")["DX_IHC_int"]),
        "MBCProject_US_MetBiopsy_BX": ihc_pcts(mbc["BX_IHC_int"]),
    }
    # Chi-square test of IHC score distribution homogeneity across TCGA vs CPTAC vs Taiwan
    cont_mat = np.array([
        [ihc_drift["TCGA_US"][k]["n"] for k in ("0", "1+", "2+", "3+")],
        [ihc_drift["CPTAC_US_S039"][k]["n"] for k in ("0", "1+", "2+", "3+")],
        [ihc_drift["Taiwan_EastAsia_Dako"][k]["n"] for k in ("0", "1+", "2+", "3+")],
    ])
    chi2_drift, p_drift, dof_drift, _ = stats.chi2_contingency(cont_mat)
    ihc_drift["homogeneity_chi2"] = round(float(chi2_drift), 2)
    ihc_drift["homogeneity_df"] = int(dof_drift)
    ihc_drift["homogeneity_p"] = float(p_drift)
    print(f"  Inter-institutional IHC scoring drift chi2={chi2_drift:.1f}, P={p_drift:.2e} "
          f"(IHC 0: TCGA {ihc_drift['TCGA_US']['0']['pct']}% vs CPTAC {ihc_drift['CPTAC_US_S039']['0']['pct']}% vs Taiwan {ihc_drift['Taiwan_EastAsia_Dako']['0']['pct']}%)")

    # TCGA ESR1-adjusted residual ERBB2 (non-amplified)
    tc_nonamp = tcga[tcga["HER2_4tier_gistic_resolved"].isin(["IHC_0", "IHC_1plus", "IHC_2plus_ISHneg"])].copy()
    mask_esr = tc_nonamp["log2_ERBB2"].notna() & tc_nonamp["log2_ESR1"].notna()
    sl_esr, int_esr = np.polyfit(tc_nonamp.loc[mask_esr, "log2_ESR1"], tc_nonamp.loc[mask_esr, "log2_ERBB2"], 1)
    tc_nonamp["erbb2_esr1_resid"] = tc_nonamp["log2_ERBB2"] - (sl_esr * tc_nonamp["log2_ESR1"] + int_esr)

    overlap_results = {
        "institutional_ihc_drift": ihc_drift,
        "TCGA_RNA_All": {
            "0_vs_1plus": overlap_stats(tcga.loc[tcga["HER2_4tier_gistic_resolved"] == "IHC_0", "log2_ERBB2"],
                                        tcga.loc[tcga["HER2_4tier_gistic_resolved"] == "IHC_1plus", "log2_ERBB2"]),
            "1plus_vs_2plusISHneg": overlap_stats(tcga.loc[tcga["HER2_4tier_gistic_resolved"] == "IHC_1plus", "log2_ERBB2"],
                                                  tcga.loc[tcga["HER2_4tier_gistic_resolved"] == "IHC_2plus_ISHneg", "log2_ERBB2"]),
            "0_vs_2plusISHneg": overlap_stats(tcga.loc[tcga["HER2_4tier_gistic_resolved"] == "IHC_0", "log2_ERBB2"],
                                              tcga.loc[tcga["HER2_4tier_gistic_resolved"] == "IHC_2plus_ISHneg", "log2_ERBB2"]),
            "Low_vs_HER2Pos": overlap_stats(tcga.loc[tcga["HER2_4tier_gistic_resolved"].isin(["IHC_1plus", "IHC_2plus_ISHneg"]), "log2_ERBB2"],
                                            tcga.loc[tcga["HER2_4tier_gistic_resolved"] == "HER2_Pos", "log2_ERBB2"]),
        },
        "TCGA_RNA_HRpos": {
            "0_vs_1plus": overlap_stats(tcga.loc[(tcga["HR_status"] == "HR+") & (tcga["HER2_4tier_gistic_resolved"] == "IHC_0"), "log2_ERBB2"],
                                        tcga.loc[(tcga["HR_status"] == "HR+") & (tcga["HER2_4tier_gistic_resolved"] == "IHC_1plus"), "log2_ERBB2"]),
            "1plus_vs_2plusISHneg": overlap_stats(tcga.loc[(tcga["HR_status"] == "HR+") & (tcga["HER2_4tier_gistic_resolved"] == "IHC_1plus"), "log2_ERBB2"],
                                                  tcga.loc[(tcga["HR_status"] == "HR+") & (tcga["HER2_4tier_gistic_resolved"] == "IHC_2plus_ISHneg"), "log2_ERBB2"]),
            "0_vs_HER2Low": overlap_stats(tcga.loc[(tcga["HR_status"] == "HR+") & (tcga["HER2_4tier_gistic_resolved"] == "IHC_0"), "log2_ERBB2"],
                                          tcga.loc[(tcga["HR_status"] == "HR+") & (tcga["HER2_4tier_gistic_resolved"].isin(["IHC_1plus", "IHC_2plus_ISHneg"])), "log2_ERBB2"]),
        },
        "TCGA_RNA_TNBC": {
            "0_vs_1plus": overlap_stats(tcga.loc[(tcga["HR_status"] == "HR-") & (tcga["HER2_4tier_gistic_resolved"] == "IHC_0"), "log2_ERBB2"],
                                        tcga.loc[(tcga["HR_status"] == "HR-") & (tcga["HER2_4tier_gistic_resolved"] == "IHC_1plus"), "log2_ERBB2"]),
            "0_vs_HER2Low": overlap_stats(tcga.loc[(tcga["HR_status"] == "HR-") & (tcga["HER2_4tier_gistic_resolved"] == "IHC_0"), "log2_ERBB2"],
                                          tcga.loc[(tcga["HR_status"] == "HR-") & (tcga["HER2_4tier_gistic_resolved"].isin(["IHC_1plus", "IHC_2plus_ISHneg"])), "log2_ERBB2"]),
        },
        "TCGA_RNA_ESR1_Adjusted": {
            "esr1_slope": round(float(sl_esr), 4),
            "0_vs_1plus": overlap_stats(tc_nonamp.loc[tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_0", "erbb2_esr1_resid"],
                                        tc_nonamp.loc[tc_nonamp["HER2_4tier_gistic_resolved"] == "IHC_1plus", "erbb2_esr1_resid"]),
        },
        "TCGA_RPPA_All": {
            "0_vs_1plus": overlap_stats(tcga.loc[tcga["HER2_4tier_gistic_resolved"] == "IHC_0", "RPPA_ERBB2"],
                                        tcga.loc[tcga["HER2_4tier_gistic_resolved"] == "IHC_1plus", "RPPA_ERBB2"]),
            "1plus_vs_2plusISHneg": overlap_stats(tcga.loc[tcga["HER2_4tier_gistic_resolved"] == "IHC_1plus", "RPPA_ERBB2"],
                                                  tcga.loc[tcga["HER2_4tier_gistic_resolved"] == "IHC_2plus_ISHneg", "RPPA_ERBB2"]),
            "Low_vs_HER2Pos": overlap_stats(tcga.loc[tcga["HER2_4tier_gistic_resolved"].isin(["IHC_1plus", "IHC_2plus_ISHneg"]), "RPPA_ERBB2"],
                                            tcga.loc[tcga["HER2_4tier_gistic_resolved"] == "HER2_Pos", "RPPA_ERBB2"]),
        },
        "TCGA_RPPA_HRpos": {
            "0_vs_1plus": overlap_stats(tcga.loc[(tcga["HR_status"] == "HR+") & (tcga["HER2_4tier_gistic_resolved"] == "IHC_0"), "RPPA_ERBB2"],
                                        tcga.loc[(tcga["HR_status"] == "HR+") & (tcga["HER2_4tier_gistic_resolved"] == "IHC_1plus"), "RPPA_ERBB2"]),
        },
        "TCGA_RPPA_TNBC": {
            "0_vs_1plus": overlap_stats(tcga.loc[(tcga["HR_status"] == "HR-") & (tcga["HER2_4tier_gistic_resolved"] == "IHC_0"), "RPPA_ERBB2"],
                                        tcga.loc[(tcga["HR_status"] == "HR-") & (tcga["HER2_4tier_gistic_resolved"] == "IHC_1plus"), "RPPA_ERBB2"]),
        },
        "PDC000173_iTRAQ_MS_TCGA": {
            "0_vs_1plus": overlap_stats(tcga.loc[tcga["HER2_4tier_gistic_resolved"] == "IHC_0", "MS_ERBB2"],
                                        tcga.loc[tcga["HER2_4tier_gistic_resolved"] == "IHC_1plus", "MS_ERBB2"]),
            "0_vs_HER2Low": overlap_stats(tcga.loc[tcga["HER2_4tier_gistic_resolved"] == "IHC_0", "MS_ERBB2"],
                                          tcga.loc[tcga["HER2_4tier_gistic_resolved"].isin(["IHC_1plus", "IHC_2plus_ISHneg"]), "MS_ERBB2"]),
            "1plus_vs_2plusISHneg": overlap_stats(tcga.loc[tcga["HER2_4tier_gistic_resolved"] == "IHC_1plus", "MS_ERBB2"],
                                                  tcga.loc[tcga["HER2_4tier_gistic_resolved"] == "IHC_2plus_ISHneg", "MS_ERBB2"]),
            "Low_vs_HER2Pos": overlap_stats(tcga.loc[tcga["HER2_4tier_gistic_resolved"].isin(["IHC_1plus", "IHC_2plus_ISHneg"]), "MS_ERBB2"],
                                            tcga.loc[tcga["HER2_4tier_gistic_resolved"] == "HER2_Pos", "MS_ERBB2"]),
        },
        "CPTAC_PDC000120_TMT10_MS": {
            "0_vs_1plus": overlap_stats(cptac.loc[cptac["HER2_4tier"] == "IHC_0", "MS_ERBB2"],
                                        cptac.loc[cptac["HER2_4tier"] == "IHC_1plus", "MS_ERBB2"]),
            "0_vs_HER2Low": overlap_stats(cptac.loc[cptac["HER2_4tier"] == "IHC_0", "MS_ERBB2"],
                                          cptac.loc[cptac["HER2_4tier"].isin(["IHC_1plus", "IHC_2plus_ISHneg", "IHC_2plus_UnkISH"]), "MS_ERBB2"]),
            "0_vs_1plus_HRpos": overlap_stats(cptac.loc[(cptac["HR_status"] == "HR+") & (cptac["HER2_4tier"] == "IHC_0"), "MS_ERBB2"],
                                              cptac.loc[(cptac["HR_status"] == "HR+") & (cptac["HER2_4tier"] == "IHC_1plus"), "MS_ERBB2"]),
            "Low_vs_HER2Pos": overlap_stats(cptac.loc[cptac["HER2_4tier"].isin(["IHC_1plus", "IHC_2plus_ISHneg", "IHC_2plus_UnkISH"]), "MS_ERBB2"],
                                            cptac.loc[cptac["HER2_4tier"] == "HER2_Pos", "MS_ERBB2"]),
        },
        "CPTAC_PDC000120_RNA": {
            "0_vs_1plus": overlap_stats(cptac.loc[cptac["HER2_4tier"] == "IHC_0", "RNA_ERBB2"],
                                        cptac.loc[cptac["HER2_4tier"] == "IHC_1plus", "RNA_ERBB2"]),
            "0_vs_HER2Low": overlap_stats(cptac.loc[cptac["HER2_4tier"] == "IHC_0", "RNA_ERBB2"],
                                          cptac.loc[cptac["HER2_4tier"].isin(["IHC_1plus", "IHC_2plus_ISHneg", "IHC_2plus_UnkISH"]), "RNA_ERBB2"]),
        },
        "Taiwan_PDC000461_TMT10_MS": {
            "1plus_vs_2plusISHneg": overlap_stats(taiwan.loc[taiwan["HER2_4tier"] == "IHC_1plus", "MS_ERBB2"],
                                                  taiwan.loc[taiwan["HER2_4tier"] == "IHC_2plus_ISHneg", "MS_ERBB2"]),
            "1plus_vs_2plusISHneg_HRpos": overlap_stats(taiwan.loc[(taiwan["HR_status"] == "HR+") & (taiwan["HER2_4tier"] == "IHC_1plus"), "MS_ERBB2"],
                                                        taiwan.loc[(taiwan["HR_status"] == "HR+") & (taiwan["HER2_4tier"] == "IHC_2plus_ISHneg"), "MS_ERBB2"]),
            "Low_vs_HER2Pos": overlap_stats(taiwan.loc[taiwan["HER2_4tier"].isin(["IHC_1plus", "IHC_2plus_ISHneg"]), "MS_ERBB2"],
                                            taiwan.loc[taiwan["HER2_4tier"] == "HER2_Pos", "MS_ERBB2"]),
        },
        "Taiwan_PDC000461_RNA": {
            "1plus_vs_2plusISHneg": overlap_stats(taiwan.loc[taiwan["HER2_4tier"] == "IHC_1plus", "RNA_ERBB2"],
                                                  taiwan.loc[taiwan["HER2_4tier"] == "IHC_2plus_ISHneg", "RNA_ERBB2"]),
            "Low_vs_HER2Pos": overlap_stats(taiwan.loc[taiwan["HER2_4tier"].isin(["IHC_1plus", "IHC_2plus_ISHneg"]), "RNA_ERBB2"],
                                            taiwan.loc[taiwan["HER2_4tier"] == "HER2_Pos", "RNA_ERBB2"]),
        },
        "MBCProject_Metastatic_RNA": {
            "0_vs_1plus": overlap_stats(mbc.loc[mbc["BX_HER2_4tier"] == "IHC_0", "log2_ERBB2"],
                                        mbc.loc[mbc["BX_HER2_4tier"] == "IHC_1plus", "log2_ERBB2"]),
            "0_vs_HER2Low": overlap_stats(mbc.loc[mbc["BX_HER2_4tier"] == "IHC_0", "log2_ERBB2"],
                                          mbc.loc[mbc["BX_HER2_4tier"].isin(["IHC_1plus", "IHC_2plus_ISHneg", "IHC_2plus_UnkISH"]), "log2_ERBB2"]),
        },
        "HRpos_vs_TNBC_Within_NonAmp": {
            "TCGA_RNA": overlap_stats(tc_nonamp.loc[tc_nonamp["HR_status"] == "HR-", "log2_ERBB2"],
                                      tc_nonamp.loc[tc_nonamp["HR_status"] == "HR+", "log2_ERBB2"]),
            "TCGA_RPPA": overlap_stats(tc_nonamp.loc[tc_nonamp["HR_status"] == "HR-", "RPPA_ERBB2"],
                                       tc_nonamp.loc[tc_nonamp["HR_status"] == "HR+", "RPPA_ERBB2"]),
            "CPTAC_MS": overlap_stats(cptac.loc[(cptac["ERBB2_PROTEOGENOMIC_STATUS"].astype(str).str.lower() == "negative") & (cptac["HR_status"] == "HR-"), "MS_ERBB2"],
                                      cptac.loc[(cptac["ERBB2_PROTEOGENOMIC_STATUS"].astype(str).str.lower() == "negative") & (cptac["HR_status"] == "HR+"), "MS_ERBB2"]),
            "Taiwan_MS": overlap_stats(taiwan.loc[(taiwan["Her2"] == "Negative") & (taiwan["HR_status"] == "HR-"), "MS_ERBB2"],
                                       taiwan.loc[(taiwan["Her2"] == "Negative") & (taiwan["HR_status"] == "HR+"), "MS_ERBB2"]),
            "METABRIC_RNA": overlap_stats(metabric.loc[(metabric["HER2_STATUS"] == "Negative") & (metabric["HR_status"] == "HR-"), "RNA_ERBB2"],
                                          metabric.loc[(metabric["HER2_STATUS"] == "Negative") & (metabric["HR_status"] == "HR+"), "RNA_ERBB2"]),
        },
    }
    print(f"  TCGA RNA IHC 0 vs 1+ OVL = {overlap_results['TCGA_RNA_All']['0_vs_1plus']['ovl']:.3f} "
          f"(HR+ OVL = {overlap_results['TCGA_RNA_HRpos']['0_vs_1plus']['ovl']:.3f}, "
          f"TNBC OVL = {overlap_results['TCGA_RNA_TNBC']['0_vs_1plus']['ovl']:.3f}, "
          f"ESR1-adj OVL = {overlap_results['TCGA_RNA_ESR1_Adjusted']['0_vs_1plus']['ovl']:.3f})")
    print(f"  TCGA RPPA IHC 0 vs 1+ OVL = {overlap_results['TCGA_RPPA_All']['0_vs_1plus']['ovl']:.3f} "
          f"| CPTAC TMT10 MS IHC 0 vs 1+ OVL = {overlap_results['CPTAC_PDC000120_TMT10_MS']['0_vs_1plus']['ovl']:.3f}")
    results["ihc_overlap"] = overlap_results

    # -----------------------------------------------------------------------
    # MODULE 3: mRNA -> Protein Quantitative Calibration (Deming, Passing-Bablok)
    #           + Pre-Analytical Confounder & Negative-Control Audit
    # -----------------------------------------------------------------------
    print("\n[3/7] Running mRNA-to-MS/RPPA Calibration & Pre-Analytical Confounder Audit...")
    # Standardize within each cohort (z-score) for cross-platform slope portability too
    cal_pairs = {}
    pair_specs = [
        ("TCGA_RNA_vs_RPPA_All", tcga["log2_ERBB2"], tcga["RPPA_ERBB2"]),
        ("TCGA_RNA_vs_RPPA_NonAmp", tc_nonamp["log2_ERBB2"], tc_nonamp["RPPA_ERBB2"]),
        ("TCGA_RNA_vs_RPPA_HRpos_NonAmp", tc_nonamp.loc[tc_nonamp["HR_status"] == "HR+", "log2_ERBB2"], tc_nonamp.loc[tc_nonamp["HR_status"] == "HR+", "RPPA_ERBB2"]),
        ("TCGA_RNA_vs_RPPA_TNBC_NonAmp", tc_nonamp.loc[tc_nonamp["HR_status"] == "HR-", "log2_ERBB2"], tc_nonamp.loc[tc_nonamp["HR_status"] == "HR-", "RPPA_ERBB2"]),
        ("PDC000173_TCGA_RNA_vs_iTRAQ_MS_All", tcga["log2_ERBB2"], tcga["MS_ERBB2"]),
        ("PDC000173_TCGA_RNA_vs_iTRAQ_MS_NonAmp", tc_nonamp["log2_ERBB2"], tc_nonamp["MS_ERBB2"]),
        ("PDC000173_TCGA_RPPA_vs_iTRAQ_MS_All", tcga["RPPA_ERBB2"], tcga["MS_ERBB2"]),
        ("PDC000120_CPTAC_RNA_vs_TMT10_MS_All", cptac["RNA_ERBB2"], cptac["MS_ERBB2"]),
        ("PDC000120_CPTAC_RNA_vs_TMT10_MS_NonAmp", cptac.loc[cptac["ERBB2_PROTEOGENOMIC_STATUS"].astype(str).str.lower() == "negative", "RNA_ERBB2"],
         cptac.loc[cptac["ERBB2_PROTEOGENOMIC_STATUS"].astype(str).str.lower() == "negative", "MS_ERBB2"]),
        ("PDC000461_Taiwan_RNA_vs_TMT10_MS_All", taiwan["RNA_ERBB2"], taiwan["MS_ERBB2"]),
        ("PDC000461_Taiwan_RNA_vs_TMT10_MS_NonAmp", taiwan.loc[taiwan["Her2"] == "Negative", "RNA_ERBB2"], taiwan.loc[taiwan["Her2"] == "Negative", "MS_ERBB2"]),
        ("PDC000582_CALGB40601_RNA_vs_TMT16_MS_All", calgb["ERBB2_RNA"], calgb["ERBB2_protein"]),
    ]
    for name, sx, sy in pair_specs:
        dm = deming_regression(sx.values, sy.values)
        pb = passing_bablok(sx.values, sy.values)
        # Standardized (Z-score) Deming slope for dimensionless cross-platform comparison
        m = np.isfinite(sx.values) & np.isfinite(sy.values)
        dm_z = deming_regression(stats.zscore(sx.values[m]), stats.zscore(sy.values[m]), n_boot=300) if m.sum() >= 10 else {}
        cal_pairs[name] = {**dm, **pb, "z_deming_slope": dm_z.get("deming_slope"), "z_deming_ci95": dm_z.get("deming_slope_ci95")}
        print(f"  {name:42s} | n={dm['n']:4d} | r={dm.get('pearson_r')} | rho={dm.get('spearman_rho')} | R2={dm.get('r2')} | Deming={dm.get('deming_slope')} | PB={pb.get('pb_slope')}")

    # Pre-analytical Cold Ischemia Audit in CPTAC (PDC000120, n=105; strict <=30 min prospective collection) + Negative-Control Proteins
    cp_isc = cptac[cptac["ischemia_min"].notna()].copy()
    cp_isc["isc_bin"] = pd.cut(cp_isc["ischemia_min"], bins=[-1, 9, 15, 35], labels=["<10 min", "10-15 min", "16-30 min"])
    ischemia_audit = {
        "n_with_ischemia": int(len(cp_isc)),
        "median_min": round(float(cp_isc["ischemia_min"].median()), 1),
        "iqr_min": [round(float(cp_isc["ischemia_min"].quantile(0.25)), 1), round(float(cp_isc["ischemia_min"].quantile(0.75)), 1)],
        "max_min": round(float(cp_isc["ischemia_min"].max()), 1),
        "by_protein": {},
    }
    for prot, col in [("ERBB2 (Target)", "MS_ERBB2"), ("GAPDH (Housekeeping Ctrl)", "MS_GAPDH"),
                      ("ACTB (Housekeeping Ctrl)", "MS_ACTB"), ("EPCAM (Membrane Ctrl)", "MS_EPCAM"),
                      ("CDH1 (Membrane Ctrl)", "MS_CDH1")]:
        if col not in cp_isc.columns:
            continue
        sub = cp_isc[[col, "ischemia_min", "isc_bin"]].dropna()
        rho_i, p_i = stats.spearmanr(sub["ischemia_min"], sub[col])
        groups = [sub.loc[sub["isc_bin"] == b, col].values for b in ["<10 min", "10-15 min", "16-30 min"]]
        groups_valid = [g for g in groups if len(g) >= 2]
        kw_stat, kw_p = stats.kruskal(*groups_valid) if len(groups_valid) >= 2 else (0.0, 1.0)
        ischemia_audit["by_protein"][prot] = {
            "n": int(len(sub)),
            "spearman_rho_ischemia": round(float(rho_i), 4),
            "spearman_p": float(p_i),
            "kruskal_p": float(kw_p),
            "medians_by_bin": {
                b: {"n": int((sub["isc_bin"] == b).sum()),
                    "median": round(float(sub.loc[sub["isc_bin"] == b, col].median()), 4) if (sub["isc_bin"] == b).sum() > 0 else None,
                    "iqr": [round(float(sub.loc[sub["isc_bin"] == b, col].quantile(0.25)), 4),
                            round(float(sub.loc[sub["isc_bin"] == b, col].quantile(0.75)), 4)] if (sub["isc_bin"] == b).sum() > 0 else None}
                for b in ["<10 min", "10-15 min", "16-30 min"]
            },
        }

    # Tumor Purity Deconvolution Audit (CPTAC ESTIMATE_TUMORPURITY, TCGA Purity Proxy, Korea SMC, METABRIC Cellularity, Sweden Johansson Invasive%)
    purity_audit = {}
    # CPTAC non-amplified
    cp_na = cptac[cptac["ERBB2_PROTEOGENOMIC_STATUS"].astype(str).str.lower() == "negative"].dropna(subset=["MS_ERBB2", "RNA_ERBB2", "purity"])
    purity_audit["CPTAC_NonAmp"] = {
        "n": int(len(cp_na)),
        "rho_purity_vs_MS_ERBB2": round(float(stats.spearmanr(cp_na["purity"], cp_na["MS_ERBB2"])[0]), 4),
        "p_purity_vs_MS_ERBB2": float(stats.spearmanr(cp_na["purity"], cp_na["MS_ERBB2"])[1]),
        "rho_purity_vs_RNA_ERBB2": round(float(stats.spearmanr(cp_na["purity"], cp_na["RNA_ERBB2"])[0]), 4),
        "p_purity_vs_RNA_ERBB2": float(stats.spearmanr(cp_na["purity"], cp_na["RNA_ERBB2"])[1]),
        "ovl_0_vs_1plus_MS_purity_ge50": overlap_stats(
            cptac.loc[(cptac["purity"] >= 0.50) & (cptac["HER2_4tier"] == "IHC_0"), "MS_ERBB2"],
            cptac.loc[(cptac["purity"] >= 0.50) & (cptac["HER2_4tier"] == "IHC_1plus"), "MS_ERBB2"], n_boot=300
        ),
    }
    # TCGA high-purity sensitivity (top 50% & top 30% epithelial purity proxy)
    purity_audit["TCGA_Purity_Strata"] = {
        "ovl_0_vs_1plus_RNA_all": overlap_results["TCGA_RNA_All"]["0_vs_1plus"]["ovl"],
        "ovl_0_vs_1plus_RNA_purity_ge50": overlap_stats(
            tcga.loc[(tcga["purity_proxy_pct"] >= 50) & (tcga["HER2_4tier_gistic_resolved"] == "IHC_0"), "log2_ERBB2"],
            tcga.loc[(tcga["purity_proxy_pct"] >= 50) & (tcga["HER2_4tier_gistic_resolved"] == "IHC_1plus"), "log2_ERBB2"], n_boot=300
        ),
        "ovl_0_vs_1plus_RNA_purity_ge70": overlap_stats(
            tcga.loc[(tcga["purity_proxy_pct"] >= 70) & (tcga["HER2_4tier_gistic_resolved"] == "IHC_0"), "log2_ERBB2"],
            tcga.loc[(tcga["purity_proxy_pct"] >= 70) & (tcga["HER2_4tier_gistic_resolved"] == "IHC_1plus"), "log2_ERBB2"], n_boot=300
        ),
        "ovl_0_vs_1plus_RPPA_purity_ge50": overlap_stats(
            tcga.loc[(tcga["purity_proxy_pct"] >= 50) & (tcga["HER2_4tier_gistic_resolved"] == "IHC_0"), "RPPA_ERBB2"],
            tcga.loc[(tcga["purity_proxy_pct"] >= 50) & (tcga["HER2_4tier_gistic_resolved"] == "IHC_1plus"), "RPPA_ERBB2"], n_boot=300
        ),
    }
    # Korea SMC purity correlation
    kr_na = korea[korea["HER2_clin"] == "Negative"].dropna(subset=["log2_ERBB2", "purity"])
    purity_audit["Korea_SMC_NonAmp"] = {
        "n": int(len(kr_na)),
        "rho_purity_vs_RNA_ERBB2": round(float(stats.spearmanr(kr_na["purity"], kr_na["log2_ERBB2"])[0]), 4),
        "p_purity_vs_RNA_ERBB2": float(stats.spearmanr(kr_na["purity"], kr_na["log2_ERBB2"])[1]),
    }
    # Sweden Johansson MS invasive tumor % correlation
    sw_na = sweden_ms[sweden_ms["HER2"] == "neg"].dropna(subset=["MS_ERBB2", "Invasive_Tumor_Pct"])
    purity_audit["Sweden_Johansson_MS_NonAmp"] = {
        "n": int(len(sw_na)),
        "rho_invasive_pct_vs_MS_ERBB2": round(float(stats.spearmanr(sw_na["Invasive_Tumor_Pct"], sw_na["MS_ERBB2"])[0]), 4),
        "p_invasive_pct_vs_MS_ERBB2": float(stats.spearmanr(sw_na["Invasive_Tumor_Pct"], sw_na["MS_ERBB2"])[1]),
    }
    # METABRIC cellularity strata
    mb_na = metabric[metabric["HER2_STATUS"] == "Negative"].dropna(subset=["RNA_ERBB2", "CELLULARITY"])
    purity_audit["METABRIC_Cellularity_NonAmp"] = {
        c: {"n": int((mb_na["CELLULARITY"] == c).sum()), "median_ERBB2": round(float(mb_na.loc[mb_na["CELLULARITY"] == c, "RNA_ERBB2"].median()), 4)}
        for c in ("Low", "Moderate", "High")
    }
    kw_c = stats.kruskal(*[mb_na.loc[mb_na["CELLULARITY"] == c, "RNA_ERBB2"].values for c in ("Low", "Moderate", "High")])
    purity_audit["METABRIC_Cellularity_NonAmp"]["kruskal_p"] = float(kw_c.pvalue)

    # SCAN-B GSE96058 136 paired technical replicates analytical precision!
    tech_precision = None
    if scanb_reps is not None and scanb_prim is not None:
        rep_m = scanb_reps[["base_id", "RNA_ERBB2"]].merge(
            scanb_prim[["base_id", "RNA_ERBB2"]], on="base_id", suffixes=("_rep", "_orig")
        )
        tech_precision = icc_2_1(rep_m["RNA_ERBB2_orig"].values, rep_m["RNA_ERBB2_rep"].values)
        pb_rep = passing_bablok(rep_m["RNA_ERBB2_orig"].values, rep_m["RNA_ERBB2_rep"].values)
        tech_precision.update(pb_rep)
        # Replicate disagreement across the 10th-percentile non-amplified ultralow threshold
        sb_na_vals = scanb_prim.loc[scanb_prim["her2_clin"] == "Negative", "RNA_ERBB2"].dropna()
        ul_cut_sb = float(np.percentile(sb_na_vals, 10))
        disagree = ((rep_m["RNA_ERBB2_orig"] >= ul_cut_sb) != (rep_m["RNA_ERBB2_rep"] >= ul_cut_sb)).mean()
        tech_precision["ultralow_p10_threshold"] = round(ul_cut_sb, 4)
        tech_precision["technical_reclassification_pct"] = round(float(disagree * 100), 2)
        print(f"  SCAN-B 136 Technical Replicates: ICC(2,1) = {tech_precision['icc_2_1']:.4f}, SD_tech = {tech_precision['sd_tech']:.4f}, "
              f"tech reclass = {tech_precision['technical_reclassification_pct']:.2f}%")

    results["mrna_protein_calibration"] = cal_pairs
    results["preanalytical_audit"] = {
        "cptac_cold_ischemia": ischemia_audit,
        "tumor_purity": purity_audit,
        "scanb_technical_replicates": tech_precision,
    }

    # -----------------------------------------------------------------------
    # MODULE 4: GMM Mixture Modeling, Bayesian Reclassification & Conformal Gray-Zone
    #           + Matched Primary-to-Metastasis Switching (AURORA + MBCProject)
    # -----------------------------------------------------------------------
    print("\n[4/7] Fitting GMM, Bayesian/Conformal Reclassification & Longitudinal Switching...")
    gmm_summary = {}
    for cname, vals in [
        ("TCGA_RNA", tcga["log2_ERBB2"]),
        ("TCGA_RPPA", tcga["RPPA_ERBB2"]),
        ("CPTAC_MS", cptac["MS_ERBB2"]),
        ("Taiwan_MS", taiwan["MS_ERBB2"]),
        ("Sweden_Johansson_MS", sweden_ms["MS_ERBB2"]),
        ("METABRIC_Microarray", metabric["RNA_ERBB2"]),
        ("Korea_SMC_RNA", korea["log2_ERBB2"]),
    ] + ([("SCANB_GSE96058_RNA", scanb_prim["RNA_ERBB2"])] if scanb_prim is not None else []):
        gm = fit_gmm_erbb2(vals)
        gmm_summary[cname] = {k: v for k, v in gm.items() if not k.startswith("_")}

    # Train Bayesian Logistic & Split-Conformal Reclassification Engine on TCGA paired RNA + RPPA
    # Target clinical protein truth in TCGA non-amplified tumors:
    # Protein-Positive Ultralow/Low = RPPA_ERBB2 > 10th percentile of non-amplified RPPA distribution
    # (Anchored to quantitative protein abundance above true-null baseline noise floor!)
    tc_mod = tcga.dropna(subset=["log2_ERBB2", "RPPA_ERBB2", "HER2_4tier_gistic_resolved"]).copy()
    tc_mod_na = tc_mod[tc_mod["HER2_4tier_gistic_resolved"].isin(["IHC_0", "IHC_1plus", "IHC_2plus_ISHneg"])].copy()
    rppa_p10 = float(np.percentile(tc_mod_na["RPPA_ERBB2"], 10))
    rppa_p20 = float(np.percentile(tc_mod_na["RPPA_ERBB2"], 20))
    rppa_p05 = float(np.percentile(tc_mod_na["RPPA_ERBB2"], 5))
    # Also compute quantitative protein threshold anchored at 10th percentile of IHC 1+ (biological HER2-low floor!)
    rppa_ihc1_p10 = float(np.percentile(tc_mod_na.loc[tc_mod_na["HER2_4tier_gistic_resolved"] == "IHC_1plus", "RPPA_ERBB2"], 10))
    rppa_ihc1_p25 = float(np.percentile(tc_mod_na.loc[tc_mod_na["HER2_4tier_gistic_resolved"] == "IHC_1plus", "RPPA_ERBB2"], 25))
    # Use rppa_ihc1_p10 (10th percentile of confirmed IHC 1+ protein abundance) as primary biologically anchored Ultralow/Low cutpoint!
    tc_mod_na["prot_above_ultralow"] = (tc_mod_na["RPPA_ERBB2"] >= rppa_ihc1_p10).astype(int)
    tc_mod_na["rna_z"] = zscore(tc_mod_na["log2_ERBB2"])
    tc_mod_na["hr_bin"] = (tc_mod_na["HR_status"] == "HR+").astype(int)

    # Strictly Out-of-Fold 5-Fold Nested Cross-Conformal Mondrian Prediction (alpha=0.10)
    # AND Strictly Out-of-Fold 5-Fold Probability Predictions for Track A DCA (ZERO train-set leakage!)
    alpha = 0.10
    y_all_na = tc_mod_na["prot_above_ultralow"].values
    X_all_na = tc_mod_na[["rna_z", "hr_bin"]].values
    tier_all_na = tc_mod_na["HER2_4tier_gistic_resolved"].values

    skf_outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261213)
    oof_p_dca = np.zeros(len(tc_mod_na), dtype=float)
    oof_p_ihc_cal = np.zeros(len(tc_mod_na), dtype=float)
    oof_conf_calls = np.empty(len(tc_mod_na), dtype=object)
    oof_covered = np.zeros(len(tc_mod_na), dtype=int)
    q1_folds, q0_folds, qm_folds = [], [], []

    for fold_i, (tr_idx, te_idx) in enumerate(skf_outer.split(X_all_na, y_all_na)):
        # 1. Outer-fold OOF model for DCA (fit strictly on 80% outer train, predict unseen 20% test)
        clf_dca_fold = LogisticRegression(C=1.0, solver="lbfgs")
        clf_dca_fold.fit(X_all_na[tr_idx], y_all_na[tr_idx])
        oof_p_dca[te_idx] = clf_dca_fold.predict_proba(X_all_na[te_idx])[:, 1]

        # OOF calibrated 3-tier IHC empirical posterior (fit strictly on outer train!)
        tr_tier_df = pd.DataFrame({"t": tier_all_na[tr_idx], "y": y_all_na[tr_idx]})
        emp_map_fold = tr_tier_df.groupby("t")["y"].mean().to_dict()
        oof_p_ihc_cal[te_idx] = [emp_map_fold.get(t, float(y_all_na[tr_idx].mean())) for t in tier_all_na[te_idx]]

        # 2. Inner stratified split (65% proper-train / 35% calibration) inside outer-train for Mondrian quantiles
        skf_in = StratifiedKFold(n_splits=3, shuffle=True, random_state=20261213 + fold_i)
        in_tr_rel, in_cal_rel = next(skf_in.split(X_all_na[tr_idx], y_all_na[tr_idx]))
        in_tr_idx, in_cal_idx = tr_idx[in_tr_rel], tr_idx[in_cal_rel]

        clf_in = LogisticRegression(C=1.0, solver="lbfgs")
        clf_in.fit(X_all_na[in_tr_idx], y_all_na[in_tr_idx])
        p_in_cal = clf_in.predict_proba(X_all_na[in_cal_idx])[:, 1]
        y_in_cal = y_all_na[in_cal_idx]

        s1 = 1.0 - p_in_cal[y_in_cal == 1]
        s0 = p_in_cal[y_in_cal == 0]
        q1_f = float(np.quantile(s1, min(math.ceil((len(s1) + 1) * (1.0 - alpha)) / len(s1), 1.0), method="higher"))
        q0_f = float(np.quantile(s0, min(math.ceil((len(s0) + 1) * (1.0 - alpha)) / len(s0), 1.0), method="higher"))
        sm_f = np.where(y_in_cal == 1, 1.0 - p_in_cal, p_in_cal)
        qm_f = float(np.quantile(sm_f, min(math.ceil((len(sm_f) + 1) * (1.0 - alpha)) / len(sm_f), 1.0), method="higher"))
        q1_folds.append(q1_f); q0_folds.append(q0_f); qm_folds.append(qm_f)

        # Evaluate prediction sets and empirical coverage strictly on UNSEEN outer-test fold!
        p_te = clf_in.predict_proba(X_all_na[te_idx])[:, 1]
        y_te = y_all_na[te_idx]
        inc1_te = (1.0 - p_te) <= q1_f
        inc0_te = p_te <= q0_f
        oof_conf_calls[te_idx] = np.where(
            inc1_te & (~inc0_te), "Quant_HER2_Low",
            np.where(inc0_te & (~inc1_te), "Quant_True_Null", "Conformal_Gray_Zone")
        )
        oof_covered[te_idx] = np.where(y_te == 1, inc1_te, inc0_te).astype(int)

    tc_mod_na["p_prot_ultralow"] = oof_p_dca
    tc_mod_na["p_ihc_cal_oof"] = oof_p_ihc_cal
    tc_mod_na["conformal_call"] = oof_conf_calls
    cov_1_oof = float(np.mean(oof_covered[y_all_na == 1]))
    cov_0_oof = float(np.mean(oof_covered[y_all_na == 0]))
    emp_cov = float(np.mean(oof_covered))
    q_hat_1 = float(np.mean(q1_folds))
    q_hat_0 = float(np.mean(q0_folds))
    q_hat = float(np.mean(qm_folds))
    y_cal, p_cal = y_all_na, oof_p_dca
    cov_1_cal, cov_0_cal = cov_1_oof, cov_0_oof

    # Also compute direct quantitative protein-anchored reclassification in TCGA (RPPA), CPTAC (TMT10 MS), and Taiwan (TMT10 MS)!
    def direct_reclass_matrix(df_sub, tier_col, val_col, label):
        sub = df_sub.dropna(subset=[tier_col, val_col]).copy()
        na_sub = sub[sub[tier_col].isin(["IHC_0", "IHC_1plus", "IHC_2plus_ISHneg", "IHC_2plus_UnkISH"])].copy()
        ihc1_vals = na_sub.loc[na_sub[tier_col] == "IHC_1plus", val_col]
        amp_vals = sub.loc[sub[tier_col] == "HER2_Pos", val_col]
        cut_low = float(np.percentile(ihc1_vals, 10)) if len(ihc1_vals) >= 5 else float(np.percentile(na_sub[val_col], 10))
        cut_gray_hi = float(np.percentile(ihc1_vals, 25)) if len(ihc1_vals) >= 5 else float(np.percentile(na_sub[val_col], 25))
        # Exact Youden optimal threshold separating clinical HER2_Pos vs Non-Amplified (bounded >= 90th pct of non-amp!)
        if len(amp_vals) >= 5 and len(na_sub) >= 10:
            y_bin = (sub[tier_col] == "HER2_Pos").astype(int).values
            vals_all = sub[val_col].values
            grid = np.linspace(float(np.percentile(na_sub[val_col], 85)), float(np.percentile(amp_vals, 65)), 200)
            best_j, best_t = -1.0, float(np.percentile(na_sub[val_col], 95))
            for g in grid:
                sens = float((amp_vals >= g).mean())
                spec = float((na_sub[val_col] < g).mean())
                if sens + spec - 1.0 > best_j:
                    best_j, best_t = sens + spec - 1.0, float(g)
            cut_amp = max(best_t, float(np.percentile(na_sub[val_col], 90)))
        else:
            cut_amp = float(np.percentile(sub[val_col], 90))

        def assign_q(v):
            if v >= cut_amp:
                return "Quant_High_AmpLike"
            if v >= cut_gray_hi:
                return "Quant_HER2_Low"
            if v >= cut_low:
                return "Quant_Ultralow_GrayZone"
            return "Quant_True_Null"

        sub["quant_tier"] = sub[val_col].apply(assign_q)
        ct = pd.crosstab(sub[tier_col], sub["quant_tier"])
        mat = {r: {c: int(ct.loc[r, c]) for c in ct.columns} for r in ct.index}
        # Key clinical error metrics
        ihc0 = sub[sub[tier_col] == "IHC_0"]
        ihc1 = sub[sub[tier_col] == "IHC_1plus"]
        ihc2n = sub[sub[tier_col].isin(["IHC_2plus_ISHneg", "IHC_2plus_UnkISH"])]
        fn_ihc0_above_ul = float((ihc0[val_col] >= cut_low).mean() * 100) if len(ihc0) > 0 else None
        fn_ihc0_above_low = float((ihc0[val_col] >= cut_gray_hi).mean() * 100) if len(ihc0) > 0 else None
        fp_ihc1_true_null = float((ihc1[val_col] < cut_low).mean() * 100) if len(ihc1) > 0 else None
        fp_ihc2n_true_null = float((ihc2n[val_col] < cut_low).mean() * 100) if len(ihc2n) > 0 else None
        # HR+ stratified FN IHC 0 rate
        ihc0_hrp = ihc0[ihc0["HR_status"] == "HR+"] if "HR_status" in ihc0 else pd.DataFrame()
        fn_ihc0_hrp = float((ihc0_hrp[val_col] >= cut_low).mean() * 100) if len(ihc0_hrp) > 0 else None
        ihc0_tn = ihc0[ihc0["HR_status"] == "HR-"] if "HR_status" in ihc0 else pd.DataFrame()
        fn_ihc0_tnbc = float((ihc0_tn[val_col] >= cut_low).mean() * 100) if len(ihc0_tn) > 0 else None

        return {
            "cohort": label,
            "n_total": int(len(sub)),
            "cut_ultralow_p10_ihc1": round(cut_low, 4),
            "cut_low_p25_ihc1": round(cut_gray_hi, 4),
            "cut_high_p10_her2pos": round(cut_amp, 4),
            "crosstab": mat,
            "n_ihc0": int(len(ihc0)),
            "fn_ihc0_reclassified_ultralow_or_low_pct": round(fn_ihc0_above_ul, 1) if fn_ihc0_above_ul is not None else None,
            "fn_ihc0_reclassified_frank_low_pct": round(fn_ihc0_above_low, 1) if fn_ihc0_above_low is not None else None,
            "fn_ihc0_hrpos_pct": round(fn_ihc0_hrp, 1) if fn_ihc0_hrp is not None else None,
            "fn_ihc0_tnbc_pct": round(fn_ihc0_tnbc, 1) if fn_ihc0_tnbc is not None else None,
            "n_ihc1": int(len(ihc1)),
            "fp_ihc1_reclassified_true_null_pct": round(fp_ihc1_true_null, 1) if fp_ihc1_true_null is not None else None,
            "n_ihc2_ishneg": int(len(ihc2n)),
            "fp_ihc2n_reclassified_true_null_pct": round(fp_ihc2n_true_null, 1) if fp_ihc2n_true_null is not None else None,
        }

    reclass_tcga_rppa = direct_reclass_matrix(tcga, "HER2_4tier_gistic_resolved", "RPPA_ERBB2", "TCGA_RPPA_Protein")
    reclass_tcga_rna = direct_reclass_matrix(tcga, "HER2_4tier_gistic_resolved", "log2_ERBB2", "TCGA_RNA_seq")
    reclass_cptac_ms = direct_reclass_matrix(cptac, "HER2_4tier", "MS_ERBB2", "CPTAC_PDC000120_TMT10_MS")
    reclass_p173_ms = direct_reclass_matrix(tcga, "HER2_4tier_gistic_resolved", "MS_ERBB2", "CPTAC_TCGA_PDC000173_iTRAQ_MS")
    reclass_taiwan_ms = direct_reclass_matrix(taiwan, "HER2_4tier", "MS_ERBB2", "Taiwan_PDC000461_TMT10_MS")
    reclass_mbc_rna = direct_reclass_matrix(mbc, "BX_HER2_4tier", "log2_ERBB2", "MBCProject_Metastatic_RNA")

    # Conformal summary in TCGA (Mondrian class-conditional)
    conf_ct = pd.crosstab(tc_mod_na["HER2_4tier_gistic_resolved"], tc_mod_na["conformal_call"])
    conformal_summary = {
        "method": "Nested 5-Fold Out-of-Fold Mondrian (Class-Conditional) Cross-Conformal Prediction",
        "alpha": alpha,
        "target_coverage": 0.90,
        "empirical_calibration_coverage": round(emp_cov, 4),
        "empirical_coverage_target_pos": round(cov_1_cal, 4),
        "empirical_coverage_true_null": round(cov_0_cal, 4),
        "q_hat_target_pos": round(q_hat_1, 4),
        "q_hat_true_null": round(q_hat_0, 4),
        "q_hat_marginal": round(q_hat, 4),
        "n_nonamp_evaluated": int(len(tc_mod_na)),
        "gray_zone_overall_pct": round(float((tc_mod_na["conformal_call"] == "Conformal_Gray_Zone").mean() * 100), 1),
        "definite_low_pct": round(float((tc_mod_na["conformal_call"] == "Quant_HER2_Low").mean() * 100), 1),
        "definite_null_pct": round(float((tc_mod_na["conformal_call"] == "Quant_True_Null").mean() * 100), 1),
        "by_ihc_tier": {r: {c: int(conf_ct.loc[r, c]) for c in conf_ct.columns} for r in conf_ct.index},
        "oof_metrics": calibration_audit(y_cal, p_cal),
    }

    print(f"  TCGA RPPA Reclassification: {reclass_tcga_rppa['fn_ihc0_reclassified_ultralow_or_low_pct']}% of IHC 0 >= Ultralow cutpoint "
          f"(HR+: {reclass_tcga_rppa['fn_ihc0_hrpos_pct']}%, TNBC: {reclass_tcga_rppa['fn_ihc0_tnbc_pct']}%); "
          f"{reclass_tcga_rppa['fp_ihc1_reclassified_true_null_pct']}% of IHC 1+ in True-Null")
    print(f"  CPTAC TMT10 MS Reclassification: {reclass_cptac_ms['fn_ihc0_reclassified_ultralow_or_low_pct']}% of IHC 0 >= Ultralow cutpoint "
          f"(n_ihc0={reclass_cptac_ms['n_ihc0']})")
    print(f"  Conformal Prediction (alpha=0.10): empirical coverage={emp_cov:.3f}, gray-zone={conformal_summary['gray_zone_overall_pct']}%")

    # Matched Primary-to-Metastasis Longitudinal Switching (AURORA RNA-seq + MBCProject Paired IHC)
    au_rna = aurora.dropna(subset=["RNAZ_ERBB2"]).copy()
    au_prim = au_rna[au_rna["SAMPLE_TYPE"] == "Primary"].groupby("PATIENT_ID")["RNAZ_ERBB2"].mean()
    au_met = au_rna[au_rna["SAMPLE_TYPE"] == "Metastatic"].groupby("PATIENT_ID")["RNAZ_ERBB2"].mean()
    paired_pids = sorted(set(au_prim.index) & set(au_met.index))
    au_pairs = pd.DataFrame({
        "PATIENT_ID": paired_pids,
        "prim_erbb2": [au_prim[pid] for pid in paired_pids],
        "met_erbb2": [au_met[pid] for pid in paired_pids],
    })
    au_pat = aurora.drop_duplicates("PATIENT_ID").set_index("PATIENT_ID")
    au_pairs["HR_status"] = au_pairs["PATIENT_ID"].map(au_pat["HR_status"])
    au_pairs["PRIM_HER2_INTERP"] = au_pairs["PATIENT_ID"].map(au_pat["PRIM_HER2_INTERPRETATION"])
    au_pairs["delta"] = au_pairs["met_erbb2"] - au_pairs["prim_erbb2"]
    # Classify non-amplified AURORA pairs across quantitative lower-quartile null boundary
    au_na_pairs = au_pairs[au_pairs["PRIM_HER2_INTERP"] != "Positive"].copy()
    au_cut = float(np.percentile(au_na_pairs["prim_erbb2"], 25))
    au_na_pairs["prim_low"] = au_na_pairs["prim_erbb2"] >= au_cut
    au_na_pairs["met_low"] = au_na_pairs["met_erbb2"] >= au_cut
    au_switch_rate = float((au_na_pairs["prim_low"] != au_na_pairs["met_low"]).mean() * 100)
    au_shift_ge05 = float((au_na_pairs["delta"].abs() >= 0.5).mean() * 100)
    w_au, p_au = stats.wilcoxon(au_pairs["prim_erbb2"], au_pairs["met_erbb2"])
    rho_au, p_rho_au = stats.spearmanr(au_pairs["prim_erbb2"], au_pairs["met_erbb2"])

    # Organ-specific ERBB2 shift in AURORA (patient-metastasis pairs)
    au_met_org = au_rna[au_rna["SAMPLE_TYPE"] == "Metastatic"].copy()
    au_met_org["prim_erbb2"] = au_met_org["PATIENT_ID"].map(au_prim)
    au_met_org = au_met_org.dropna(subset=["prim_erbb2", "RNAZ_ERBB2"])
    au_met_org["delta"] = au_met_org["RNAZ_ERBB2"] - au_met_org["prim_erbb2"]
    organ_shifts = {}
    for org, grp in au_met_org.groupby("METASTATIC_SITE"):
        if len(grp) >= 4:
            organ_shifts[str(org)] = {
                "n_mets": int(len(grp)),
                "median_delta_z": round(float(grp["delta"].median()), 3),
                "iqr_delta_z": [round(float(grp["delta"].quantile(0.25)), 3), round(float(grp["delta"].quantile(0.75)), 3)],
            }

    # MBCProject paired Primary DX_HER2IHC vs Metastatic BX_HER2IHC clinical IHC switching!
    mbc_pair = mbc.dropna(subset=["DX_IHC_int", "BX_IHC_int"]).drop_duplicates("PATIENT_ID").copy()
    mbc_pair_na = mbc_pair[(mbc_pair["DX_IHC_int"] != "3+") & (mbc_pair["BX_IHC_int"] != "3+")].copy()
    mbc_pair_na["dx_cat"] = np.where(mbc_pair_na["DX_IHC_int"] == "0", "HER2_0", "HER2_Low")
    mbc_pair_na["bx_cat"] = np.where(mbc_pair_na["BX_IHC_int"] == "0", "HER2_0", "HER2_Low")
    mbc_switch_n = int((mbc_pair_na["dx_cat"] != mbc_pair_na["bx_cat"]).sum())
    mbc_switch_pct = round(float(mbc_switch_n / max(len(mbc_pair_na), 1) * 100), 1)
    mbc_0_to_low = int(((mbc_pair_na["dx_cat"] == "HER2_0") & (mbc_pair_na["bx_cat"] == "HER2_Low")).sum())
    mbc_low_to_0 = int(((mbc_pair_na["dx_cat"] == "HER2_Low") & (mbc_pair_na["bx_cat"] == "HER2_0")).sum())

    longitudinal_switching = {
        "AURORA_paired_RNA": {
            "n_paired_patients_all": int(len(au_pairs)),
            "n_paired_nonamp_patients": int(len(au_na_pairs)),
            "paired_spearman_rho": round(float(rho_au), 4),
            "paired_spearman_p": float(p_rho_au),
            "wilcoxon_p": float(p_au),
            "median_delta_z": round(float(au_pairs["delta"].median()), 4),
            "quant_tier_switch_pct": round(au_switch_rate, 1),
            "substantial_shift_abs_ge_0_5sd_pct": round(au_shift_ge05, 1),
            "by_metastatic_site": organ_shifts,
        },
        "MBCProject_paired_IHC": {
            "n_paired_all": int(len(mbc_pair)),
            "n_paired_nonamp": int(len(mbc_pair_na)),
            "n_discordant_0_vs_low": mbc_switch_n,
            "discordance_pct": mbc_switch_pct,
            "gain_0_to_low_n": mbc_0_to_low,
            "loss_low_to_0_n": mbc_low_to_0,
        },
    }
    print(f"  AURORA Paired Primary-Metastasis (n={len(au_pairs)} pts): rho={rho_au:.3f}, "
          f"tier switch={au_switch_rate:.1f}%, |delta|>=0.5 SD={au_shift_ge05:.1f}%")
    print(f"  MBCProject Paired DX->BX IHC (n={len(mbc_pair_na)} non-amp pts): "
          f"{mbc_switch_n}/{len(mbc_pair_na)} ({mbc_switch_pct}%) switched HER2-0 <-> HER2-low "
          f"(0->low: {mbc_0_to_low}, low->0: {mbc_low_to_0})")

    results["gmm_mixtures"] = gmm_summary
    results["reclassification"] = {
        "TCGA_RPPA": reclass_tcga_rppa,
        "TCGA_RNA": reclass_tcga_rna,
        "CPTAC_TMT10_MS": reclass_cptac_ms,
        "PDC000173_iTRAQ_MS": reclass_p173_ms,
        "Taiwan_TMT10_MS": reclass_taiwan_ms,
        "MBCProject_Metastatic_RNA": reclass_mbc_rna,
        "TCGA_Conformal_GrayZone": conformal_summary,
    }
    results["longitudinal_switching"] = longitudinal_switching

    # -----------------------------------------------------------------------
    # MODULE 5: East-West Cross-Continental Threshold Portability & 24-Spec Multiverse
    # -----------------------------------------------------------------------
    print("\n[5/7] Evaluating East-West Portability & 24-Specification Multiverse Sensitivity...")
    # Train standardized mRNA->Protein classifier in US (TCGA + CPTAC pooled, z-scored within cohort)
    # Target: Protein above 10th percentile of non-amplified protein (Ultralow/Low vs True-Null)
    # AND Protein above HER2-amplified cutpoint (HER2+ vs Non-Amp)
    # Test directly WITHOUT refitting in East Asia Taiwan (PDC000461), US CPTAC, US PDC000173, US CALGB40601, Korea SMC!
    def build_std_frame(df_in, rna_col, prot_col, nonamp_mask, hr_col="HR_status"):
        sub = df_in.dropna(subset=[rna_col, prot_col]).copy()
        sub["is_nonamp"] = nonamp_mask.loc[sub.index].astype(bool)
        na_rna = sub.loc[sub["is_nonamp"], rna_col]
        na_prot = sub.loc[sub["is_nonamp"], prot_col]
        sub["rna_z_na"] = (sub[rna_col] - na_rna.mean()) / max(na_rna.std(ddof=1), 1e-6)
        sub["prot_z_na"] = (sub[prot_col] - na_prot.mean()) / max(na_prot.std(ddof=1), 1e-6)
        sub["hr_bin"] = (sub[hr_col] == "HR+").astype(int)
        # Binary target inside non-amplified: above 20th percentile of non-amplified quantitative protein
        p20 = float(np.percentile(na_prot, 20))
        sub["y_prot_ultralow"] = (sub[prot_col] >= p20).astype(int)
        # Binary target overall: HER2 amplified/high protein (prot_z_na >= 2.0)
        sub["y_prot_high"] = (~sub["is_nonamp"]).astype(int)
        return sub

    # Strictly verified non-amplified mask for TCGA & PDC000173 (excludes None/Unknown, IHC_HER2==Positive, GISTIC==2!)
    tcga_strict_nonamp = (
        tcga["HER2_4tier_gistic_resolved"].isin(["IHC_0", "IHC_1plus", "IHC_2plus_ISHneg"])
        & (tcga.get("IHC_HER2", pd.Series("", index=tcga.index)).astype(str).str.upper() != "POSITIVE")
        & (tcga["GISTIC_ERBB2"].fillna(0) < 2)
    )
    tc_std = build_std_frame(tcga, "log2_ERBB2", "RPPA_ERBB2", tcga_strict_nonamp)
    cp_std = build_std_frame(cptac, "RNA_ERBB2", "MS_ERBB2", cptac["ERBB2_PROTEOGENOMIC_STATUS"].astype(str).str.lower() == "negative")
    tw_std = build_std_frame(taiwan, "RNA_ERBB2", "MS_ERBB2", taiwan["Her2"] == "Negative")
    p173_std = build_std_frame(tcga, "log2_ERBB2", "MS_ERBB2", tcga_strict_nonamp)

    tc_tr_na = tc_std[tc_std["is_nonamp"]].copy()
    p173_na = p173_std[p173_std["is_nonamp"]].copy()
    cp_na = cp_std[cp_std["is_nonamp"]].copy()
    tw_na = tw_std[tw_std["is_nonamp"]].copy()

    # 1. Internal US TCGA RPPA evaluated strictly via 5-fold stratified OOF CV (ZERO in-sample optimism!)
    skf_ew = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261213)
    pr_tcga_oof = np.zeros(len(tc_tr_na), dtype=float)
    pred_z_oof = np.zeros(len(tc_tr_na), dtype=float)
    X_tc_ew = tc_tr_na[["rna_z_na", "hr_bin"]].values
    y_tc_ew = tc_tr_na["y_prot_ultralow"].values
    for tr_i, te_i in skf_ew.split(X_tc_ew, y_tc_ew):
        m_f = LogisticRegression(C=1.0, solver="lbfgs").fit(X_tc_ew[tr_i], y_tc_ew[tr_i])
        pr_tcga_oof[te_i] = m_f.predict_proba(X_tc_ew[te_i])[:, 1]
        sl_f, int_f = np.polyfit(tc_tr_na["rna_z_na"].values[tr_i], tc_tr_na["prot_z_na"].values[tr_i], 1)
        pred_z_oof[te_i] = sl_f * tc_tr_na["rna_z_na"].values[te_i] + int_f
    ca_tcga_oof = calibration_audit(y_tc_ew, pr_tcga_oof, n_bins=5)
    ca_tcga_oof["validation_type"] = "Internal 5-Fold OOF CV"
    ca_tcga_oof["transfer_rmse_sd"] = round(float(np.sqrt(np.mean((tc_tr_na["prot_z_na"].values - pred_z_oof) ** 2))), 4)
    ca_tcga_oof["transfer_spearman_rho"] = round(float(stats.spearmanr(tc_tr_na["rna_z_na"], tc_tr_na["prot_z_na"])[0]), 4)

    # 2. Held-Out Cross-Platform US CPTAC-TCGA iTRAQ4 MS (strictly holding out ALL overlapping PDC000173 patient IDs!)
    p173_pids = set(p173_na["PATIENT_ID"])
    tc_tr_excl_p173 = tc_tr_na[~tc_tr_na["PATIENT_ID"].isin(p173_pids)]
    mod_ew_heldout = LogisticRegression(C=1.0, solver="lbfgs").fit(
        tc_tr_excl_p173[["rna_z_na", "hr_bin"]], tc_tr_excl_p173["y_prot_ultralow"]
    )
    pr_p173 = mod_ew_heldout.predict_proba(p173_na[["rna_z_na", "hr_bin"]])[:, 1]
    ca_p173 = calibration_audit(p173_na["y_prot_ultralow"].values, pr_p173, n_bins=5)
    ca_p173["validation_type"] = "Held-Out Patient-Disjoint Cross-Platform iTRAQ4 MS"
    ca_p173["n_tcga_train_disjoint"] = int(len(tc_tr_excl_p173))
    sl_h, int_h = np.polyfit(tc_tr_excl_p173["rna_z_na"], tc_tr_excl_p173["prot_z_na"], 1)
    ca_p173["transfer_rmse_sd"] = round(float(np.sqrt(np.mean((p173_na["prot_z_na"] - (sl_h * p173_na["rna_z_na"] + int_h)) ** 2))), 4)
    ca_p173["transfer_spearman_rho"] = round(float(stats.spearmanr(p173_na["rna_z_na"], p173_na["prot_z_na"])[0]), 4)

    # 3. Truly External Patient-Disjoint Cohorts (US CPTAC Prospective TMT10 MS & East Asia Taiwan TMT10 MS)
    mod_ew = LogisticRegression(C=1.0, solver="lbfgs").fit(tc_tr_na[["rna_z_na", "hr_bin"]], tc_tr_na["y_prot_ultralow"])
    sl_tr, int_tr = np.polyfit(tc_tr_na["rna_z_na"], tc_tr_na["prot_z_na"], 1)

    east_west_portability = {
        "US_TCGA_Internal_RPPA": ca_tcga_oof,
        "US_CPTAC_TCGA_PDC000173_iTRAQ_MS": ca_p173,
    }
    for lbl, vtype, test_df in [
        ("US_CPTAC_PDC000120_TMT10_MS", "External Patient-Disjoint TMT10 MS (US)", cp_na),
        ("EastAsia_Taiwan_PDC000461_TMT10_MS", "External Patient-Disjoint TMT10 MS (East Asia)", tw_na),
    ]:
        pr = mod_ew.predict_proba(test_df[["rna_z_na", "hr_bin"]])[:, 1]
        ca = calibration_audit(test_df["y_prot_ultralow"].values, pr, n_bins=5)
        ca["validation_type"] = vtype
        pred_z = sl_tr * test_df["rna_z_na"] + int_tr
        ca["transfer_rmse_sd"] = round(float(np.sqrt(np.mean((test_df["prot_z_na"] - pred_z) ** 2))), 4)
        ca["transfer_spearman_rho"] = round(float(stats.spearmanr(test_df["rna_z_na"], test_df["prot_z_na"])[0]), 4)
        east_west_portability[lbl] = ca
    for lbl, ca in east_west_portability.items():
        print(f"  Portability [{lbl:36s}]: n={ca['n']:3d}, AUROC={ca['auroc']}, Brier={ca['brier']}, ECE={ca['ece']}, Slope={ca['cal_slope']}, CITL={ca['citl']}")

    # Cross-continental non-amplified HR+ vs TNBC standardized shift (Forest plot data!)
    forest_hr_effect = []
    for lbl, region, plat, df_c, mask_na, col in [
        ("SCAN-B Sweden (RNA-seq)", "Europe", "RNA-seq", scanb_prim if scanb_prim is not None else tcga.iloc[0:0],
         (scanb_prim["her2_clin"] == "Negative") if scanb_prim is not None else pd.Series(dtype=bool), "RNA_ERBB2"),
        ("METABRIC UK/Canada (Microarray)", "Europe/NA", "Microarray", metabric, metabric["HER2_STATUS"] == "Negative", "RNA_ERBB2"),
        ("TCGA-BRCA US (RNA-seq)", "North America", "RNA-seq", tcga, tcga["HER2_4tier_gistic_resolved"].isin(["IHC_0", "IHC_1plus", "IHC_2plus_ISHneg"]), "log2_ERBB2"),
        ("TCGA-BRCA US (RPPA Protein)", "North America", "RPPA", tcga, tcga["HER2_4tier_gistic_resolved"].isin(["IHC_0", "IHC_1plus", "IHC_2plus_ISHneg"]), "RPPA_ERBB2"),
        ("CPTAC US PDC000120 (TMT10 MS)", "North America", "TMT10 MS", cptac, cptac["ERBB2_PROTEOGENOMIC_STATUS"].astype(str).str.lower() == "negative", "MS_ERBB2"),
        ("CPTAC-TCGA US PDC000173 (iTRAQ MS)", "North America", "iTRAQ MS", tcga, tcga["HER2_4tier_gistic_resolved"].isin(["IHC_0", "IHC_1plus", "IHC_2plus_ISHneg"]), "MS_ERBB2"),
        ("Korea SMC (RNA-seq TPM)", "East Asia", "RNA-seq", korea, korea["HER2_clin"] == "Negative", "log2_ERBB2"),
        ("Taiwan TSGH PDC000461 (RNA-seq)", "East Asia", "RNA-seq", taiwan, taiwan["Her2"] == "Negative", "RNA_ERBB2"),
        ("Taiwan TSGH PDC000461 (TMT10 MS)", "East Asia", "TMT10 MS", taiwan, taiwan["Her2"] == "Negative", "MS_ERBB2"),
        ("Sweden Johansson (TMT10 MS)", "Europe", "TMT10 MS", sweden_ms, sweden_ms["HER2"] == "neg", "MS_ERBB2"),
    ]:
        if len(df_c) == 0:
            continue
        sub = df_c[mask_na].dropna(subset=[col])
        x_tn = sub.loc[sub["HR_status"] == "HR-", col].values
        x_hr = sub.loc[sub["HR_status"] == "HR+", col].values
        if len(x_tn) >= 5 and len(x_hr) >= 5:
            sp = math.sqrt(((len(x_tn) - 1) * np.var(x_tn, ddof=1) + (len(x_hr) - 1) * np.var(x_hr, ddof=1)) / (len(x_tn) + len(x_hr) - 2))
            d_val = (np.mean(x_hr) - np.mean(x_tn)) / max(sp, 1e-6)
            se_d = math.sqrt((len(x_hr) + len(x_tn)) / (len(x_hr) * len(x_tn)) + d_val ** 2 / (2 * (len(x_hr) + len(x_tn))))
            forest_hr_effect.append({
                "cohort": lbl, "region": region, "platform": plat,
                "n_hrpos": int(len(x_hr)), "n_tnbc": int(len(x_tn)),
                "cohens_d_hr_vs_tnbc": round(float(d_val), 3),
                "ci95": [round(float(d_val - 1.96 * se_d), 3), round(float(d_val + 1.96 * se_d), 3)],
                "p_mwu": float(stats.mannwhitneyu(x_hr, x_tn).pvalue),
            })

    # 24-Specification Multiverse Sensitivity Analysis (4 normalizations x 3 purity strata x 2 ultralow cutpoints) on TCGA
    tc_mv = tcga[tcga["HER2_4tier_gistic_resolved"].isin(["IHC_0", "IHC_1plus", "IHC_2plus_ISHneg"])].dropna(
        subset=["log2_ERBB2", "erbb2_hk_norm", "purity_proxy_pct"]).copy()
    tc_mv["norm_log2"] = tc_mv["log2_ERBB2"]
    tc_mv["norm_rank"] = rank_pct(tc_mv["log2_ERBB2"])
    tc_mv["norm_z"] = zscore(tc_mv["log2_ERBB2"])
    tc_mv["norm_hk"] = tc_mv["erbb2_hk_norm"]

    multiverse_rows = []
    for norm_name, col in [("Log2_RSEM", "norm_log2"), ("Rank_Quantile", "norm_rank"),
                           ("Cohort_Zscore", "norm_z"), ("Housekeeping_Norm", "norm_hk")]:
        for pur_name, pur_min in [("All_Purity", 0), ("Purity_ge30", 30), ("Purity_ge50", 50)]:
            sub = tc_mv[tc_mv["purity_proxy_pct"] >= pur_min]
            ov = overlap_stats(sub.loc[sub["HER2_4tier_gistic_resolved"] == "IHC_0", col],
                               sub.loc[sub["HER2_4tier_gistic_resolved"] == "IHC_1plus", col], n_boot=100)
            ihc1_v = sub.loc[sub["HER2_4tier_gistic_resolved"] == "IHC_1plus", col]
            ihc0_v = sub.loc[sub["HER2_4tier_gistic_resolved"] == "IHC_0", col]
            for cut_name, q_pct in [("P05_Ultralow", 5), ("P10_Ultralow", 10)]:
                cut = float(np.percentile(ihc1_v, q_pct))
                fn_rate = float((ihc0_v >= cut).mean() * 100)
                fp_rate = float((ihc1_v < cut).mean() * 100)
                multiverse_rows.append({
                    "normalization": norm_name,
                    "purity_stratum": pur_name,
                    "cutpoint_def": cut_name,
                    "n_nonamp": int(len(sub)),
                    "n_ihc0": int(len(ihc0_v)),
                    "ovl_0_vs_1plus": ov["ovl"],
                    "fn_ihc0_reclass_pct": round(fn_rate, 1),
                    "fp_ihc1_null_pct": round(fp_rate, 1),
                })
    mv_df = pd.DataFrame(multiverse_rows)
    multiverse_summary = {
        "n_specifications": len(multiverse_rows),
        "ovl_median": round(float(mv_df["ovl_0_vs_1plus"].median()), 4),
        "ovl_range": [round(float(mv_df["ovl_0_vs_1plus"].min()), 4), round(float(mv_df["ovl_0_vs_1plus"].max()), 4)],
        "fn_ihc0_reclass_median_pct": round(float(mv_df["fn_ihc0_reclass_pct"].median()), 1),
        "fn_ihc0_reclass_iqr_pct": [round(float(mv_df["fn_ihc0_reclass_pct"].quantile(0.25)), 1),
                                    round(float(mv_df["fn_ihc0_reclass_pct"].quantile(0.75)), 1)],
        "fn_ihc0_reclass_range_pct": [round(float(mv_df["fn_ihc0_reclass_pct"].min()), 1),
                                      round(float(mv_df["fn_ihc0_reclass_pct"].max()), 1)],
        "specifications": multiverse_rows,
    }
    print(f"  24-Spec Multiverse: OVL median={multiverse_summary['ovl_median']:.3f} (range {multiverse_summary['ovl_range']}), "
          f"IHC 0 FN reclass median={multiverse_summary['fn_ihc0_reclass_median_pct']}% (range {multiverse_summary['fn_ihc0_reclass_range_pct']}%)")

    results["east_west_portability"] = east_west_portability
    results["forest_hr_effect"] = forest_hr_effect
    results["multiverse_24spec"] = multiverse_summary

    # -----------------------------------------------------------------------
    # MODULE 6: Track A Clinical Utility — Non-ADC Baseline Prognosis (SCAN-B + METABRIC)
    #           & Decision Curve Analysis (DCA) for Quantitative Reflex Calibration
    # -----------------------------------------------------------------------
    print("\n[6/7] Running Track A Non-ADC Prognostic Calibration & Decision Curve Analysis...")
    track_a = {}

    # 6a. Decision Curve Analysis on TCGA (RNA/HR quantitative calibration vs Standard IHC 1+/2+ only vs Treat-All)
    # Gold standard outcome: Quantitative RPPA HER2 Protein >= Ultralow threshold (rppa_ihc1_p10)
    # Clinical comparator: Standard IHC-based eligibility (IHC 1+ or 2+/ISH- treated; IHC 0 excluded)
    # Strictly Out-of-Fold 5-Fold Predictions for Track A DCA (ZERO train-set leakage!)
    y_dca = tc_mod_na["prot_above_ultralow"].values
    p_quant = tc_mod_na["p_prot_ultralow"].values  # 5-fold OOF predictions!
    p_ihc_cal = tc_mod_na["p_ihc_cal_oof"].values  # 5-fold OOF calibrated 3-tier IHC!
    y_null = 1 - y_dca
    p_null_quant = 1.0 - p_quant
    p_null_ihc_binary = (tc_mod_na["HER2_4tier_gistic_resolved"] == "IHC_0").astype(float).values
    p_null_ihc_cal = 1.0 - p_ihc_cal
    dca_pts = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    dca_table = compute_dca(y_null, {
        "quant_erbb2_model": p_null_quant,
        "ihc0_binary_rule": p_null_ihc_binary,
        "ihc_calibrated": p_null_ihc_cal,
    }, dca_pts)
    beats_both_pts = [r["pt"] for r in dca_table if r["nb_quant_erbb2_model"] > max(r["nb_treat_all"], 0.0)]
    track_a["dca_futile_tdxd_avoidance"] = {
        "evaluation": "5-Fold Stratified Out-of-Fold CV (Zero Train Leakage)",
        "n_nonamp": int(len(y_null)),
        "true_null_prevalence_pct": round(float(y_null.mean() * 100), 1),
        "auroc_quant_erbb2_for_truenull": round(float(roc_auc_score(y_null, p_null_quant)), 4),
        "auroc_ihc0_binary_for_truenull": round(float(roc_auc_score(y_null, p_null_ihc_binary)), 4),
        "thresholds_beating_both_defaults": beats_both_pts,
    }
    row_20 = [r for r in dca_table if r["pt"] == 0.20][0]
    print(f"  DCA True-Null Detection: Quant ERBB2 AUROC={track_a['dca_futile_tdxd_avoidance']['auroc_quant_erbb2_for_truenull']:.3f} "
          f"vs IHC 0 Binary AUROC={track_a['dca_futile_tdxd_avoidance']['auroc_ihc0_binary_for_truenull']:.3f}; "
          f"At pt=20%: NB_quant={row_20['nb_quant_erbb2_model']:.4f} vs NB_IHC0={row_20['nb_ihc0_binary_rule']:.4f}")

    # 6b. METABRIC 20-year Non-ADC Baseline Prognosis (Quant HER2-Low vs Quant True-Null, HR-stratified & adjusted!)
    mb_cox = metabric[metabric["HER2_STATUS"] == "Negative"].dropna(subset=["RNA_ERBB2", "os_months", "os_event", "age"]).copy()
    mb_cox = mb_cox[mb_cox["os_months"] > 0]
    mb_cut = float(np.percentile(mb_cox["RNA_ERBB2"], 20))
    mb_cox["quant_her2_low"] = (mb_cox["RNA_ERBB2"] >= mb_cut).astype(int)
    mb_cox["hr_pos"] = (mb_cox["HR_status"] == "HR+").astype(int)
    mb_cox["erbb2_z"] = zscore(mb_cox["RNA_ERBB2"])

    cph_mb_unadj = CoxPHFitter().fit(mb_cox[["os_months", "os_event", "quant_her2_low"]], "os_months", "os_event")
    cph_mb_adj = CoxPHFitter().fit(mb_cox[["os_months", "os_event", "quant_her2_low", "hr_pos", "age"]], "os_months", "os_event")
    mb_hrp = mb_cox[mb_cox["hr_pos"] == 1]
    cph_mb_hrp = CoxPHFitter().fit(mb_hrp[["os_months", "os_event", "quant_her2_low", "age"]], "os_months", "os_event")
    mb_tn = mb_cox[mb_cox["hr_pos"] == 0]
    cph_mb_tn = CoxPHFitter().fit(mb_tn[["os_months", "os_event", "quant_her2_low", "age"]], "os_months", "os_event")

    def extract_cox(cph, var):
        s = cph.summary.loc[var]
        return {
            "hr": round(float(s["exp(coef)"]), 3),
            "ci95": [round(float(s["exp(coef) lower 95%"]), 3), round(float(s["exp(coef) upper 95%"]), 3)],
            "p": float(s["p"]),
            "c_index": round(float(cph.concordance_index_), 4),
        }

    track_a["METABRIC_NonADC_OS"] = {
        "n_nonamp": int(len(mb_cox)),
        "events": int(mb_cox["os_event"].sum()),
        "unadjusted_quant_low_vs_null": extract_cox(cph_mb_unadj, "quant_her2_low"),
        "adjusted_hr_age_quant_low_vs_null": extract_cox(cph_mb_adj, "quant_her2_low"),
        "within_hrpos_age_adj": extract_cox(cph_mb_hrp, "quant_her2_low"),
        "within_tnbc_age_adj": extract_cox(cph_mb_tn, "quant_her2_low"),
    }
    print(f"  METABRIC Non-ADC OS (n={len(mb_cox)}, events={int(mb_cox['os_event'].sum())}): "
          f"Unadj HR={track_a['METABRIC_NonADC_OS']['unadjusted_quant_low_vs_null']['hr']} (P={track_a['METABRIC_NonADC_OS']['unadjusted_quant_low_vs_null']['p']:.3g}) -> "
          f"HR/Age-Adj HR={track_a['METABRIC_NonADC_OS']['adjusted_hr_age_quant_low_vs_null']['hr']} (P={track_a['METABRIC_NonADC_OS']['adjusted_hr_age_quant_low_vs_null']['p']:.3g})")

    # 6c. SCAN-B GSE96058 Non-ADC Baseline OS (if loaded!)
    if scanb_prim is not None:
        sb_cox = scanb_prim[scanb_prim["her2_clin"] == "Negative"].dropna(subset=["RNA_ERBB2", "os_months", "os_event", "age"]).copy()
        sb_cox = sb_cox[(sb_cox["os_months"] > 0) & (sb_cox["HR_status"] != "Unknown")]
        sb_cut = float(np.percentile(sb_cox["RNA_ERBB2"], 20))
        sb_cox["quant_her2_low"] = (sb_cox["RNA_ERBB2"] >= sb_cut).astype(int)
        sb_cox["hr_pos"] = (sb_cox["HR_status"] == "HR+").astype(int)
        cph_sb_u = CoxPHFitter().fit(sb_cox[["os_months", "os_event", "quant_her2_low"]], "os_months", "os_event")
        cph_sb_a = CoxPHFitter().fit(sb_cox[["os_months", "os_event", "quant_her2_low", "hr_pos", "age"]], "os_months", "os_event")
        sb_hrp = sb_cox[sb_cox["hr_pos"] == 1]
        cph_sb_hrp = CoxPHFitter().fit(sb_hrp[["os_months", "os_event", "quant_her2_low", "age"]], "os_months", "os_event")
        sb_tn = sb_cox[sb_cox["hr_pos"] == 0]
        cph_sb_tn = CoxPHFitter().fit(sb_tn[["os_months", "os_event", "quant_her2_low", "age"]], "os_months", "os_event")
        track_a["SCANB_GSE96058_NonADC_OS"] = {
            "n_nonamp": int(len(sb_cox)),
            "events": int(sb_cox["os_event"].sum()),
            "unadjusted_quant_low_vs_null": extract_cox(cph_sb_u, "quant_her2_low"),
            "adjusted_hr_age_quant_low_vs_null": extract_cox(cph_sb_a, "quant_her2_low"),
            "within_hrpos_age_adj": extract_cox(cph_sb_hrp, "quant_her2_low"),
            "within_tnbc_age_adj": extract_cox(cph_sb_tn, "quant_her2_low"),
        }
        print(f"  SCAN-B Non-ADC OS (n={len(sb_cox)}, events={int(sb_cox['os_event'].sum())}): "
              f"Unadj HR={track_a['SCANB_GSE96058_NonADC_OS']['unadjusted_quant_low_vs_null']['hr']} -> "
              f"HR/Age-Adj HR={track_a['SCANB_GSE96058_NonADC_OS']['adjusted_hr_age_quant_low_vs_null']['hr']} "
              f"(P={track_a['SCANB_GSE96058_NonADC_OS']['adjusted_hr_age_quant_low_vs_null']['p']:.3g})")

    results["track_a_clinical_utility"] = track_a

    # -----------------------------------------------------------------------
    # MODULE 7: Track B Orthogonal DNA-Level Calibration & Real-World T-DXd Survival
    #           (brca_msk_erbb2_2026, N=272 — SOLE MSK Cohort, Strict Modality Boundary!)
    # -----------------------------------------------------------------------
    print("\n[7/7] Running Track B DNA-Level ERBB2 Copy-Number Calibration & T-DXd Survival (brca_msk_erbb2_2026)...")
    msk_os = msk.dropna(subset=["os_months", "os_event"]).copy()
    msk_os = msk_os[msk_os["os_months"] > 0]
    msk_seg_sub = msk_os.dropna(subset=["ERBB2_seg_log2"]).copy()

    # Define biologically interpretable DNA ERBB2 locus copy-number calibration tiers:
    # 1. Hemizygous Loss / Low-Copy (seg.mean < -0.10)
    # 2. Diploid Neutral (-0.10 <= seg.mean <= 0.15)
    # 3. Sub-Amplified Gain / Low-Level Gain (seg.mean > 0.15 and GISTIC != 2)
    # 4. Occult DNA Amplified (GISTIC == 2)
    def dna_tier(row):
        if row["GISTIC_ERBB2"] == 2:
            return "Occult_DNA_Amp"
        if row["ERBB2_seg_log2"] > 0.15:
            return "SubAmp_LowGain"
        if row["ERBB2_seg_log2"] < -0.10:
            return "LowCopy_Loss"
        return "Diploid_Neutral"

    msk_seg_sub["dna_erbb2_tier"] = msk_seg_sub.apply(dna_tier, axis=1)
    tier_counts = {k: int(v) for k, v in Counter(msk_seg_sub["dna_erbb2_tier"]).items()}

    # Continuous DNA ERBB2 seg.mean & binary Low-Copy Loss vs Retained/Gain (>= -0.10) Cox & 36-mo RMST!
    msk_seg_sub["is_loss"] = (msk_seg_sub["ERBB2_seg_log2"] < -0.10).astype(int)
    msk_seg_sub["is_gain_or_amp"] = ((msk_seg_sub["ERBB2_seg_log2"] > 0.15) | (msk_seg_sub["GISTIC_ERBB2"] == 2)).astype(int)
    msk_seg_sub["is_stage4"] = (msk_seg_sub["STAGE_HIGHEST_RECORDED"] == "Stage 4").astype(int)
    msk_seg_sub["is_prior_med"] = (msk_seg_sub["PRIOR_MED_TO_MSK"] == "Prior medications to MSK").astype(int)
    msk_seg_sub["is_met_sample"] = (msk_seg_sub["SAMPLE_TYPE"] == "Metastasis").astype(int)
    msk_seg_sub["purity_imp"] = msk_seg_sub["purity_frac"].fillna(msk_seg_sub["purity_frac"].median())

    # Primary multivariable Cox: STRICTLY non-post-baseline covariates (purity + prior_med_to_msk; all 229 segmented are tissue!)
    # avoiding post-baseline collider bias from STAGE_HIGHEST_RECORDED (kept as labeled sensitivity!)
    cph_msk_cont = CoxPHFitter().fit(msk_seg_sub[["os_months", "os_event", "ERBB2_seg_log2"]], "os_months", "os_event")
    cph_msk_cont_adj = CoxPHFitter().fit(
        msk_seg_sub[["os_months", "os_event", "ERBB2_seg_log2", "purity_imp", "is_prior_med", "MUT_ERBB2", "MUT_TP53"]],
        "os_months", "os_event"
    )
    cph_msk_loss = CoxPHFitter().fit(msk_seg_sub[["os_months", "os_event", "is_loss"]], "os_months", "os_event")
    cph_msk_loss_adj = CoxPHFitter().fit(
        msk_seg_sub[["os_months", "os_event", "is_loss", "purity_imp", "is_prior_med"]],
        "os_months", "os_event"
    )
    cph_msk_loss_adj_met = CoxPHFitter().fit(
        msk_seg_sub[["os_months", "os_event", "is_loss", "purity_imp", "is_prior_med", "is_met_sample"]],
        "os_months", "os_event"
    )
    cph_msk_loss_adj_stage4 = CoxPHFitter().fit(
        msk_seg_sub[["os_months", "os_event", "is_loss", "purity_imp", "is_prior_med", "is_stage4"]],
        "os_months", "os_event"
    )
    # Confirmed CANCER_TYPE == "Breast Cancer" sensitivity (disclosing 7 non-breast/untagged liquid-biopsy labels in public release)
    msk_bc_seg = msk_seg_sub[msk_seg_sub["CANCER_TYPE"] == "Breast Cancer"].copy()
    cph_msk_loss_adj_bc = CoxPHFitter().fit(
        msk_bc_seg[["os_months", "os_event", "is_loss", "purity_imp", "is_prior_med"]],
        "os_months", "os_event"
    )
    cph_msk_gain = CoxPHFitter().fit(msk_seg_sub[["os_months", "os_event", "is_gain_or_amp"]], "os_months", "os_event")
    cph_msk_gain_adj = CoxPHFitter().fit(
        msk_seg_sub[["os_months", "os_event", "is_gain_or_amp", "purity_imp", "is_prior_med"]],
        "os_months", "os_event"
    )

    # Tumor vs cfDNA & ERBB2 mutated vs wild-type across full N=269 positive-OS cohort
    msk_os["is_cfdna"] = (msk_os["SAMPLE_CLASS"] == "cfDNA").astype(int)
    cph_msk_mut = CoxPHFitter().fit(msk_os[["os_months", "os_event", "MUT_ERBB2"]], "os_months", "os_event")
    cph_msk_cfdna = CoxPHFitter().fit(msk_os[["os_months", "os_event", "is_cfdna"]], "os_months", "os_event")

    # 36-month & 60-month RMST comparisons
    g_loss = msk_seg_sub[msk_seg_sub["is_loss"] == 1]
    g_nonloss = msk_seg_sub[msk_seg_sub["is_loss"] == 0]
    rmst_loss_vs_nonloss = rmst_comparison(g_loss["os_months"], g_loss["os_event"], g_nonloss["os_months"], g_nonloss["os_event"], tau=36.0)
    rmst60_loss_vs_nonloss = rmst_comparison(g_loss["os_months"], g_loss["os_event"], g_nonloss["os_months"], g_nonloss["os_event"], tau=60.0)

    g_gain = msk_seg_sub[msk_seg_sub["is_gain_or_amp"] == 1]
    g_nongain = msk_seg_sub[msk_seg_sub["is_gain_or_amp"] == 0]
    rmst_gain_vs_other = rmst_comparison(g_nongain["os_months"], g_nongain["os_event"], g_gain["os_months"], g_gain["os_event"], tau=36.0)

    g_mut = msk_os[msk_os["MUT_ERBB2"] == 1]
    g_wt = msk_os[msk_os["MUT_ERBB2"] == 0]
    rmst_mut_vs_wt = rmst_comparison(g_wt["os_months"], g_wt["os_event"], g_mut["os_months"], g_mut["os_event"], tau=36.0)

    # Median OS per DNA tier + All DNA-Retained (seg >= -0.10, n=175)
    km_ret = KaplanMeierFitter().fit(g_nonloss["os_months"], g_nonloss["os_event"])
    all_retained_os_summary = {
        "n": int(len(g_nonloss)),
        "events": int(g_nonloss["os_event"].sum()),
        "median_os_months": round(float(km_ret.median_survival_time_), 1),
        "rmst_36m": round(compute_rmst(g_nonloss["os_months"], g_nonloss["os_event"], 36.0), 2),
        "rmst_60m": round(compute_rmst(g_nonloss["os_months"], g_nonloss["os_event"], 60.0), 2),
    }
    tier_os_summary = {}
    for tname in ["LowCopy_Loss", "Diploid_Neutral", "SubAmp_LowGain", "Occult_DNA_Amp"]:
        sub = msk_seg_sub[msk_seg_sub["dna_erbb2_tier"] == tname]
        if len(sub) > 0:
            km = KaplanMeierFitter().fit(sub["os_months"], sub["os_event"])
            med = float(km.median_survival_time_) if np.isfinite(km.median_survival_time_) else None
            tier_os_summary[tname] = {
                "n": int(len(sub)),
                "events": int(sub["os_event"].sum()),
                "median_os_months": round(med, 1) if med is not None else None,
                "rmst_36m": round(compute_rmst(sub["os_months"], sub["os_event"], 36.0), 2),
                "median_seg_log2": round(float(sub["ERBB2_seg_log2"].median()), 3),
            }

    # Verify DNA ERBB2 CNA vs RNA/Protein correlation in TCGA & CPTAC (orthogonal cross-modality bridge!)
    tc_dna_rna = deming_regression(tcga["LCNA_ERBB2"].values, tcga["log2_ERBB2"].values, n_boot=300)
    tc_dna_rppa = deming_regression(tcga["LCNA_ERBB2"].values, tcga["RPPA_ERBB2"].values, n_boot=300)
    tc_dna_na_rna = deming_regression(tc_nonamp["LCNA_ERBB2"].values, tc_nonamp["log2_ERBB2"].values, n_boot=300)

    track_b = {
        "cohort": "brca_msk_erbb2_2026 (Sole MSK Cohort — Targeted DNA Modality Only)",
        "n_total": int(len(msk)),
        "n_tumor": int((msk["SAMPLE_CLASS"] == "Tumor").sum()),
        "n_cfdna": int((msk["SAMPLE_CLASS"] == "cfDNA").sum()),
        "n_breast_confirmed_total": int((msk["CANCER_TYPE"] == "Breast Cancer").sum()),
        "n_non_breast_or_untagged_total": int((msk["CANCER_TYPE"] != "Breast Cancer").sum()),
        "n_os_positive_time": int(len(msk_os)),
        "n_os_tumor": int((msk_os["SAMPLE_CLASS"] == "Tumor").sum()),
        "n_os_cfdna": int((msk_os["SAMPLE_CLASS"] == "cfDNA").sum()),
        "n_os_events": int(msk_os["os_event"].sum()),
        "n_with_erbb2_hg19_seg": int(len(msk_seg_sub)),
        "n_with_erbb2_hg19_seg_bc_only": int(len(msk_bc_seg)),
        "n_occult_gistic2_amp": int((msk["GISTIC_ERBB2"] == 2).sum()),
        "pct_occult_gistic2_amp": round(float((msk["GISTIC_ERBB2"] == 2).mean() * 100), 1),
        "n_erbb2_mutated": int(msk["MUT_ERBB2"].sum()),
        "pct_erbb2_mutated": round(float(msk["MUT_ERBB2"].mean() * 100), 1),
        "tier_counts": tier_counts,
        "tier_os_summary": tier_os_summary,
        "all_retained_os_summary": all_retained_os_summary,
        "cox_continuous_seg_unadj": extract_cox(cph_msk_cont, "ERBB2_seg_log2"),
        "cox_continuous_seg_adj": extract_cox(cph_msk_cont_adj, "ERBB2_seg_log2"),
        "cox_loss_vs_retained_unadj": extract_cox(cph_msk_loss, "is_loss"),
        "cox_loss_vs_retained_adj": extract_cox(cph_msk_loss_adj, "is_loss"),
        "cox_loss_vs_retained_adj_plus_met": extract_cox(cph_msk_loss_adj_met, "is_loss"),
        "cox_loss_vs_retained_adj_plus_stage4": extract_cox(cph_msk_loss_adj_stage4, "is_loss"),
        "cox_loss_vs_retained_adj_bc_only": extract_cox(cph_msk_loss_adj_bc, "is_loss"),
        "cox_gain_amp_vs_other_unadj": extract_cox(cph_msk_gain, "is_gain_or_amp"),
        "cox_gain_amp_vs_other_adj": extract_cox(cph_msk_gain_adj, "is_gain_or_amp"),
        "cox_erbb2_mut_vs_wt": extract_cox(cph_msk_mut, "MUT_ERBB2"),
        "cox_cfdna_vs_tumor": extract_cox(cph_msk_cfdna, "is_cfdna"),
        "rmst36_retained_vs_loss": rmst_loss_vs_nonloss,
        "rmst60_retained_vs_loss": rmst60_loss_vs_nonloss,
        "rmst36_gain_vs_other": rmst_gain_vs_other,
        "rmst36_mut_vs_wt": rmst_mut_vs_wt,
        "tcga_orthogonal_dna_to_rna_all": {"rho": tc_dna_rna.get("spearman_rho"), "r2": tc_dna_rna.get("r2"), "n": tc_dna_rna.get("n")},
        "tcga_orthogonal_dna_to_rppa_all": {"rho": tc_dna_rppa.get("spearman_rho"), "r2": tc_dna_rppa.get("r2"), "n": tc_dna_rppa.get("n")},
        "tcga_orthogonal_dna_to_rna_nonamp": {"rho": tc_dna_na_rna.get("spearman_rho"), "r2": tc_dna_na_rna.get("r2"), "n": tc_dna_na_rna.get("n")},
    }
    print(f"  MSK T-DXd DNA (n={len(msk_seg_sub)} seg / {len(msk)} total): Occult GISTIC2={track_b['n_occult_gistic2_amp']} ({track_b['pct_occult_gistic2_amp']}%), "
          f"ERBB2 mut={track_b['n_erbb2_mutated']} ({track_b['pct_erbb2_mutated']}%)")
    print(f"  MSK Tiers: {tier_os_summary}")
    print(f"  MSK Cox Gain/Amp Adj HR={track_b['cox_gain_amp_vs_other_adj']['hr']} (P={track_b['cox_gain_amp_vs_other_adj']['p']:.3g}), "
          f"Loss Adj HR={track_b['cox_loss_vs_retained_adj']['hr']} (P={track_b['cox_loss_vs_retained_adj']['p']:.3g}), "
          f"RMST36 Gain-Other={rmst_gain_vs_other['rmst_diff']} mo (P={rmst_gain_vs_other['logrank_p']:.3g})")
    results["track_b_msk_dna_tdxd"] = track_b

    # Export clean plotting data CSVs to results/ for 04_make_figures.py!
    tcga[["PATIENT_ID", "HR_status", "IHC_int", "HER2_4tier_gistic_resolved", "log2_ERBB2", "RPPA_ERBB2", "MS_ERBB2", "LCNA_ERBB2", "purity_proxy_pct"]].to_csv(
        RES_DIR / "plot_tcga_harmonized.csv", index=False
    )
    cptac[["PATIENT_ID", "HR_status", "IHC_int", "HER2_4tier", "ERBB2_PROTEOGENOMIC_STATUS", "RNA_ERBB2", "MS_ERBB2", "MS_GAPDH", "MS_ACTB", "MS_EPCAM", "MS_CDH1", "purity", "ischemia_min"]].to_csv(
        RES_DIR / "plot_cptac_harmonized.csv", index=False
    )
    taiwan[["ID", "HR_status", "IHC_int", "HER2_4tier", "Her2", "RNA_ERBB2", "MS_ERBB2"]].to_csv(
        RES_DIR / "plot_taiwan_harmonized.csv", index=False
    )
    calgb[["Core_id", "HR_status", "ERBB2_RNA", "ERBB2_protein", "pCR"]].to_csv(
        RES_DIR / "plot_calgb_harmonized.csv", index=False
    )
    au_pairs.to_csv(RES_DIR / "plot_aurora_paired.csv", index=False)
    msk_seg_sub[["PATIENT_ID", "SAMPLE_ID", "SAMPLE_CLASS", "ERBB2_seg_log2", "GISTIC_ERBB2", "MUT_ERBB2", "dna_erbb2_tier", "os_months", "os_event"]].to_csv(
        RES_DIR / "plot_msk_dna_tdxd.csv", index=False
    )
    if scanb_prim is not None:
        scanb_prim[["sample_title", "HR_status", "her2_clin", "RNA_ERBB2", "os_months", "os_event"]].to_csv(
            RES_DIR / "plot_scanb_gse96058.csv", index=False
        )
    mv_df.to_csv(TAB_DIR / "multiverse_24spec.csv", index=False)
    pd.DataFrame(forest_hr_effect).to_csv(TAB_DIR / "forest_hr_effect.csv", index=False)

    # Freeze master_results.json!
    out_json = RES_DIR / "master_results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + "=" * 76)
    print(f"[DONE] Frozen master_results.json written to {out_json} ({out_json.stat().st_size:,} bytes)")
    print("=" * 76)


if __name__ == "__main__":
    main()
