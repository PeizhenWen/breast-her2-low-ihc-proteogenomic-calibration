#!/usr/bin/env python3
"""
Core statistical primitives for Merged merged proteogenomic (MERGE-BR-ADC-01, core — Post-Lock-4 Sealed).
Implements every absorbed Route A (audit specification) & Route B (statistical verification) surgical fix:
  - Strictly fold-isolated 5-fold StratifiedKFold CV with 5 comparators on identical partitions
    (IHC only, HR only, IHC+HR, ERBB2 mRNA+HR, IHC+ERBB2 mRNA+HR) isolating true incremental RNA gain.
  - Reports BOTH within-fold pair-weighted AUROC AND pooled OOF AUROC, conditional 2,000-bootstrap
    95% CIs, AND unconditional repeated 10x5 fold-isolated CV (50 folds) re-estimating thresholds/scalers/models.
  - Fully isolated nested inner split for Mondrian conformal uncertainty (inner proper-train cutpoint
    & scaler, exact finite-sample order statistic, separate empty vs ambiguous gray-zone counts).
  - Boundary-aware KDE OVL uncertainty (bias-corrected bootstrap clipped to [0, 1] ensuring CI
    containment near OVL=1, paired with exact 2-sample KS 1-D_KS and Cliff's delta).
  - Exact REML + Knapp-Hartung (KNHA) random-effects meta-analysis on full-precision Fisher-z
    correlations with modified truncated-KNHA (max(1, q_KH)) sensitivity.
  - Within-(cohort, subtype) 5,000-permutation null test with direct count-variance ratio test,
    exact 0..6 count distributions, Holm-Bonferroni secondary adjustment, and known-subtype sensitivity.
"""
import math
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold


def safe_float(x) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except Exception:
        return np.nan


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Exact Benjamini-Hochberg FDR adjustment preserving NaNs."""
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not np.any(ok):
        return q
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = adj
    q[ok] = out
    return q


def holm_adjust(pvals: List[float]) -> List[float]:
    """Exact Holm-Bonferroni step-down multiplicity adjustment."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [round(float(x), 5) for x in adj]


def overlap_stats(x, y, n_boot: int = 1000, seed: int = 20261225) -> Dict:
    """
    KDE distribution overlap (OVL) with boundary-aware bias-corrected (BC) bootstrap 95% CI,
    plus exact 2-sample KS complement (1 - D_KS), Cliff's delta (with bootstrap CI), Cohen's d, MWU P.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if len(x) < 3 or len(y) < 3:
        return {"n1": int(len(x)), "n2": int(len(y)), "ovl": None}

    def _kde_ovl(a, b):
        pad = 1.0 * max(a.std(ddof=1), b.std(ddof=1), 0.1)
        lo = min(a.min(), b.min()) - pad
        hi = max(a.max(), b.max()) + pad
        grid = np.linspace(lo, hi, 400)
        try:
            fa = stats.gaussian_kde(a)(grid)
            fb = stats.gaussian_kde(b)(grid)
            ov = float(np.trapezoid(np.minimum(fa, fb), grid)) if hasattr(np, "trapezoid") else float(np.trapz(np.minimum(fa, fb), grid))
            return float(np.clip(ov, 0.0, 1.0))
        except Exception:
            return np.nan

    ovl = _kde_ovl(x, y)
    ks_stat, ks_p = stats.ks_2samp(x, y)
    u_stat, p_mwu = stats.mannwhitneyu(x, y, alternative="two-sided")
    cliffs_d = 2.0 * float(u_stat / (len(x) * len(y))) - 1.0
    sp = math.sqrt(((len(x) - 1) * np.var(x, ddof=1) + (len(y) - 1) * np.var(y, ddof=1)) / max(len(x) + len(y) - 2, 1))
    cohens_d = float((np.mean(y) - np.mean(x)) / max(sp, 1e-8))

    rng = np.random.default_rng(seed)
    boots, c_boots = [], []
    for _ in range(n_boot):
        bx = rng.choice(x, size=len(x), replace=True)
        by = rng.choice(y, size=len(y), replace=True)
        if np.std(bx) > 1e-8 and np.std(by) > 1e-8:
            v = _kde_ovl(bx, by)
            if np.isfinite(v):
                boots.append(v)
        ub, _ = stats.mannwhitneyu(bx, by, alternative="two-sided")
        c_boots.append(2.0 * float(ub / (len(bx) * len(by))) - 1.0)

    # Boundary-valid median-centered logit-transformed percentile bootstrap 95% CI:
    # Eliminates small-sample KDE boundary z0 explosion and reflection clipping near OVL=1.0
    # while remaining strictly inside (0, 1) and containing the point estimate.
    if len(boots) >= 20 and np.isfinite(ovl):
        b_arr = np.asarray(boots, dtype=float)
        eps = 1e-4
        lb = np.log(np.clip(b_arr, eps, 1.0 - eps) / (1.0 - np.clip(b_arr, eps, 1.0 - eps)))
        l0 = float(np.log(np.clip(ovl, eps, 1.0 - eps) / (1.0 - np.clip(ovl, eps, 1.0 - eps))))
        l_med = float(np.median(lb))
        l_lo = l0 + (float(np.percentile(lb, 2.5)) - l_med)
        l_hi = l0 + (float(np.percentile(lb, 97.5)) - l_med)
        lo_logit = float(1.0 / (1.0 + math.exp(-l_lo)))
        hi_logit = float(1.0 / (1.0 + math.exp(-l_hi)))
        ci = [round(lo_logit, 4), round(hi_logit, 4)]
        raw_pct = [round(float(np.percentile(b_arr, 2.5)), 4), round(float(np.percentile(b_arr, 97.5)), 4)]
    else:
        ci, raw_pct = [None, None], [None, None]

    cliff_ci = [round(float(np.percentile(c_boots, 2.5)), 4), round(float(np.percentile(c_boots, 97.5)), 4)]
    return {
        "n1": int(len(x)), "n2": int(len(y)),
        "med1": round(float(np.median(x)), 4),
        "iqr1": [round(float(np.percentile(x, 25)), 4), round(float(np.percentile(x, 75)), 4)],
        "med2": round(float(np.median(y)), 4),
        "iqr2": [round(float(np.percentile(y, 25)), 4), round(float(np.percentile(y, 75)), 4)],
        "ovl": round(ovl, 4) if np.isfinite(ovl) else None,
        "ovl_ci95": ci,
        "ovl_raw_pct_ci95": raw_pct,
        "ks_complement_1_minus_D": round(float(1.0 - ks_stat), 4),
        "ks_p": float(ks_p),
        "cliffs_delta": round(cliffs_d, 4),
        "cliffs_delta_ci95": cliff_ci,
        "cohens_d": round(cohens_d, 4),
        "p_mwu": float(p_mwu),
    }


def deming_regression(x, y, lam: float = 1.0, n_boot: int = 1000, seed: int = 20261225) -> Dict:
    """Orthogonal Deming regression on native scales with bootstrap 95% CIs."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 10:
        return {"n": int(n)}

    def _fit(a, b):
        sxx = np.var(a, ddof=1)
        syy = np.var(b, ddof=1)
        sxy = np.cov(a, b, ddof=1)[0, 1]
        if abs(sxy) < 1e-12:
            return 0.0, float(np.mean(b))
        slp = ((syy - lam * sxx) + math.sqrt((syy - lam * sxx) ** 2 + 4.0 * lam * (sxy ** 2))) / (2.0 * sxy)
        itc = float(np.mean(b) - slp * np.mean(a))
        return float(slp), itc

    slp, itc = _fit(x, y)
    r_p, p_p = stats.pearsonr(x, y)
    rho_s, p_s = stats.spearmanr(x, y)
    rng = np.random.default_rng(seed)
    bs, bi = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        s_b, i_b = _fit(x[idx], y[idx])
        if np.isfinite(s_b):
            bs.append(s_b); bi.append(i_b)
    return {
        "n": int(n),
        "pearson_r": round(float(r_p), 4),
        "pearson_p": float(p_p),
        "r2": round(float(r_p ** 2), 4),
        "spearman_rho": round(float(rho_s), 4),
        "spearman_p": float(p_s),
        "deming_slope": round(slp, 4),
        "deming_slope_ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
        "deming_intercept": round(itc, 4),
        "deming_intercept_ci95": [round(float(np.percentile(bi, 2.5)), 4), round(float(np.percentile(bi, 97.5)), 4)],
    }


def logistic_calibration_metrics(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 5) -> Dict:
    """Compute AUROC, Brier, ECE, logistic calibration slope & CITL with convergence audit."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(p_pred, dtype=float), 1e-6, 1.0 - 1e-6)
    n = len(y)
    auroc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else np.nan
    brier = float(brier_score_loss(y, p))
    logit_p = np.log(p / (1.0 - p))

    def _nll(params):
        a, b = params
        eta = np.clip(a + b * logit_p, -30.0, 30.0)
        return float(np.sum(np.logaddexp(0.0, eta) - y * eta))

    def _nll_citl(a_arr):
        eta = np.clip(a_arr[0] + logit_p, -30.0, 30.0)
        return float(np.sum(np.logaddexp(0.0, eta) - y * eta))

    converged = False
    if len(np.unique(y)) > 1 and np.std(logit_p) > 1e-8:
        res_slp = optimize.minimize(_nll, x0=[0.0, 1.0], method="BFGS")
        cal_int, cal_slope = float(res_slp.x[0]), float(res_slp.x[1])
        res_citl = optimize.minimize(_nll_citl, x0=[0.0], method="BFGS")
        citl = float(res_citl.x[0])
        converged = bool(res_slp.success and res_citl.success)
    else:
        cal_int, cal_slope, citl = np.nan, np.nan, np.nan

    qs = np.unique(np.percentile(p, np.linspace(0, 100, n_bins + 1)))
    ece = 0.0
    if len(qs) >= 2:
        bins = np.digitize(p, qs[1:-1], right=True)
        for b in range(len(qs) - 1):
            m = bins == b
            if np.any(m):
                ece += (np.sum(m) / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))

    return {
        "n": int(n), "n_events": int(np.sum(y)),
        "prevalence": round(float(np.mean(y)), 4),
        "auroc": round(auroc, 4) if np.isfinite(auroc) else None,
        "brier": round(brier, 4), "ece": round(float(ece), 4),
        "cal_slope": round(cal_slope, 4) if np.isfinite(cal_slope) else None,
        "cal_intercept": round(cal_int, 4) if np.isfinite(cal_int) else None,
        "citl": round(citl, 4) if np.isfinite(citl) else None,
        "mle_converged": converged,
    }


def bootstrap_calibration_ci(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    p_comp: Optional[np.ndarray] = None,
    n_boot: int = 2000,
    seed: int = 20261225,
) -> Dict:
    """Conditional patient-level stratified bootstrap 95% CIs on realized OOF/external predictions."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(p_pred, dtype=float), 1e-6, 1.0 - 1e-6)
    base = logistic_calibration_metrics(y, p)

    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    rng = np.random.default_rng(seed)

    aucs, briers, slopes, citls, daucs = [], [], [], [], []
    slopes_valid = 0
    has_comp = p_comp is not None
    pc = np.clip(np.asarray(p_comp, dtype=float), 1e-6, 1.0 - 1e-6) if has_comp else None

    for _ in range(n_boot):
        b_idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        yb, pb = y[b_idx], p[b_idx]
        m = logistic_calibration_metrics(yb, pb)
        if m["auroc"] is not None:
            aucs.append(m["auroc"])
        briers.append(m["brier"])
        if m["cal_slope"] is not None and m["mle_converged"] and abs(m["cal_slope"]) < 20.0:
            slopes.append(m["cal_slope"])
            slopes_valid += 1
        if m["citl"] is not None and abs(m["citl"]) < 20.0:
            citls.append(m["citl"])
        if has_comp and m["auroc"] is not None:
            daucs.append(m["auroc"] - float(roc_auc_score(yb, pc[b_idx])))

    def _ci(arr):
        return [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)] if len(arr) >= 20 else [None, None]

    base["n_boot"] = int(n_boot)
    base["n_boot_slope_converged"] = int(slopes_valid)
    base["auroc_ci95"] = _ci(aucs)
    base["brier_ci95"] = _ci(briers)
    base["cal_slope_ci95"] = _ci(slopes)
    base["citl_ci95"] = _ci(citls)
    if has_comp and len(daucs) >= 20:
        auc_c = float(roc_auc_score(y, pc))
        d_pt = float(base["auroc"] - auc_c)
        p_d = float(2.0 * min(np.mean(np.asarray(daucs) <= 0.0), np.mean(np.asarray(daucs) >= 0.0)))
        base["comparator_auroc"] = round(auc_c, 4)
        base["delta_auroc"] = round(d_pt, 4)
        base["delta_auroc_ci95"] = _ci(daucs)
        base["delta_auroc_cond_boot_p"] = round(min(max(p_d, 1.0 / (n_boot + 1)), 1.0), 4)
    return base


def _fit_5_models(X_rna_tr, X_rna_te, hr_tr, hr_te, tier_tr, tier_te, y_tr):
    """Fit all 5 comparators strictly inside a training fold and predict on held-out test fold."""
    # One-hot encode IHC tier (IHC_1plus, IHC_2plus_ISHneg; reference=IHC_0)
    def _ihc_oh(t):
        return np.column_stack([(t == "IHC_1plus").astype(float), (t == "IHC_2plus_ISHneg").astype(float)])

    oh_tr, oh_te = _ihc_oh(tier_tr), _ihc_oh(tier_te)
    # 1. IHC tier only (empirical posterior)
    emp = pd.DataFrame({"t": tier_tr, "y": y_tr}).groupby("t")["y"].mean().to_dict()
    p_ihc = np.array([emp.get(t, float(np.mean(y_tr))) for t in tier_te], dtype=float)
    # 2. HR only
    p_hr = LogisticRegression(C=1.0, solver="lbfgs").fit(hr_tr.reshape(-1, 1), y_tr).predict_proba(hr_te.reshape(-1, 1))[:, 1]
    # 3. IHC + HR (key comparator isolating incremental RNA!)
    p_ihc_hr = LogisticRegression(C=1.0, solver="lbfgs").fit(np.column_stack([oh_tr, hr_tr]), y_tr).predict_proba(np.column_stack([oh_te, hr_te]))[:, 1]
    # 4. ERBB2 mRNA + HR
    p_rna_hr = LogisticRegression(C=1.0, solver="lbfgs").fit(np.column_stack([X_rna_tr, hr_tr]), y_tr).predict_proba(np.column_stack([X_rna_te, hr_te]))[:, 1]
    # 5. IHC + ERBB2 mRNA + HR
    p_full = LogisticRegression(C=1.0, solver="lbfgs").fit(np.column_stack([oh_tr, X_rna_tr, hr_tr]), y_tr).predict_proba(np.column_stack([oh_te, X_rna_te, hr_te]))[:, 1]
    return {"ihc_only": p_ihc, "hr_only": p_hr, "ihc_plus_hr": p_ihc_hr, "rna_plus_hr": p_rna_hr, "ihc_rna_hr": p_full}


def fold_isolated_cv_engine(
    df_na: pd.DataFrame,
    rna_col: str = "log2_ERBB2",
    prot_col: str = "RPPA_ERBB2",
    tier_col: str = "HER2_4tier_gistic_resolved",
    hr_col: str = "HR_status",
    n_splits: int = 5,
    n_boot: int = 2000,
    seed: int = 20261225,
) -> Dict:
    """
    Strictly fold-isolated 5-fold StratifiedKFold CV (G2A-01 + Post-Lock-4 5-comparator &
    unconditional repeated 10x5 CV + fully isolated nested conformal).
    """
    sub = df_na.dropna(subset=[rna_col, prot_col, tier_col]).copy()
    # Explicit exclusion of Unknown HR so HR_status == "HR+" never misclassifies Unknown as HR-!
    sub = sub[sub[hr_col].isin(["HR+", "HR-"])].reset_index(drop=True)
    if "PATIENT_ID" in sub.columns:
        assert sub["PATIENT_ID"].notna().all() and sub["PATIENT_ID"].is_unique, "Duplicate or missing PATIENT_ID in CV!"

    tiers = sub[tier_col].values
    rna_raw = sub[rna_col].to_numpy(dtype=float)
    prot_raw = sub[prot_col].to_numpy(dtype=float)
    hr_raw = (sub[hr_col] == "HR+").astype(float).to_numpy()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    mnames = ["ihc_only", "hr_only", "ihc_plus_hr", "rna_plus_hr", "ihc_rna_hr"]
    oof_preds = {m: np.zeros(len(sub), dtype=float) for m in mnames}
    oof_y = np.zeros(len(sub), dtype=int)
    oof_null = np.zeros(len(sub), dtype=float)
    oof_conf_set = np.empty(len(sub), dtype=object)
    oof_conf_cov = np.zeros(len(sub), dtype=int)
    fold_records = []
    fold_eval_cache = []
    inner_cvp_n0_counts = []
    wf_pairs_num = {m: 0.0 for m in mnames}
    wf_pairs_den = 0.0
    alpha = 0.10

    for fold_i, (tr_idx, te_idx) in enumerate(skf.split(np.zeros(len(sub)), tiers)):
        cut_k = float(np.percentile(prot_raw[tr_idx][tiers[tr_idx] == "IHC_1plus"], 10))
        y_tr = (prot_raw[tr_idx] >= cut_k).astype(int)
        y_te = (prot_raw[te_idx] >= cut_k).astype(int)
        oof_y[te_idx] = y_te
        oof_null[te_idx] = float(np.mean(y_tr))

        mu_k = float(np.mean(rna_raw[tr_idx]))
        sd_k = float(np.std(rna_raw[tr_idx], ddof=1))
        z_tr = (rna_raw[tr_idx] - mu_k) / max(sd_k, 1e-8)
        z_te = (rna_raw[te_idx] - mu_k) / max(sd_k, 1e-8)

        preds_f = _fit_5_models(z_tr, z_te, hr_raw[tr_idx], hr_raw[te_idx], tiers[tr_idx], tiers[te_idx], y_tr)
        for m in mnames:
            oof_preds[m][te_idx] = preds_f[m]
        fold_eval_cache.append((y_te.copy(), {m: preds_f[m].copy() for m in mnames}))

        # Within-fold pair-weighted AUROC accumulation (avoids cross-fold threshold comparison!)
        n1_f = int(np.sum(y_te == 1)); n0_f = int(np.sum(y_te == 0))
        if n1_f > 0 and n0_f > 0:
            w_f = float(n1_f * n0_f)
            wf_pairs_den += w_f
            for m in mnames:
                wf_pairs_num[m] += w_f * float(roc_auc_score(y_te, preds_f[m]))

        # 5-fold Cross-Conformal (CV+) Mondrian prediction sets inside tr_idx (eliminates n0=8 overflow!)
        skf_in = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + 500 + fold_i)
        cal_s1, cal_s0 = [], []
        cal_fid1, cal_fid0 = [], []
        te_s1_by_in, te_s0_by_in = [], []
        for mi, (itr_rel, ical_rel) in enumerate(skf_in.split(np.zeros(len(tr_idx)), tiers[tr_idx])):
            itr, ical = tr_idx[itr_rel], tr_idx[ical_rel]
            cut_in = float(np.percentile(prot_raw[itr][tiers[itr] == "IHC_1plus"], 10))
            y_itr = (prot_raw[itr] >= cut_in).astype(int)
            y_ical = (prot_raw[ical] >= cut_in).astype(int)
            mu_in, sd_in = float(np.mean(rna_raw[itr])), float(np.std(rna_raw[itr], ddof=1))
            X_itr = np.column_stack([(rna_raw[itr] - mu_in) / max(sd_in, 1e-8), hr_raw[itr]])
            X_ical = np.column_stack([(rna_raw[ical] - mu_in) / max(sd_in, 1e-8), hr_raw[ical]])
            X_te_in = np.column_stack([(rna_raw[te_idx] - mu_in) / max(sd_in, 1e-8), hr_raw[te_idx]])
            clf_in = LogisticRegression(C=1.0, solver="lbfgs").fit(X_itr, y_itr)
            p_cal = clf_in.predict_proba(X_ical)[:, 1]
            p_te_in = clf_in.predict_proba(X_te_in)[:, 1]
            for sv in (1.0 - p_cal[y_ical == 1]):
                cal_s1.append(float(sv)); cal_fid1.append(mi)
            for sv in p_cal[y_ical == 0]:
                cal_s0.append(float(sv)); cal_fid0.append(mi)
            te_s1_by_in.append(1.0 - p_te_in)
            te_s0_by_in.append(p_te_in)
        inner_cvp_n0_counts.append(int(len(cal_s0)))
        cal_s1_a = np.asarray(cal_s1, dtype=float); cal_fid1_a = np.asarray(cal_fid1, dtype=int)
        cal_s0_a = np.asarray(cal_s0, dtype=float); cal_fid0_a = np.asarray(cal_fid0, dtype=int)
        te_s1_m = np.asarray(te_s1_by_in, dtype=float)
        te_s0_m = np.asarray(te_s0_by_in, dtype=float)
        inc1 = np.zeros(len(te_idx), dtype=bool)
        inc0 = np.zeros(len(te_idx), dtype=bool)
        for j in range(len(te_idx)):
            p1 = (1.0 + np.sum(cal_s1_a >= te_s1_m[cal_fid1_a, j])) / (len(cal_s1_a) + 1.0)
            p0 = (1.0 + np.sum(cal_s0_a >= te_s0_m[cal_fid0_a, j])) / (len(cal_s0_a) + 1.0)
            inc1[j] = (p1 > alpha)
            inc0[j] = (p0 > alpha)
        oof_conf_set[te_idx] = np.where(
            inc1 & (~inc0), "Singleton_Above",
            np.where(inc0 & (~inc1), "Singleton_Below",
                     np.where(inc1 & inc0, "Ambiguous_Both", "Empty_Set"))
        )
        oof_conf_cov[te_idx] = np.where(y_te == 1, inc1, inc0).astype(int)

        fm_q = logistic_calibration_metrics(y_te, preds_f["rna_plus_hr"])
        fm_ih = logistic_calibration_metrics(y_te, preds_f["ihc_plus_hr"])
        fm_fl = logistic_calibration_metrics(y_te, preds_f["ihc_rna_hr"])
        fold_records.append({
            "fold": int(fold_i + 1), "n_train": int(len(tr_idx)), "n_test": int(len(te_idx)),
            "n_test_below_p10": int(n0_f), "n_train_ihc1": int(np.sum(tiers[tr_idx] == "IHC_1plus")),
            "train_ihc1_p10_cut": round(cut_k, 4), "train_prev": round(float(np.mean(y_tr)), 4),
            "train_rna_mean": round(mu_k, 4), "train_rna_sd": round(sd_k, 4),
            "fold_auroc_rna_hr": fm_q["auroc"], "fold_auroc_ihc_hr": fm_ih["auroc"],
            "fold_auroc_ihc_rna_hr": fm_fl["auroc"], "fold_brier_rna_hr": fm_q["brier"],
        })

    # Within-fold stratified 2,000-bootstrap 95% CI on single-split within-fold pair-weighted AUROC (zero splicing!)
    rng_wf = np.random.default_rng(seed)
    wf_boot = {m: [] for m in mnames}
    wf_d_sub_b, wf_d_add_b = [], []
    for _ in range(n_boot):
        b_num = {m: 0.0 for m in mnames}; b_den = 0.0
        for y_f, pf_f in fold_eval_cache:
            pos_i = np.where(y_f == 1)[0]; neg_i = np.where(y_f == 0)[0]
            if len(pos_i) == 0 or len(neg_i) == 0:
                continue
            bi = np.concatenate([rng_wf.choice(pos_i, len(pos_i), True), rng_wf.choice(neg_i, len(neg_i), True)])
            yb = y_f[bi]; wf_w = float(len(pos_i) * len(neg_i))
            b_den += wf_w
            for m in mnames:
                b_num[m] += wf_w * float(roc_auc_score(yb, pf_f[m][bi]))
        if b_den > 0:
            for m in mnames:
                wf_boot[m].append(b_num[m] / b_den)
            wf_d_sub_b.append(b_num["rna_plus_hr"] / b_den - b_num["ihc_plus_hr"] / b_den)
            wf_d_add_b.append(b_num["ihc_rna_hr"] / b_den - b_num["ihc_plus_hr"] / b_den)

    # Evaluate all 5 comparators (conditional OOF bootstrap + within-fold pair-weighted AUROC & within-fold bootstrap CI)
    comp_results = {}
    for m in mnames:
        ref = oof_preds["ihc_plus_hr"] if m in ("rna_plus_hr", "ihc_rna_hr") else None
        res_m = bootstrap_calibration_ci(oof_y, oof_preds[m], p_comp=ref, n_boot=n_boot, seed=seed)
        res_m["within_fold_pair_weighted_auroc"] = round(float(wf_pairs_num[m] / max(wf_pairs_den, 1.0)), 4)
        res_m["within_fold_auroc_ci95"] = [round(float(np.percentile(wf_boot[m], 2.5)), 4), round(float(np.percentile(wf_boot[m], 97.5)), 4)]
        comp_results[m] = res_m
    comp_results["rna_plus_hr"]["within_fold_delta_vs_ihc_hr"] = round(
        comp_results["rna_plus_hr"]["within_fold_pair_weighted_auroc"] - comp_results["ihc_plus_hr"]["within_fold_pair_weighted_auroc"], 4
    )
    comp_results["rna_plus_hr"]["within_fold_delta_vs_ihc_hr_ci95"] = [
        round(float(np.percentile(wf_d_sub_b, 2.5)), 4), round(float(np.percentile(wf_d_sub_b, 97.5)), 4)
    ]
    comp_results["ihc_rna_hr"]["within_fold_delta_vs_ihc_hr"] = round(
        comp_results["ihc_rna_hr"]["within_fold_pair_weighted_auroc"] - comp_results["ihc_plus_hr"]["within_fold_pair_weighted_auroc"], 4
    )
    comp_results["ihc_rna_hr"]["within_fold_delta_vs_ihc_hr_ci95"] = [
        round(float(np.percentile(wf_d_add_b, 2.5)), 4), round(float(np.percentile(wf_d_add_b, 97.5)), 4)
    ]
    null_pooled_single = round(float(roc_auc_score(oof_y, oof_null)), 4)
    # Also store delta vs IHC-only for backward transparency
    rna_vs_ihc = bootstrap_calibration_ci(oof_y, oof_preds["rna_plus_hr"], p_comp=oof_preds["ihc_only"], n_boot=n_boot, seed=seed)
    comp_results["rna_plus_hr"]["delta_auroc_vs_ihc_only"] = rna_vs_ihc["delta_auroc"]
    comp_results["rna_plus_hr"]["delta_auroc_vs_ihc_only_ci95"] = rna_vs_ihc["delta_auroc_ci95"]
    comp_results["rna_plus_hr"]["delta_auroc_vs_ihc_only_cond_p"] = rna_vs_ihc["delta_auroc_cond_boot_p"]

    # Unconditional 10x5 Repeated Fold-Isolated CV (all 50 folds logged + vertical within-fold ROC curves!)
    from sklearn.metrics import roc_curve
    fpr_grid = np.linspace(0.0, 1.0, 101)
    roc_tpr_50 = {m: [] for m in mnames}
    rep_aucs = {m: [] for m in mnames}
    rep_wf_aucs = {m: [] for m in mnames}
    rep_unw_aucs = {m: [] for m in mnames}
    rep_briers = {m: [] for m in mnames}
    rep_slopes = []
    rep_cuts = []
    rep_null_pooled = []
    rep_delta_rna_vs_ihc_hr = []
    rep_delta_full_vs_ihc_hr = []
    rep_delta_rna_vs_ihc_only = []
    ledger_50 = []
    for rep in range(10):
        skf_r = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + 1000 * (rep + 1))
        rp = {m: np.zeros(len(sub), dtype=float) for m in mnames}
        ry = np.zeros(len(sub), dtype=int)
        rnull = np.zeros(len(sub), dtype=float)
        wf_n = {m: 0.0 for m in mnames}; wf_d = 0.0
        unw_f = {m: [] for m in mnames}
        for fi_r, (tr_i, te_i) in enumerate(skf_r.split(np.zeros(len(sub)), tiers)):
            ck = float(np.percentile(prot_raw[tr_i][tiers[tr_i] == "IHC_1plus"], 10))
            rep_cuts.append(ck)
            yt = (prot_raw[tr_i] >= ck).astype(int)
            yte = (prot_raw[te_i] >= ck).astype(int)
            ry[te_i] = yte
            rnull[te_i] = float(np.mean(yt))
            mk, sk = float(np.mean(rna_raw[tr_i])), float(np.std(rna_raw[tr_i], ddof=1))
            pf = _fit_5_models((rna_raw[tr_i] - mk) / max(sk, 1e-8), (rna_raw[te_i] - mk) / max(sk, 1e-8),
                               hr_raw[tr_i], hr_raw[te_i], tiers[tr_i], tiers[te_i], yt)
            for m in mnames:
                rp[m][te_i] = pf[m]
            n1, n0 = int(np.sum(yte == 1)), int(np.sum(yte == 0))
            f_row = {
                "repeat": rep + 1, "fold": fi_r + 1, "n_train": int(len(tr_i)), "n_test": int(len(te_i)),
                "n_test_below_p10": n0, "train_ihc1_p10_cut": round(ck, 4), "train_prev": round(float(np.mean(yt)), 4),
            }
            if n1 > 0 and n0 > 0:
                wf_d += float(n1 * n0)
                for m in mnames:
                    auc_f = float(roc_auc_score(yte, pf[m]))
                    wf_n[m] += float(n1 * n0) * auc_f
                    unw_f[m].append(auc_f)
                    f_row[f"auroc_{m}"] = round(auc_f, 4)
                    fpr_f, tpr_f, _ = roc_curve(yte, pf[m])
                    interp_tpr = np.interp(fpr_grid, fpr_f, tpr_f)
                    interp_tpr[0] = 0.0; interp_tpr[-1] = 1.0
                    roc_tpr_50[m].append(interp_tpr)
                f_row["delta_rna_hr_minus_ihc_hr"] = round(f_row["auroc_rna_plus_hr"] - f_row["auroc_ihc_plus_hr"], 4)
            ledger_50.append(f_row)
        rep_null_pooled.append(float(roc_auc_score(ry, rnull)))
        for m in mnames:
            rm = logistic_calibration_metrics(ry, rp[m])
            rep_aucs[m].append(rm["auroc"])
            rep_wf_aucs[m].append(wf_n[m] / max(wf_d, 1.0))
            rep_unw_aucs[m].append(float(np.mean(unw_f[m])))
            rep_briers[m].append(rm["brier"])
            if m == "rna_plus_hr":
                rep_slopes.append(rm["cal_slope"])
        rep_delta_rna_vs_ihc_hr.append(rep_wf_aucs["rna_plus_hr"][-1] - rep_wf_aucs["ihc_plus_hr"][-1])
        rep_delta_full_vs_ihc_hr.append(rep_wf_aucs["ihc_rna_hr"][-1] - rep_wf_aucs["ihc_plus_hr"][-1])
        rep_delta_rna_vs_ihc_only.append(rep_wf_aucs["rna_plus_hr"][-1] - rep_wf_aucs["ihc_only"][-1])

    ledger_50_df = pd.DataFrame(ledger_50)
    roc_50_df = pd.DataFrame({"fpr": fpr_grid})
    for m in mnames:
        mat_m = np.asarray(roc_tpr_50[m], dtype=float)
        roc_50_df[f"tpr_mean_{m}"] = np.mean(mat_m, axis=0)
        roc_50_df[f"tpr_sd_{m}"] = np.std(mat_m, axis=0, ddof=1)
        roc_50_df[f"tpr_lo_{m}"] = np.percentile(mat_m, 2.5, axis=0)
        roc_50_df[f"tpr_hi_{m}"] = np.percentile(mat_m, 97.5, axis=0)

    rep_summary = {
        "n_repeats": 10, "total_folds": 50,
        "cutpoint_mean": round(float(np.mean(rep_cuts)), 4), "cutpoint_sd": round(float(np.std(rep_cuts, ddof=1)), 4),
        "null_pooled_oof_single_split": null_pooled_single,
        "null_pooled_oof_10x5_mean": round(float(np.mean(rep_null_pooled)), 4),
        "null_pooled_oof_10x5_sd": round(float(np.std(rep_null_pooled, ddof=1)), 4),
        "models": {
            m: {
                "pooled_oof_auroc_mean": round(float(np.mean(rep_aucs[m])), 4),
                "pooled_oof_auroc_sd": round(float(np.std(rep_aucs[m], ddof=1)), 4),
                "within_fold_auroc_mean": round(float(np.mean(rep_wf_aucs[m])), 4),
                "within_fold_auroc_sd": round(float(np.std(rep_wf_aucs[m], ddof=1)), 4),
                "individual_50fold_unweighted_mean": round(float(ledger_50_df[f"auroc_{m}"].mean()), 4),
                "individual_50fold_unweighted_sd": round(float(ledger_50_df[f"auroc_{m}"].std(ddof=1)), 4),
                "brier_mean": round(float(np.mean(rep_briers[m])), 4),
            } for m in mnames
        },
        "rna_plus_hr_cal_slope_mean": round(float(np.mean(rep_slopes)), 4),
        "within_fold_delta_rna_hr_vs_ihc_hr_mean": round(float(np.mean(rep_delta_rna_vs_ihc_hr)), 4),
        "within_fold_delta_rna_hr_vs_ihc_hr_sd": round(float(np.std(rep_delta_rna_vs_ihc_hr, ddof=1)), 4),
        "within_fold_delta_full_vs_ihc_hr_mean": round(float(np.mean(rep_delta_full_vs_ihc_hr)), 4),
        "within_fold_delta_full_vs_ihc_hr_sd": round(float(np.std(rep_delta_full_vs_ihc_hr, ddof=1)), 4),
        "individual_50fold_delta_mean": round(float(ledger_50_df["delta_rna_hr_minus_ihc_hr"].mean()), 4),
        "individual_50fold_delta_sd": round(float(ledger_50_df["delta_rna_hr_minus_ihc_hr"].std(ddof=1)), 4),
        "within_fold_delta_rna_hr_vs_ihc_only_mean": round(float(np.mean(rep_delta_rna_vs_ihc_only)), 4),
        "within_fold_delta_rna_hr_vs_ihc_only_sd": round(float(np.std(rep_delta_rna_vs_ihc_only, ddof=1)), 4),
    }

    conf_vc = pd.Series(oof_conf_set).value_counts().to_dict()
    conformal_summary = {
        "method": "5-Fold Cross-Conformal (CV+) Mondrian Prediction Sets (Inner-Fold Isolated P10 & Scaler; Zero Quantile Overflow)",
        "alpha": alpha, "target_coverage": 0.90,
        "inner_cal_below_counts_per_outer_fold": inner_cvp_n0_counts,
        "empirical_coverage_overall": round(float(np.mean(oof_conf_cov)), 4),
        "empirical_coverage_above_benchmark": round(float(np.mean(oof_conf_cov[oof_y == 1])), 4),
        "empirical_coverage_below_benchmark": round(float(np.mean(oof_conf_cov[oof_y == 0])), 4),
        "n_below_benchmark": int(np.sum(oof_y == 0)),
        "singleton_above_pct": round(float(conf_vc.get("Singleton_Above", 0) / len(sub) * 100.0), 1),
        "singleton_below_pct": round(float(conf_vc.get("Singleton_Below", 0) / len(sub) * 100.0), 1),
        "ambiguous_both_pct": round(float(conf_vc.get("Ambiguous_Both", 0) / len(sub) * 100.0), 1),
        "empty_set_pct": round(float(conf_vc.get("Empty_Set", 0) / len(sub) * 100.0), 1),
        "set_counts": {k: int(v) for k, v in conf_vc.items()},
    }

    cuts_arr = np.array([f["train_ihc1_p10_cut"] for f in fold_records])
    return {
        "design": "Fold-Isolated 5-Fold StratifiedKFold (5 Comparators + 10x5 Repeated CV + Within-Fold Bootstrap + CV+ Mondrian Conformal)",
        "n_nonamp": int(len(sub)),
        "n_below_p10_oof": int(np.sum(oof_y == 0)),
        "fold_cutpoint_mean": round(float(np.mean(cuts_arr)), 4),
        "fold_cutpoint_sd": round(float(np.std(cuts_arr, ddof=1)), 4),
        "fold_cutpoint_range": [round(float(np.min(cuts_arr)), 4), round(float(np.max(cuts_arr)), 4)],
        "null_spliced_oof_auroc_single_split": null_pooled_single,
        "comparators_oof": comp_results,
        "per_fold_audit": fold_records,
        "repeated_10x5_cv_unconditional": rep_summary,
        "conformal_supplementary": conformal_summary,
        "_oof_frame": pd.DataFrame({
            "PATIENT_ID": sub["PATIENT_ID"].values if "PATIENT_ID" in sub.columns else np.arange(len(sub)),
            "IHC_Tier": tiers, "HR_status": sub[hr_col].values,
            "y_frozen_oof": oof_y, "p_null_intercept": oof_null, **{f"p_{m}": oof_preds[m] for m in mnames},
        }),
        "_ledger_50_frame": ledger_50_df,
        "_roc_50_frame": roc_50_df,
    }


def reml_knha_meta_fisher_z(rhos: List[float], ns: List[int]) -> Dict:
    """
    Exact REML random-effects meta-analysis on full-precision Fisher-z working variance 1/(n-3)
    with both primary Knapp-Hartung (KNHA) and modified truncated KNHA (max(1, q_KH)) inference.
    """
    r_arr = np.asarray(rhos, dtype=float)
    n_arr = np.asarray(ns, dtype=float)
    ok = np.isfinite(r_arr) & (n_arr >= 10)
    r_arr, n_arr = r_arr[ok], n_arr[ok]
    k = len(r_arr)
    if k == 0:
        return {"k": 0, "n_total": 0, "pooled_rho": None, "ci_lo": None, "ci_hi": None, "p_knha": None, "I2_pct": None, "tau2": None}

    z = np.arctanh(np.clip(r_arr, -0.999999, 0.999999))
    v = 1.0 / (n_arr - 3.0)
    if k == 1:
        se = math.sqrt(float(v[0]))
        p_val = float(2.0 * stats.norm.sf(abs(z[0]) / se))
        return {
            "k": 1, "n_total": int(n_arr[0]),
            "pooled_rho": float(np.tanh(z[0])),
            "ci_lo": float(np.tanh(z[0] - 1.9599639845 * se)),
            "ci_hi": float(np.tanh(z[0] + 1.9599639845 * se)),
            "ci_lo_trunc": float(np.tanh(z[0] - 1.9599639845 * se)),
            "ci_hi_trunc": float(np.tanh(z[0] + 1.9599639845 * se)),
            "p_knha": p_val, "p_knha_trunc": p_val, "Q": 0.0, "Q_p": 1.0,
            "I2_pct": 0.0, "I2_dl_pct": 0.0, "tau2": 0.0, "knha_q_scale": 1.0,
        }

    w_fe = 1.0 / v
    z_fe = float(np.sum(w_fe * z) / np.sum(w_fe))
    Q = float(np.sum(w_fe * (z - z_fe) ** 2))
    Q_p = float(stats.chi2.sf(Q, df=k - 1))
    s2_typ = float((k - 1) * np.sum(w_fe) / (np.sum(w_fe) ** 2 - np.sum(w_fe ** 2)))

    def _neg_reml_ll(tau2: float) -> float:
        vi = v + tau2
        wi = 1.0 / vi
        sw = np.sum(wi)
        mu = np.sum(wi * z) / sw
        return 0.5 * (float(np.sum(np.log(vi))) + math.log(float(sw)) + float(np.sum(wi * (z - mu) ** 2)))

    max_t2 = max(10.0 * float(np.var(z, ddof=1)), 2.0)
    grid = np.concatenate([[0.0], np.geomspace(1e-8, max_t2, 200)])
    best_idx = int(np.argmin([_neg_reml_ll(t) for t in grid]))
    lo_b = 0.0 if best_idx == 0 else float(grid[best_idx - 1])
    hi_b = float(grid[min(best_idx + 1, len(grid) - 1)])
    opt = optimize.minimize_scalar(_neg_reml_ll, bounds=(lo_b, hi_b), method="bounded", options={"xatol": 1e-13})
    tau2_reml = float(opt.x) if opt.fun < _neg_reml_ll(0.0) else 0.0
    if tau2_reml < 1e-10:
        tau2_reml = 0.0

    w_re = 1.0 / (v + tau2_reml)
    sw_re = float(np.sum(w_re))
    z_re = float(np.sum(w_re * z) / sw_re)
    v_re = 1.0 / sw_re
    q_kh = float(np.sum(w_re * (z - z_re) ** 2) / (k - 1))
    se_knha = math.sqrt(max(q_kh, 1e-12) * v_re)
    se_knha_trunc = math.sqrt(max(q_kh, 1.0) * v_re)
    t_crit = float(stats.t.ppf(0.975, df=k - 1))
    p_knha = float(2.0 * stats.t.sf(abs(z_re) / se_knha, df=k - 1))
    p_knha_trunc = float(2.0 * stats.t.sf(abs(z_re) / se_knha_trunc, df=k - 1))
    i2_reml = float(100.0 * tau2_reml / (tau2_reml + s2_typ)) if (tau2_reml + s2_typ) > 0 else 0.0
    i2_dl = max(0.0, (Q - (k - 1)) / Q * 100.0) if Q > (k - 1) else 0.0

    return {
        "k": int(k), "n_total": int(np.sum(n_arr)),
        "pooled_rho": float(np.tanh(z_re)),
        "ci_lo": float(np.tanh(z_re - t_crit * se_knha)),
        "ci_hi": float(np.tanh(z_re + t_crit * se_knha)),
        "ci_lo_trunc": float(np.tanh(z_re - t_crit * se_knha_trunc)),
        "ci_hi_trunc": float(np.tanh(z_re + t_crit * se_knha_trunc)),
        "p_knha": p_knha, "p_knha_trunc": p_knha_trunc,
        "z_reml": z_re, "se_knha": se_knha, "knha_q_scale": q_kh,
        "tau2": tau2_reml, "Q": Q, "Q_p": Q_p,
        "I2_pct": i2_reml, "I2_dl_pct": i2_dl,
    }


def permutation_null_coexpression(
    df_multi: pd.DataFrame,
    targets: List[str],
    n_perm: int = 5000,
    seed: int = 20261225,
) -> Dict:
    """
    Within-(cohort, subtype) 5,000-permutation null test including:
      - Primary endpoint: >=2 top-quartile targets
      - Direct permutation test of target-count variance (dispersion ratio = obs_var / null_var)
      - Full 0..6 observed vs null count distribution
      - Holm-Bonferroni adjustment across secondary endpoints
      - Known-subtype sensitivity excluding the 4 Other/Unknown tumors (n=373)
    """
    pcols = [f"{g}_pct" for g in targets]
    sub = df_multi.dropna(subset=pcols).copy().reset_index(drop=True)
    sub["subtype_clean"] = sub["subtype"].fillna("Other/Unknown").astype(str)
    H = (sub[pcols].to_numpy(dtype=float) >= 75.0).astype(int)
    obs_counts = H.sum(axis=1)

    obs_ge1 = float(np.mean(obs_counts >= 1))
    obs_ge2 = float(np.mean(obs_counts >= 2))
    obs_ge3 = float(np.mean(obs_counts >= 3))
    obs_0 = float(np.mean(obs_counts == 0))
    obs_var = float(np.var(obs_counts, ddof=1))

    strata_meta = []
    strata = []
    for (co, st), grp in sub.groupby(["cohort", "subtype_clean"], sort=True):
        strata.append(grp.index.to_numpy())
        strata_meta.append({"cohort": str(co), "subtype": str(st), "n": int(len(grp))})

    rng = np.random.default_rng(seed)
    perm_ge1 = np.empty(n_perm, dtype=float)
    perm_ge2 = np.empty(n_perm, dtype=float)
    perm_ge3 = np.empty(n_perm, dtype=float)
    perm_0 = np.empty(n_perm, dtype=float)
    perm_var = np.empty(n_perm, dtype=float)
    perm_dist_mat = np.zeros((n_perm, len(targets) + 1), dtype=float)

    for b in range(n_perm):
        Hp = H.copy()
        for idx in strata:
            if len(idx) <= 1:
                continue
            for j in range(len(targets)):
                Hp[idx, j] = rng.permutation(Hp[idx, j])
        s = Hp.sum(axis=1)
        perm_ge1[b] = np.mean(s >= 1)
        perm_ge2[b] = np.mean(s >= 2)
        perm_ge3[b] = np.mean(s >= 3)
        perm_0[b] = np.mean(s == 0)
        perm_var[b] = np.var(s, ddof=1)
        for k in range(len(targets) + 1):
            perm_dist_mat[b, k] = np.mean(s == k)

    p_ge2_one = float((1 + np.sum(perm_ge2 >= obs_ge2)) / (n_perm + 1))
    p_ge2_two = float((1 + np.sum(np.abs(perm_ge2 - perm_ge2.mean()) >= abs(obs_ge2 - perm_ge2.mean()))) / (n_perm + 1))
    p_0_one = float((1 + np.sum(perm_0 >= obs_0)) / (n_perm + 1))
    p_ge3_one = float((1 + np.sum(perm_ge3 >= obs_ge3)) / (n_perm + 1))
    p_var_one = float((1 + np.sum(perm_var >= obs_var)) / (n_perm + 1))

    # Subtype-specific & known-subtype-only (n=373) sensitivity
    by_subtype = {}
    for st in ["HR+/HER2-", "HER2+", "TNBC"]:
        st_sub = sub[sub["subtype_clean"] == st].reset_index(drop=True)
        Hs = (st_sub[pcols].to_numpy(dtype=float) >= 75.0).astype(int)
        og2 = float(np.mean(Hs.sum(axis=1) >= 2))
        s_strata = [g.index.to_numpy() for _, g in st_sub.groupby("cohort")]
        pg2 = np.empty(n_perm, dtype=float)
        for b in range(n_perm):
            Hsp = Hs.copy()
            for idx in s_strata:
                if len(idx) <= 1: continue
                for j in range(len(targets)):
                    Hsp[idx, j] = rng.permutation(Hsp[idx, j])
            pg2[b] = np.mean(Hsp.sum(axis=1) >= 2)
        by_subtype[st] = {
            "n": int(len(st_sub)), "obs_ge2_pct": round(og2 * 100.0, 2),
            "null_ge2_mean_pct": round(float(pg2.mean() * 100.0), 2),
            "null_ge2_sd_pct": round(float(pg2.std() * 100.0), 2),
            "p_one_sided": float((1 + np.sum(pg2 >= og2)) / (n_perm + 1)),
        }

    # Known-subtype sensitivity excluding Other/Unknown (n=373)
    kn = sub[sub["subtype_clean"].isin(["HR+/HER2-", "HER2+", "TNBC"])].reset_index(drop=True)
    Hkn = (kn[pcols].to_numpy(dtype=float) >= 75.0).astype(int)
    kn_cnt = Hkn.sum(axis=1)
    kn_strata = [g.index.to_numpy() for _, g in kn.groupby(["cohort", "subtype_clean"])]
    kn_ge2 = np.empty(n_perm, dtype=float); kn_0 = np.empty(n_perm, dtype=float); kn_var = np.empty(n_perm, dtype=float)
    for b in range(n_perm):
        Hp = Hkn.copy()
        for idx in kn_strata:
            if len(idx) <= 1: continue
            for j in range(len(targets)):
                Hp[idx, j] = rng.permutation(Hp[idx, j])
        s = Hp.sum(axis=1)
        kn_ge2[b] = np.mean(s >= 2); kn_0[b] = np.mean(s == 0); kn_var[b] = np.var(s, ddof=1)
    known_sub_sens = {
        "n": int(len(kn)), "n_excluded_unknown": int(len(sub) - len(kn)), "n_strata": int(len(kn_strata)),
        "obs_ge2_pct": round(float(np.mean(kn_cnt >= 2) * 100.0), 2),
        "null_ge2_mean_pct": round(float(kn_ge2.mean() * 100.0), 2),
        "p_ge2_one_sided": round(float((1 + np.sum(kn_ge2 >= np.mean(kn_cnt >= 2))) / (n_perm + 1)), 4),
        "obs_0_pct": round(float(np.mean(kn_cnt == 0) * 100.0), 2),
        "null_0_mean_pct": round(float(kn_0.mean() * 100.0), 2),
        "p_0_one_sided": round(float((1 + np.sum(kn_0 >= np.mean(kn_cnt == 0))) / (n_perm + 1)), 4),
        "obs_var": round(float(np.var(kn_cnt, ddof=1)), 4),
        "null_var_mean": round(float(kn_var.mean()), 4),
        "p_var_one_sided": round(float((1 + np.sum(kn_var >= np.var(kn_cnt, ddof=1))) / (n_perm + 1)), 4),
    }

    # Holm-Bonferroni adjustment across the 6 secondary endpoints (0-target, >=3-target, variance, 3 subtypes)
    sec_names = ["zero_targets", "ge3_targets", "count_variance", "subtype_HRpos", "subtype_HER2pos", "subtype_TNBC"]
    sec_raw_p = [p_0_one, p_ge3_one, p_var_one, by_subtype["HR+/HER2-"]["p_one_sided"], by_subtype["HER2+"]["p_one_sided"], by_subtype["TNBC"]["p_one_sided"]]
    sec_holm = dict(zip(sec_names, holm_adjust(sec_raw_p)))
    for st in by_subtype:
        by_subtype[st]["p_one_sided"] = round(by_subtype[st]["p_one_sided"], 4)

    return {
        "n_complete_6targets": int(len(sub)), "n_permutations": int(n_perm), "seed": int(seed),
        "strata_count": int(len(strata)), "strata_breakdown": strata_meta,
        "obs_ge2_n": int(np.sum(obs_counts >= 2)), "obs_ge2_pct": round(obs_ge2 * 100.0, 2),
        "null_ge2_mean_pct": round(float(perm_ge2.mean() * 100.0), 2),
        "null_ge2_sd_pct": round(float(perm_ge2.std() * 100.0), 2),
        "null_ge2_ci95_pct": [round(float(np.percentile(perm_ge2, 2.5) * 100.0), 2), round(float(np.percentile(perm_ge2, 97.5) * 100.0), 2)],
        "p_ge2_one_sided": round(p_ge2_one, 4), "p_ge2_two_sided": round(p_ge2_two, 4),
        "obs_ge1_pct": round(obs_ge1 * 100.0, 2), "null_ge1_mean_pct": round(float(perm_ge1.mean() * 100.0), 2),
        "obs_0_n": int(np.sum(obs_counts == 0)), "obs_0_pct": round(obs_0 * 100.0, 2),
        "null_0_mean_pct": round(float(perm_0.mean() * 100.0), 2), "p_0_one_sided": round(p_0_one, 4),
        "obs_ge3_n": int(np.sum(obs_counts >= 3)), "obs_ge3_pct": round(obs_ge3 * 100.0, 2),
        "null_ge3_mean_pct": round(float(perm_ge3.mean() * 100.0), 2), "p_ge3_one_sided": round(p_ge3_one, 4),
        "obs_count_variance": round(obs_var, 4), "null_count_variance_mean": round(float(perm_var.mean()), 4),
        "variance_ratio": round(float(obs_var / max(float(perm_var.mean()), 1e-8)), 4),
        "p_variance_one_sided": round(p_var_one, 4),
        "secondary_holm_adjusted_p": sec_holm,
        "obs_count_dist_n": {str(k): int(np.sum(obs_counts == k)) for k in range(len(targets) + 1)},
        "obs_count_dist_pct": {str(k): round(float(np.mean(obs_counts == k) * 100.0), 2) for k in range(len(targets) + 1)},
        "null_count_dist_mean_pct": {str(k): round(float(perm_dist_mat[:, k].mean() * 100.0), 2) for k in range(len(targets) + 1)},
        "null_count_dist_sd_pct": {str(k): round(float(perm_dist_mat[:, k].std() * 100.0), 2) for k in range(len(targets) + 1)},
        "by_subtype": by_subtype,
        "known_subtype_n373_sensitivity": known_sub_sens,
        "_perm_ge2_samples": perm_ge2,
    }
