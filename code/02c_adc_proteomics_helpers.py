#!/usr/bin/env python3
"""
Multi-Target ADC Proteogenomic Helper Routines.
Provides within-cohort Spearman background distributions, partial Spearman correlations,
binary top-quartile triage misclassification metrics, and supplementary Fisher-z random-effects
helper functions used alongside primary REML+KNHA meta-analysis in code/stats_core.py.
"""
import hashlib
import importlib.util
import json
import math
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.metrics import cohen_kappa_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import LeaveOneOut

warnings.filterwarnings("ignore")

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

_ldr_spec = importlib.util.spec_from_file_location(
    "adc_cohort_loaders_mod", CODE_DIR / "02b_adc_cohort_loaders.py"
)
_ldr_mod = importlib.util.module_from_spec(_ldr_spec)
_ldr_spec.loader.exec_module(_ldr_mod)

ADC_TARGETS = _ldr_mod.ADC_TARGETS
IMMUNE_GENES = _ldr_mod.IMMUNE_GENES
LYSOSOMAL_GENES = _ldr_mod.LYSOSOMAL_GENES
MICROTUBULE_GENES = _ldr_mod.MICROTUBULE_GENES
NEG_CONTROLS = _ldr_mod.NEG_CONTROLS
POS_CONTROLS = _ldr_mod.POS_CONTROLS
STROMA_GENES = _ldr_mod.STROMA_GENES
TARGET_DISPLAY = _ldr_mod.TARGET_DISPLAY
TOP1_GENES = _ldr_mod.TOP1_GENES
load_apollo_brca = _ldr_mod.load_apollo_brca
load_calgb40601 = _ldr_mod.load_calgb40601
load_cptac_prospective = _ldr_mod.load_cptac_prospective
load_depmap_prism_gygi = _ldr_mod.load_depmap_prism_gygi
load_korea_yonsei_pdc000695 = _ldr_mod.load_korea_yonsei_pdc000695
load_population_cohorts = _ldr_mod.load_population_cohorts
load_sweden_johansson = _ldr_mod.load_sweden_johansson
load_taiwan_pdc000461 = _ldr_mod.load_taiwan_pdc000461
load_tcga_cptac_and_rppa = _ldr_mod.load_tcga_cptac_and_rppa
load_uniprot_map = _ldr_mod.load_uniprot_map
robust_mad_z = _ldr_mod.robust_mad_z

REPO_ROOT = CODE_DIR.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
RES_DIR = REPO_ROOT / "results"
VER_DIR = REPO_ROOT / "environment"


def refresh_sha256_manifests():
    """Lock EVERY file in data/raw/ and sync identically to work/06_verification/."""
    files = sorted([
        p for p in RAW_DIR.rglob("*")
        if p.is_file() and p.name not in ("SHA256SUMS.txt", "raw_data_sha256.json", ".DS_Store")
        and not p.name.endswith(".part")
    ])
    lines = []
    manifest = {"total_files": len(files), "total_bytes": 0, "files": {}}
    for fp in files:
        b = fp.read_bytes()
        h = hashlib.sha256(b).hexdigest()
        rel = fp.relative_to(RAW_DIR).as_posix()
        lines.append(f"{h}  {rel}")
        manifest["total_bytes"] += len(b)
        manifest["files"][rel] = {"sha256": h, "bytes": len(b)}
    (RAW_DIR / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    jtxt = json.dumps(manifest, indent=2)
    (RAW_DIR / "raw_data_sha256.json").write_text(jtxt, encoding="utf-8")
    (VER_DIR / "raw_data_sha256.json").write_text(jtxt, encoding="utf-8")
    print(f"[SHA256] Locked {manifest['total_files']} files ({manifest['total_bytes']/1e6:.2f} MB) across 01_raw_data & 06_verification.")
    return manifest


def deming_slope(x: np.ndarray, y: np.ndarray, lam: float = 1.0) -> float:
    """Orthogonal Deming regression slope (error variance ratio lam=1 on standardized mRNA vs Protein)."""
    xm, ym = x - np.mean(x), y - np.mean(y)
    sxx = np.var(xm, ddof=1)
    syy = np.var(ym, ddof=1)
    sxy = np.cov(xm, ym, ddof=1)[0, 1]
    if abs(sxy) < 1e-12:
        return 0.0
    num = (syy - lam * sxx) + math.sqrt((syy - lam * sxx) ** 2 + 4.0 * lam * (sxy ** 2))
    return float(num / (2.0 * sxy))


def dl_meta_fisher_z(rhos: list, ns: list) -> dict:
    """DerSimonian-Laird random-effects meta-analysis on Fisher-z transformed correlations."""
    rhos = np.asarray(rhos, dtype=float)
    ns = np.asarray(ns, dtype=float)
    mask = np.isfinite(rhos) & (ns >= 10)
    rhos, ns = rhos[mask], ns[mask]
    k = len(rhos)
    if k == 0:
        return {"k": 0, "n_total": 0, "pooled_rho": None, "ci_lo": None, "ci_hi": None, "Q": None, "I2_pct": None, "tau2": None}
    z = np.arctanh(np.clip(rhos, -0.99999, 0.99999))
    v = 1.0 / (ns - 3.0)
    if k == 1:
        se = math.sqrt(v[0])
        return {
            "k": 1, "n_total": int(ns[0]),
            "pooled_rho": round(float(np.tanh(z[0])), 4),
            "ci_lo": round(float(np.tanh(z[0] - 1.959963984540054 * se)), 4),
            "ci_hi": round(float(np.tanh(z[0] + 1.959963984540054 * se)), 4),
            "Q": 0.0, "I2_pct": 0.0, "tau2": 0.0,
        }
    w_fe = 1.0 / v
    z_fe = np.sum(w_fe * z) / np.sum(w_fe)
    Q = float(np.sum(w_fe * (z - z_fe) ** 2))
    df_q = k - 1
    C_val = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2 = max(0.0, (Q - df_q) / C_val) if C_val > 0 else 0.0
    w_re = 1.0 / (v + tau2)
    z_re = float(np.sum(w_re * z) / np.sum(w_re))
    se_re = math.sqrt(1.0 / float(np.sum(w_re)))
    i2 = max(0.0, (Q - df_q) / Q * 100.0) if Q > df_q else 0.0
    return {
        "k": int(k),
        "n_total": int(np.sum(ns)),
        "pooled_rho": round(float(np.tanh(z_re)), 4),
        "ci_lo": round(float(np.tanh(z_re - 1.959963984540054 * se_re)), 4),
        "ci_hi": round(float(np.tanh(z_re + 1.959963984540054 * se_re)), 4),
        "Q": round(Q, 4),
        "I2_pct": round(i2, 2),
        "tau2": round(tau2, 5),
    }


def partial_spearman(x: np.ndarray, y: np.ndarray, covs: np.ndarray) -> tuple:
    """Rank-based partial Spearman correlation adjusting for continuous covariate matrix covs."""
    ok = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(covs), axis=1)
    if ok.sum() < covs.shape[1] + 6:
        return (np.nan, np.nan, int(ok.sum()))
    rx = stats.rankdata(x[ok])
    ry = stats.rankdata(y[ok])
    Z = np.column_stack([np.ones(ok.sum())] + [stats.rankdata(covs[ok, j]) for j in range(covs.shape[1])])
    bx, _, _, _ = np.linalg.lstsq(Z, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(Z, ry, rcond=None)
    res_x = rx - Z @ bx
    res_y = ry - Z @ by
    r, p = stats.pearsonr(res_x, res_y)
    return (float(r), float(p), int(ok.sum()))


def binary_misclass_metrics(mrna: np.ndarray, prot: np.ndarray, mode: str = "top25") -> dict:
    """Compute STARD diagnostic calibration metrics treating MS protein as gold standard and mRNA as proxy."""
    ok = np.isfinite(mrna) & np.isfinite(prot)
    m, p = mrna[ok], prot[ok]
    n = len(m)
    if n < 12:
        return {"n": n, "kappa": None, "sens": None, "spec": None, "ppv": None, "fdr_fp_among_mrna_hi": None, "fnr_missed_prot_hi": None, "overall_misclass_pct": None}
    if mode == "top25":
        m_hi = (m >= np.percentile(m, 75)).astype(int)
        p_hi = (p >= np.percentile(p, 75)).astype(int)
    elif mode == "top50":
        m_hi = (m >= np.percentile(m, 50)).astype(int)
        p_hi = (p >= np.percentile(p, 50)).astype(int)
    elif mode == "gmm":
        def _gmm_hi(v):
            gm = GaussianMixture(n_components=2, random_state=42, n_init=3).fit(v.reshape(-1, 1))
            hi_c = int(np.argmax(gm.means_.ravel()))
            return (gm.predict(v.reshape(-1, 1)) == hi_c).astype(int)
        m_hi = _gmm_hi(m)
        p_hi = _gmm_hi(p)
    else:
        raise ValueError(mode)

    tp = int(((m_hi == 1) & (p_hi == 1)).sum())
    fp = int(((m_hi == 1) & (p_hi == 0)).sum())
    fn = int(((m_hi == 0) & (p_hi == 1)).sum())
    tn = int(((m_hi == 0) & (p_hi == 0)).sum())
    sens = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    ppv = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    kap = float(cohen_kappa_score(p_hi, m_hi)) if len(np.unique(p_hi)) > 1 and len(np.unique(m_hi)) > 1 else np.nan
    return {
        "n": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "kappa": round(kap, 4) if np.isfinite(kap) else None,
        "sens_pct": round(sens * 100, 2) if np.isfinite(sens) else None,
        "spec_pct": round(spec * 100, 2) if np.isfinite(spec) else None,
        "ppv_pct": round(ppv * 100, 2) if np.isfinite(ppv) else None,
        "fdr_fp_among_mrna_hi_pct": round((1.0 - ppv) * 100, 2) if np.isfinite(ppv) else None,
        "fnr_missed_prot_hi_pct": round((1.0 - sens) * 100, 2) if np.isfinite(sens) else None,
        "overall_misclass_pct": round((fp + fn) / n * 100, 2),
    }


def compute_bg_rho_vector(bg_prot: pd.DataFrame, bg_rna: pd.DataFrame, min_n: int = 20) -> pd.Series:
    """Vectorized fast Spearman rho across all shared background genes for exact proteome-wide CDF."""
    common_g = sorted(set(bg_prot.index) & set(bg_rna.index))
    common_s = sorted(set(bg_prot.columns) & set(bg_rna.columns))
    P = bg_prot.loc[common_g, common_s].to_numpy(dtype=float)
    R = bg_rna.loc[common_g, common_s].to_numpy(dtype=float)
    out = {}
    for i, g in enumerate(common_g):
        ok = np.isfinite(P[i]) & np.isfinite(R[i])
        if ok.sum() >= min_n:
            pv, rv = P[i, ok], R[i, ok]
            if np.std(pv) > 1e-9 and np.std(rv) > 1e-9:
                out[g] = float(stats.spearmanr(rv, pv).statistic)
    return pd.Series(out)


def main():
    print("=" * 80)
    print("SIX-TARGET ADC PROTEOGENOMIC MODULE (ADC6) — FULL 5-MODULE PROTEOGENOMIC & PHARMACOGENOMIC ANALYSIS")
    print("=" * 80)

    sha_manifest = refresh_sha256_manifests()
    u2g = load_uniprot_map(RAW_DIR)

    # Load ALL 7 clinical MS cohorts + TCGA RPPA + SCAN-B/METABRIC + Gygi/DepMap/PRISM
    print("\n[LOAD] Loading 7 Multi-Continental Clinical MS Cohorts + Population & Cell-Line Compendia...")
    cptac = load_cptac_prospective(RAW_DIR)
    tcga = load_tcga_cptac_and_rppa(RAW_DIR)
    calgb = load_calgb40601(RAW_DIR)
    apollo = load_apollo_brca(RAW_DIR)
    taiwan = load_taiwan_pdc000461(RAW_DIR, u2g)
    korea = load_korea_yonsei_pdc000695(RAW_DIR, u2g)
    sweden = load_sweden_johansson(RAW_DIR)
    pops = load_population_cohorts(RAW_DIR)
    cell = load_depmap_prism_gygi(RAW_DIR)

    ms_cohorts = [cptac, tcga, calgb, apollo, taiwan, korea, sweden]

    # Inventory summary
    inventory = []
    total_ms_patients = 0
    total_paired_ms_rna = 0
    for c in ms_cohorts:
        n_ms = c["prot"].shape[1]
        total_ms_patients += n_ms
        if c["name"] == "Sweden_Oslo2_EU":
            n_pair = n_ms
        elif c["has_rna"]:
            n_pair = len(c.get("paired_ids", c["prot"].columns))
        else:
            n_pair = 0
        total_paired_ms_rna += n_pair
        sub_vc = c["clin"]["subtype"].value_counts().to_dict()
        cov6 = {g: int(c["prot"].loc[g].notna().sum()) if g in c["prot"].index else 0 for g in ADC_TARGETS}
        inventory.append({
            "cohort": c["name"], "pdc_id": c["pdc_id"], "region": c["region"], "ancestry": c["ancestry_group"],
            "n_ms_unique": int(n_ms), "n_paired_ms_rna": int(n_pair),
            "n_hr_pos": int(sub_vc.get("HR+/HER2-", 0)), "n_her2_pos": int(sub_vc.get("HER2+", 0)),
            "n_tnbc": int(sub_vc.get("TNBC", 0)), "target_coverage": cov6,
        })
        print(f"  {c['name']:26s} | MS={n_ms:3d} | Paired={n_pair:3d} | Subtypes={sub_vc} | 6-Targets={list(cov6.values())}")
    print(f"  TOTAL CLINICAL MS COHORTS: 7 | Unique Tumors={total_ms_patients} | Paired MS+RNA={total_paired_ms_rna}")

    # =========================================================================
    # MODULE 1: PROTEOME-WIDE mRNA-TO-PROTEIN DECOUPLING CALIBRATION & DL META
    # =========================================================================
    print("\n[MODULE 1] Proteome-Wide mRNA-to-Protein Calibration & DerSimonian-Laird Meta-Analysis...")
    bg_rhos = {}
    bg_rhos["CPTAC_Prospective_US"] = compute_bg_rho_vector(cptac["bg_prot"], cptac["bg_rna"], min_n=50)
    bg_rhos["CPTAC_TCGA_US"] = compute_bg_rho_vector(tcga["bg_prot"], tcga["bg_rna"], min_n=50)
    bg_rhos["CALGB40601_US"] = compute_bg_rho_vector(calgb["bg_prot"], calgb["bg_rna"], min_n=20)
    bg_rhos["Taiwan_AcademiaSinica_EA"] = compute_bg_rho_vector(taiwan["bg_prot"], taiwan["bg_rna"], min_n=50)
    bg_rhos["Sweden_Oslo2_EU"] = sweden["official_mrna_prot_rho"]
    # Pure tumor cell line Gygi CCLE x DepMap 24Q4 proteome-wide background
    ccle_common_s = sorted(set(cell["gygi_prot"].columns) & set(cell["depmap_rna"].columns))
    bg_rhos["Gygi_CCLE_Breast_Lines"] = compute_bg_rho_vector(cell["gygi_prot"][ccle_common_s], cell["depmap_rna"][ccle_common_s], min_n=15)

    for k, s in bg_rhos.items():
        print(f"  Background CDF [{k:26s}]: {len(s):5d} genes, median rho={s.median():.3f}, IQR=({s.quantile(0.25):.3f}–{s.quantile(0.75):.3f})")

    bench_genes = ADC_TARGETS + POS_CONTROLS + NEG_CONTROLS
    per_cohort_rows = []
    paired_cohorts_raw = [
        ("CPTAC_Prospective_US", "clinical_ms", "West", cptac["prot"], cptac["rna"]),
        ("CPTAC_TCGA_US", "clinical_ms", "West", tcga["prot"], tcga["rna"]),
        ("CALGB40601_US", "clinical_ms", "West", calgb["prot"][calgb["paired_ids"]], calgb["rna"][calgb["paired_ids"]]),
        ("Taiwan_AcademiaSinica_EA", "clinical_ms", "East Asia", taiwan["prot"][taiwan["paired_ids"]], taiwan["rna"][taiwan["paired_ids"]]),
    ]

    for cname, ctype, anc, P_df, R_df in paired_cohorts_raw:
        bg_s = bg_rhos[cname]
        for g in bench_genes:
            role = "ADC_Target" if g in ADC_TARGETS else ("Pos_Control" if g in POS_CONTROLS else "Neg_Control")
            if g not in P_df.index or g not in R_df.index:
                continue
            pv = P_df.loc[g].to_numpy(dtype=float)
            rv = R_df.loc[g].to_numpy(dtype=float)
            ok = np.isfinite(pv) & np.isfinite(rv)
            n = int(ok.sum())
            if n < 12:
                continue
            rho, p_sp = stats.spearmanr(rv[ok], pv[ok])
            pr, _ = stats.pearsonr(rv[ok], pv[ok])
            # Deming slope on within-cohort Z-scored mRNA vs MS protein
            rz = (rv[ok] - np.mean(rv[ok])) / (np.std(rv[ok], ddof=1) + 1e-12)
            pz = (pv[ok] - np.mean(pv[ok])) / (np.std(pv[ok], ddof=1) + 1e-12)
            d_slp = deming_slope(rz, pz, lam=1.0)
            pct = float((bg_s <= rho).mean() * 100.0)
            m25 = binary_misclass_metrics(rv[ok], pv[ok], "top25")
            m50 = binary_misclass_metrics(rv[ok], pv[ok], "top50")
            per_cohort_rows.append({
                "cohort": cname, "cohort_type": ctype, "ancestry": anc, "gene": g, "role": role,
                "n_paired": n, "spearman_rho": round(float(rho), 4), "spearman_p": float(p_sp),
                "pearson_r": round(float(pr), 4), "deming_slope_z": round(float(d_slp), 4),
                "proteome_pct_rank": round(pct, 2), "bg_n_genes": int(len(bg_s)),
                "kappa_top25": m25["kappa"], "fdr_fp_top25_pct": m25["fdr_fp_among_mrna_hi_pct"],
                "fnr_top25_pct": m25["fnr_missed_prot_hi_pct"], "misclass_top25_pct": m25["overall_misclass_pct"],
                "kappa_top50": m50["kappa"], "fdr_fp_top50_pct": m50["fdr_fp_among_mrna_hi_pct"],
                "fnr_top50_pct": m50["fnr_missed_prot_hi_pct"], "misclass_top50_pct": m50["overall_misclass_pct"],
            })

    # Add Sweden Oslo2 (n=45 official 9,856-gene Spearman rho table!)
    sw_s = sweden["official_mrna_prot_rho"]
    for g in bench_genes:
        role = "ADC_Target" if g in ADC_TARGETS else ("Pos_Control" if g in POS_CONTROLS else "Neg_Control")
        if g in sw_s.index:
            rho = float(sw_s.loc[g])
            pct = float((sw_s <= rho).mean() * 100.0)
            per_cohort_rows.append({
                "cohort": "Sweden_Oslo2_EU", "cohort_type": "clinical_ms", "ancestry": "West", "gene": g, "role": role,
                "n_paired": 45, "spearman_rho": round(rho, 4), "spearman_p": np.nan,
                "pearson_r": np.nan, "deming_slope_z": np.nan,
                "proteome_pct_rank": round(pct, 2), "bg_n_genes": int(len(sw_s)),
                "kappa_top25": None, "fdr_fp_top25_pct": None, "fnr_top25_pct": None, "misclass_top25_pct": None,
                "kappa_top50": None, "fdr_fp_top50_pct": None, "fnr_top50_pct": None, "misclass_top50_pct": None,
            })

    # Add Pure-Tumor-Cell Gygi CCLE x DepMap 24Q4 (zero stroma!)
    ccle_bg = bg_rhos["Gygi_CCLE_Breast_Lines"]
    for g in bench_genes:
        role = "ADC_Target" if g in ADC_TARGETS else ("Pos_Control" if g in POS_CONTROLS else "Neg_Control")
        if g in cell["gygi_prot"].index and g in cell["depmap_rna"].index:
            pv = cell["gygi_prot"].loc[g, ccle_common_s].to_numpy(dtype=float)
            rv = cell["depmap_rna"].loc[g, ccle_common_s].to_numpy(dtype=float)
            ok = np.isfinite(pv) & np.isfinite(rv)
            if ok.sum() >= 12:
                rho, p_sp = stats.spearmanr(rv[ok], pv[ok])
                pr, _ = stats.pearsonr(rv[ok], pv[ok])
                pct = float((ccle_bg <= rho).mean() * 100.0)
                m25 = binary_misclass_metrics(rv[ok], pv[ok], "top25")
                per_cohort_rows.append({
                    "cohort": "Gygi_CCLE_Breast_Lines", "cohort_type": "cell_line_ms", "ancestry": "CellLine", "gene": g, "role": role,
                    "n_paired": int(ok.sum()), "spearman_rho": round(float(rho), 4), "spearman_p": float(p_sp),
                    "pearson_r": round(float(pr), 4), "deming_slope_z": np.nan,
                    "proteome_pct_rank": round(pct, 2), "bg_n_genes": int(len(ccle_bg)),
                    "kappa_top25": m25["kappa"], "fdr_fp_top25_pct": m25["fdr_fp_among_mrna_hi_pct"],
                    "fnr_top25_pct": m25["fnr_missed_prot_hi_pct"], "misclass_top25_pct": m25["overall_misclass_pct"],
                    "kappa_top50": None, "fdr_fp_top50_pct": None, "fnr_top50_pct": None, "misclass_top50_pct": None,
                })

    # Add TCGA RPPA Orthogonal Antibody Verification (n=876 for ERBB2, ERBB3, ESR1, PGR, GATA3!)
    for g in ["ERBB2", "ERBB3", "ESR1", "PGR", "GATA3"]:
        if g in tcga["rppa_prot"].index and g in tcga["rppa_rna"].index:
            pv = tcga["rppa_prot"].loc[g].to_numpy(dtype=float)
            rv = tcga["rppa_rna"].loc[g].to_numpy(dtype=float)
            ok = np.isfinite(pv) & np.isfinite(rv)
            rho, p_sp = stats.spearmanr(rv[ok], pv[ok])
            pr, _ = stats.pearsonr(rv[ok], pv[ok])
            m25 = binary_misclass_metrics(rv[ok], pv[ok], "top25")
            m50 = binary_misclass_metrics(rv[ok], pv[ok], "top50")
            per_cohort_rows.append({
                "cohort": "TCGA_RPPA_Antibody", "cohort_type": "clinical_rppa", "ancestry": "West", "gene": g,
                "role": "ADC_Target" if g in ADC_TARGETS else "Pos_Control",
                "n_paired": int(ok.sum()), "spearman_rho": round(float(rho), 4), "spearman_p": float(p_sp),
                "pearson_r": round(float(pr), 4), "deming_slope_z": np.nan,
                "proteome_pct_rank": np.nan, "bg_n_genes": 0,
                "kappa_top25": m25["kappa"], "fdr_fp_top25_pct": m25["fdr_fp_among_mrna_hi_pct"],
                "fnr_top25_pct": m25["fnr_missed_prot_hi_pct"], "misclass_top25_pct": m25["overall_misclass_pct"],
                "kappa_top50": m50["kappa"], "fdr_fp_top50_pct": m50["fdr_fp_among_mrna_hi_pct"],
                "fnr_top50_pct": m50["fnr_missed_prot_hi_pct"], "misclass_top50_pct": m50["overall_misclass_pct"],
            })

    pc_df = pd.DataFrame(per_cohort_rows)
    pc_df.to_csv(RES_DIR / "module1_per_cohort_mrna_prot.csv", index=False)

    # DerSimonian-Laird Random-Effects Meta-Analysis across the 5 Clinical MS Cohorts!
    clin_pc = pc_df[pc_df["cohort_type"] == "clinical_ms"]
    meta_summary = {}
    for g in bench_genes:
        sub = clin_pc[clin_pc["gene"] == g]
        if len(sub) < 2:
            continue
        dl = dl_meta_fisher_z(sub["spearman_rho"].tolist(), sub["n_paired"].tolist())
        # Also West-only (4 cohorts) vs East Asia (Taiwan)
        sub_w = sub[sub["ancestry"] == "West"]
        sub_ea = sub[sub["ancestry"] == "East Asia"]
        dl_w = dl_meta_fisher_z(sub_w["spearman_rho"].tolist(), sub_w["n_paired"].tolist())
        ea_rho = float(sub_ea["spearman_rho"].iloc[0]) if len(sub_ea) else None
        ccle_sub = pc_df[(pc_df["cohort"] == "Gygi_CCLE_Breast_Lines") & (pc_df["gene"] == g)]
        ccle_rho = float(ccle_sub["spearman_rho"].iloc[0]) if len(ccle_sub) else None
        ccle_n = int(ccle_sub["n_paired"].iloc[0]) if len(ccle_sub) else 0
        # Pooled top-25% & top-50% misclassification weighted by sample size across the 4 patient-level paired MS cohorts
        sub_m = sub.dropna(subset=["kappa_top25"])
        w_n = sub_m["n_paired"].to_numpy(dtype=float)
        def _wavg(col):
            vals = sub_m[col].to_numpy(dtype=float)
            ok = np.isfinite(vals)
            return round(float(np.sum(vals[ok] * w_n[ok]) / np.sum(w_n[ok])), 2) if ok.any() else None

        meta_summary[g] = {
            "role": sub["role"].iloc[0],
            "display": TARGET_DISPLAY.get(g, g),
            **dl,
            "mean_proteome_pct_rank": round(float(sub["proteome_pct_rank"].mean()), 1),
            "mean_deming_slope_z": round(float(sub["deming_slope_z"].dropna().mean()), 3) if sub["deming_slope_z"].notna().any() else None,
            "west_meta_rho": dl_w["pooled_rho"],
            "east_asia_taiwan_rho": round(ea_rho, 4) if ea_rho is not None else None,
            "ccle_zero_stroma_rho": round(ccle_rho, 4) if ccle_rho is not None else None,
            "ccle_n": ccle_n,
            "weighted_kappa_top25": round(float(np.sum(sub_m["kappa_top25"].to_numpy(dtype=float) * w_n) / np.sum(w_n)), 3) if len(sub_m) else None,
            "weighted_fdr_fp_top25_pct": _wavg("fdr_fp_top25_pct"),
            "weighted_fnr_top25_pct": _wavg("fnr_top25_pct"),
            "weighted_misclass_top25_pct": _wavg("misclass_top25_pct"),
            "weighted_kappa_top50": round(float(np.sum(sub_m["kappa_top50"].to_numpy(dtype=float) * w_n) / np.sum(w_n)), 3) if len(sub_m) else None,
            "weighted_fdr_fp_top50_pct": _wavg("fdr_fp_top50_pct"),
            "weighted_fnr_top50_pct": _wavg("fnr_top50_pct"),
            "weighted_misclass_top50_pct": _wavg("misclass_top50_pct"),
        }

    print("\n  --- 6 Clinical ADC Targets DerSimonian-Laird Pooled Meta-Correlation (5 Clinical MS Cohorts) ---")
    for g in sorted(ADC_TARGETS, key=lambda x: meta_summary[x]["pooled_rho"], reverse=True):
        ms_g = meta_summary[g]
        print(f"    {g:10s} | meta-rho={ms_g['pooled_rho']:.3f} ({ms_g['ci_lo']:.3f}–{ms_g['ci_hi']:.3f}, I2={ms_g['I2_pct']:.1f}%) | pct={ms_g['mean_proteome_pct_rank']:.1f}% | West={ms_g['west_meta_rho']:.3f} vs EA={ms_g['east_asia_taiwan_rho']:.3f} | CCLE(0-stroma)={ms_g['ccle_zero_stroma_rho']} | Top25% FP={ms_g['weighted_fdr_fp_top25_pct']}% FNR={ms_g['weighted_fnr_top25_pct']}% k={ms_g['weighted_kappa_top25']}")

    # East Asia vs West rank concordance across the full 20-gene benchmark panel & 6 ADC targets
    ew_genes = [g for g in bench_genes if g in meta_summary and meta_summary[g]["west_meta_rho"] is not None and meta_summary[g]["east_asia_taiwan_rho"] is not None]
    ew_rho_all, ew_p_all = stats.spearmanr([meta_summary[g]["west_meta_rho"] for g in ew_genes], [meta_summary[g]["east_asia_taiwan_rho"] for g in ew_genes])
    ew_rho_6, ew_p_6 = stats.spearmanr([meta_summary[g]["west_meta_rho"] for g in ADC_TARGETS], [meta_summary[g]["east_asia_taiwan_rho"] for g in ADC_TARGETS])
    print(f"  East Asia vs West Rank Concordance: 20-gene panel rho={ew_rho_all:.3f} (p={ew_p_all:.2e}); 6 ADC targets rho={ew_rho_6:.3f} (p={ew_p_6:.3f})")

    # =========================================================================
    # MODULE 2: SUBTYPE MISCLASSIFICATION + MECHANISTIC DRIVERS & PRE-ANALYTICAL AUDIT
    # =========================================================================
    print("\n[MODULE 2] Subtype Misclassification, CNA Buffering, Purity/Stroma Confounding & Cold Ischemia...")
    # 2A. Subtype-stratified misclassification & mRNA-protein rho across CPTAC + TCGA-MS + Taiwan (all 3 subtypes!)
    subtype_decoupling = {}
    for sub_nm in ["HR+/HER2-", "HER2+", "TNBC"]:
        subtype_decoupling[sub_nm] = {}
        for g in ADC_TARGETS:
            rhos_s, ns_s, fp_list, fn_list, kap_list, n_w = [], [], [], [], [], []
            for cname, cobj in [("CPTAC", cptac), ("TCGA_MS", tcga), ("Taiwan", taiwan)]:
                ids = [s for s in cobj.get("paired_ids", cobj["prot"].columns) if cobj["clin"].loc[s, "subtype"] == sub_nm]
                if len(ids) < 10 or g not in cobj["prot"].index or g not in cobj["rna"].index:
                    continue
                pv = cobj["prot"].loc[g, ids].to_numpy(dtype=float)
                rv = cobj["rna"].loc[g, ids].to_numpy(dtype=float)
                ok = np.isfinite(pv) & np.isfinite(rv)
                if ok.sum() < 10:
                    continue
                rhos_s.append(float(stats.spearmanr(rv[ok], pv[ok]).statistic))
                ns_s.append(int(ok.sum()))
                mm = binary_misclass_metrics(rv[ok], pv[ok], "top25")
                if mm["kappa"] is not None:
                    fp_list.append(mm["fdr_fp_among_mrna_hi_pct"])
                    fn_list.append(mm["fnr_missed_prot_hi_pct"])
                    kap_list.append(mm["kappa"])
                    n_w.append(mm["n"])
            dl_s = dl_meta_fisher_z(rhos_s, ns_s)
            wn = np.asarray(n_w, dtype=float)
            subtype_decoupling[sub_nm][g] = {
                **dl_s,
                "weighted_fp_top25_pct": round(float(np.sum(np.asarray(fp_list) * wn) / np.sum(wn)), 1) if len(wn) else None,
                "weighted_fnr_top25_pct": round(float(np.sum(np.asarray(fn_list) * wn) / np.sum(wn)), 1) if len(wn) else None,
                "weighted_kappa_top25": round(float(np.sum(np.asarray(kap_list) * wn) / np.sum(wn)), 3) if len(wn) else None,
            }

    # Multiverse threshold sensitivity (Top-25% vs Top-50% vs GMM bimodal) in CPTAC + Taiwan + TCGA-MS
    thresh_sensitivity = {}
    for g in ADC_TARGETS:
        thresh_sensitivity[g] = {}
        for mode in ["top25", "top50", "gmm"]:
            kaps, fps, fnrs, ws = [], [], [], []
            for cobj in (cptac, tcga, taiwan):
                ids = cobj.get("paired_ids", cobj["prot"].columns)
                pv = cobj["prot"].loc[g, ids].to_numpy(dtype=float)
                rv = cobj["rna"].loc[g, ids].to_numpy(dtype=float)
                mm = binary_misclass_metrics(rv, pv, mode)
                if mm["kappa"] is not None:
                    kaps.append(mm["kappa"]); fps.append(mm["fdr_fp_among_mrna_hi_pct"]); fnrs.append(mm["fnr_missed_prot_hi_pct"]); ws.append(mm["n"])
            ws_a = np.asarray(ws, dtype=float)
            thresh_sensitivity[g][mode] = {
                "n_total": int(sum(ws)),
                "kappa": round(float(np.sum(np.asarray(kaps) * ws_a) / np.sum(ws_a)), 3),
                "fdr_fp_pct": round(float(np.sum(np.asarray(fps) * ws_a) / np.sum(ws_a)), 1),
                "fnr_pct": round(float(np.sum(np.asarray(fnrs) * ws_a) / np.sum(ws_a)), 1),
            }

    # 2B. Mechanistic Drivers in CPTAC Prospective (n=122): CNA Buffering, ESTIMATE Purity/Stroma/Immune, Cold Ischemia!
    mech_drivers = {}
    clin_cp = cptac["clin"]
    purity = clin_cp["ESTIMATE_TUMORPURITY"].to_numpy(dtype=float)
    stroma = clin_cp["ESTIMATE_STROMAL_SCORE"].to_numpy(dtype=float)
    immune = clin_cp["ESTIMATE_IMMUNE_SCORE"].to_numpy(dtype=float)
    isch = clin_cp["ISCHEMIA_TIME_IN_MINUTES"].to_numpy(dtype=float)

    for g in ADC_TARGETS:
        pv = cptac["prot"].loc[g].to_numpy(dtype=float)
        rv = cptac["rna"].loc[g].to_numpy(dtype=float)
        cv = cptac["cna"].loc[g].to_numpy(dtype=float) if g in cptac["cna"].index else np.full_like(pv, np.nan)
        ok_all = np.isfinite(pv) & np.isfinite(rv)
        raw_rho = float(stats.spearmanr(rv[ok_all], pv[ok_all]).statistic)
        # CNA buffering (CPTAC + TCGA MS)
        ok_c = ok_all & np.isfinite(cv)
        r_cna_rna = float(stats.spearmanr(cv[ok_c], rv[ok_c]).statistic)
        r_cna_prot = float(stats.spearmanr(cv[ok_c], pv[ok_c]).statistic)
        # TCGA CNA buffering too
        tv_p = tcga["prot"].loc[g].to_numpy(dtype=float)
        tv_r = tcga["rna"].loc[g].to_numpy(dtype=float)
        tv_c = tcga["cna"].loc[g].to_numpy(dtype=float)
        ok_tc = np.isfinite(tv_p) & np.isfinite(tv_r) & np.isfinite(tv_c)
        tc_cna_rna = float(stats.spearmanr(tv_c[ok_tc], tv_r[ok_tc]).statistic)
        tc_cna_prot = float(stats.spearmanr(tv_c[ok_tc], tv_p[ok_tc]).statistic)
        # Purity, Stroma, Immune correlations with Protein & mRNA
        ok_p = ok_all & np.isfinite(purity) & np.isfinite(stroma) & np.isfinite(immune)
        r_pur_prot = float(stats.spearmanr(purity[ok_p], pv[ok_p]).statistic)
        r_str_prot = float(stats.spearmanr(stroma[ok_p], pv[ok_p]).statistic)
        r_str_rna = float(stats.spearmanr(stroma[ok_p], rv[ok_p]).statistic)
        r_imm_prot = float(stats.spearmanr(immune[ok_p], pv[ok_p]).statistic)
        # Partial mRNA-Protein correlation adjusting for Purity + Stroma + Immune!
        pr_adj, p_adj, n_adj = partial_spearman(rv, pv, np.column_stack([purity, stroma, immune]))
        # Pre-analytical sensitivity: High Purity (>=0.50), Low Ischemia (<=30 min), High Ischemia (>30 min)
        m_hi_pur = ok_p & (purity >= 0.50)
        m_lo_isc = ok_all & np.isfinite(isch) & (isch <= 30.0)
        m_hi_isc = ok_all & np.isfinite(isch) & (isch > 30.0)
        rho_hi_pur = float(stats.spearmanr(rv[m_hi_pur], pv[m_hi_pur]).statistic) if m_hi_pur.sum() >= 15 else None
        rho_lo_isc = float(stats.spearmanr(rv[m_lo_isc], pv[m_lo_isc]).statistic) if m_lo_isc.sum() >= 15 else None
        rho_hi_isc = float(stats.spearmanr(rv[m_hi_isc], pv[m_hi_isc]).statistic) if m_hi_isc.sum() >= 15 else None
        r_isc_prot = float(stats.spearmanr(isch[ok_all & np.isfinite(isch)], pv[ok_all & np.isfinite(isch)]).statistic)

        mech_drivers[g] = {
            "cptac_raw_rho": round(raw_rho, 4),
            "cptac_purity_stroma_adj_rho": round(pr_adj, 4),
            "cptac_cna_to_mrna_rho": round(r_cna_rna, 4),
            "cptac_cna_to_prot_rho": round(r_cna_prot, 4),
            "cptac_cna_buffering_delta": round(r_cna_rna - r_cna_prot, 4),
            "tcga_cna_to_mrna_rho": round(tc_cna_rna, 4),
            "tcga_cna_to_prot_rho": round(tc_cna_prot, 4),
            "tcga_cna_buffering_delta": round(tc_cna_rna - tc_cna_prot, 4),
            "rho_purity_prot": round(r_pur_prot, 4),
            "rho_stroma_prot": round(r_str_prot, 4),
            "rho_stroma_rna": round(r_str_rna, 4),
            "rho_immune_prot": round(r_imm_prot, 4),
            "rho_ischemia_prot": round(r_isc_prot, 4),
            "sens_high_purity_ge50_n": int(m_hi_pur.sum()),
            "sens_high_purity_ge50_rho": round(rho_hi_pur, 4) if rho_hi_pur is not None else None,
            "sens_low_ischemia_le30_n": int(m_lo_isc.sum()),
            "sens_low_ischemia_le30_rho": round(rho_lo_isc, 4) if rho_lo_isc is not None else None,
            "sens_high_ischemia_gt30_n": int(m_hi_isc.sum()),
            "sens_high_ischemia_gt30_rho": round(rho_hi_isc, 4) if rho_hi_isc is not None else None,
            "ccle_zero_stroma_rho": meta_summary[g]["ccle_zero_stroma_rho"],
        }
        print(f"  Drivers {g:8s} | CNA(R->P)={r_cna_rna:.2f}->{r_cna_prot:.2f} (buf={r_cna_rna-r_cna_prot:+.2f}) | Stroma(R/P)={r_str_rna:+.2f}/{r_str_prot:+.2f} | PurAdj={pr_adj:.3f} | Pur>=50%={rho_hi_pur:.3f} | Isch<=30m={rho_lo_isc:.3f}")

    # =========================================================================
    # MODULE 3: SUBTYPE-SPECIFIC 6-TARGET PROTEIN CO-EXPRESSION & COVERAGE ATLAS
    # =========================================================================
    print("\n[MODULE 3] Subtype-Specific 6-Target Protein Co-Expression & Multi-ADC Coverage (7 Clinical MS Cohorts + SCAN-B/METABRIC)...")
    # Within-cohort MAD-Z matrices for ALL 7 clinical MS cohorts (strictly within-cohort normalization!)
    ms_z_records = []
    for c in ms_cohorts:
        Z = robust_mad_z(c["prot"])
        # Compute within-cohort percentile rank (0-100) for each ADC target
        pct_df = c["prot"].loc[[g for g in ADC_TARGETS if g in c["prot"].index]].rank(axis=1, pct=True) * 100.0
        for sid in c["prot"].columns:
            row = {
                "cohort": c["name"], "ancestry": c["ancestry_group"], "sample_id": sid,
                "subtype": c["clin"].loc[sid, "subtype"] if sid in c["clin"].index else "Other/Unknown",
            }
            for g in ADC_TARGETS:
                row[f"{g}_z"] = float(Z.loc[g, sid]) if g in Z.index and np.isfinite(Z.loc[g, sid]) else np.nan
                row[f"{g}_pct"] = float(pct_df.loc[g, sid]) if g in pct_df.index and np.isfinite(pct_df.loc[g, sid]) else np.nan
            ms_z_records.append(row)
    ms_all_df = pd.DataFrame(ms_z_records)
    ms_all_df.to_csv(RES_DIR / "module3_all7ms_target_profiles.csv", index=False)

    # Subtype-specific 6x6 protein co-expression (DerSimonian-Laird meta-analyzed WITHIN each subtype across ALL cohorts with n>=10!)
    # Cross-subtype pan-breast top-quartile prevalence & multi-ADC coverage strictly restricted to the 4 multi-subtype cohorts
    # (CPTAC, CPTAC-TCGA, Taiwan, Sweden) so single-subtype cohorts (CALGB 40601 100% HER2+, Korea Yonsei 100% TNBC) never distort pan-breast quartiles!
    MULTI_SUBTYPE_COHORTS = {"CPTAC_Prospective_US", "CPTAC_TCGA_US", "Taiwan_AcademiaSinica_EA", "Sweden_Oslo2_EU"}
    ms_multi_df = ms_all_df[ms_all_df["cohort"].isin(MULTI_SUBTYPE_COHORTS)].copy()

    subtype_coexpr = {}
    subtype_coverage = {}
    for sub_nm in ["HR+/HER2-", "HER2+", "TNBC", "All_4MultiSubtype"]:
        sub_df_coex = ms_all_df if sub_nm == "All_4MultiSubtype" else ms_all_df[ms_all_df["subtype"] == sub_nm]
        sub_df_cov = ms_multi_df if sub_nm == "All_4MultiSubtype" else ms_multi_df[ms_multi_df["subtype"] == sub_nm]
        # 6x6 meta-correlation matrix across ALL cohorts with n>=10 in that subtype (keeps CALGB & Korea Yonsei!)
        mat = {}
        for g1 in ADC_TARGETS:
            mat[g1] = {}
            for g2 in ADC_TARGETS:
                if g1 == g2:
                    mat[g1][g2] = 1.0
                    continue
                rs_c, ns_c = [], []
                for cn, grp in sub_df_coex.groupby("cohort"):
                    v1 = grp[f"{g1}_z"].to_numpy(dtype=float)
                    v2 = grp[f"{g2}_z"].to_numpy(dtype=float)
                    ok = np.isfinite(v1) & np.isfinite(v2)
                    if ok.sum() >= 10:
                        rs_c.append(float(stats.spearmanr(v1[ok], v2[ok]).statistic))
                        ns_c.append(int(ok.sum()))
                dl_c = dl_meta_fisher_z(rs_c, ns_c)
                mat[g1][g2] = dl_c["pooled_rho"]
        subtype_coexpr[sub_nm] = mat

        # Patient-level pan-breast top-quartile target coverage (strictly 4 multi-subtype cohorts!)
        pct_mat = sub_df_cov[[f"{g}_pct" for g in ADC_TARGETS]].to_numpy(dtype=float)
        valid_6 = np.all(np.isfinite(pct_mat), axis=1)
        pm = pct_mat[valid_6]
        n_hi25 = (pm >= 75.0).sum(axis=1)
        n_hi50 = (pm >= 50.0).sum(axis=1)
        per_t_hi25 = {g: round(float((pm[:, i] >= 75.0).mean() * 100.0), 1) for i, g in enumerate(ADC_TARGETS)}
        per_t_medz = {g: round(float(np.nanmedian(sub_df_cov[f"{g}_z"])), 3) for g in ADC_TARGETS}
        subtype_coverage[sub_nm] = {
            "n_tumors": int(len(sub_df_cov)),
            "n_complete_6targets": int(valid_6.sum()),
            "n_coexpr_tumors": int(len(sub_df_coex)),
            "n_coexpr_complete_6": int(np.all(np.isfinite(sub_df_coex[[f"{g}_pct" for g in ADC_TARGETS]].to_numpy(dtype=float)), axis=1).sum()),
            "pct_ge1_top25": round(float((n_hi25 >= 1).mean() * 100.0), 1),
            "pct_ge2_top25": round(float((n_hi25 >= 2).mean() * 100.0), 1),
            "pct_ge3_top25": round(float((n_hi25 >= 3).mean() * 100.0), 1),
            "pct_0_top25": round(float((n_hi25 == 0).mean() * 100.0), 1),
            "pct_ge1_top50": round(float((n_hi50 >= 1).mean() * 100.0), 1),
            "pct_ge2_top50": round(float((n_hi50 >= 2).mean() * 100.0), 1),
            "pct_ge3_top50": round(float((n_hi50 >= 3).mean() * 100.0), 1),
            "per_target_top25_pct": per_t_hi25,
            "per_target_median_z": per_t_medz,
        }
        print(f"  Coverage [{sub_nm:16s}] (4 multi-sub n={valid_6.sum():3d}; coex n={subtype_coverage[sub_nm]['n_coexpr_complete_6']:3d}): >=1={subtype_coverage[sub_nm]['pct_ge1_top25']:.1f}%, >=2={subtype_coverage[sub_nm]['pct_ge2_top25']:.1f}%, 0={subtype_coverage[sub_nm]['pct_0_top25']:.1f}% | {per_t_hi25}")

    # Separately document within-cohort quartile coverage for the 2 single-subtype cohorts (transparent supplementary audit!)
    single_subtype_cohort_coverage = {}
    for cn in ["CALGB40601_US", "Korea_Yonsei_TNBC_EA"]:
        sub_c = ms_all_df[ms_all_df["cohort"] == cn]
        pm = sub_c[[f"{g}_pct" for g in ADC_TARGETS]].dropna().to_numpy(dtype=float)
        n_hi25 = (pm >= 75.0).sum(axis=1)
        single_subtype_cohort_coverage[cn] = {
            "n_complete_6": int(len(pm)),
            "pct_ge1_top25": round(float((n_hi25 >= 1).mean() * 100.0), 1),
            "pct_ge2_top25": round(float((n_hi25 >= 2).mean() * 100.0), 1),
        }

    # East Asia vs West pan-breast coverage comparison (strictly across the 4 multi-subtype cohorts: 3 West vs Taiwan EA!)
    ancestry_comparison = {}
    for anc in ["West", "East Asia"]:
        sub_a = ms_multi_df[ms_multi_df["ancestry"] == anc]
        pm = sub_a[[f"{g}_pct" for g in ADC_TARGETS]].dropna().to_numpy(dtype=float)
        n_hi25 = (pm >= 75.0).sum(axis=1)
        ancestry_comparison[anc] = {
            "n_tumors": int(len(sub_a)),
            "n_complete_6": int(len(pm)),
            "pct_ge1_top25": round(float((n_hi25 >= 1).mean() * 100.0), 1),
            "pct_ge2_top25": round(float((n_hi25 >= 2).mean() * 100.0), 1),
            "per_target_top25_pct": {g: round(float((pm[:, i] >= 75.0).mean() * 100.0), 1) for i, g in enumerate(ADC_TARGETS)},
        }

    # Compute TRUE empirical subtype-specific pan-threshold FP rates across the 3 multi-subtype patient-level paired cohorts
    # (CPTAC + CPTAC-TCGA + Taiwan): pan-cohort top-25% mRNA -> pan-cohort top-25% MS protein evaluated INSIDE each clinical subtype!
    PAIRED_MULTI_SUB = {"CPTAC_Prospective_US", "CPTAC_TCGA_US", "Taiwan_AcademiaSinica_EA"}
    subtype_empirical_fp = {s: {} for s in ["HR+/HER2-", "HER2+", "TNBC"]}
    for g in ADC_TARGETS:
        sub_counts = {s: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for s in ["HR+/HER2-", "HER2+", "TNBC"]}
        for c in ms_cohorts:
            if c["name"] not in PAIRED_MULTI_SUB or not c.get("has_rna"):
                continue
            pids = c.get("paired_ids") or sorted(set(c["prot"].columns) & set(c["rna"].columns))
            if g not in c["prot"].index or g not in c["rna"].index:
                continue
            vp = c["prot"].loc[g, pids].astype(float)
            vr = c["rna"].loc[g, pids].astype(float)
            ok = vp.notna() & vr.notna()
            vp, vr = vp[ok], vr[ok]
            p_thr = float(np.percentile(vp, 75))
            r_thr = float(np.percentile(vr, 75))
            for sid in vp.index:
                st = c["clin"].loc[sid, "subtype"] if sid in c["clin"].index else "Other"
                if st not in sub_counts:
                    continue
                r_hi = bool(vr.loc[sid] >= r_thr)
                p_hi = bool(vp.loc[sid] >= p_thr)
                if r_hi and p_hi:
                    sub_counts[st]["tp"] += 1
                elif r_hi and not p_hi:
                    sub_counts[st]["fp"] += 1
                elif not r_hi and p_hi:
                    sub_counts[st]["fn"] += 1
                else:
                    sub_counts[st]["tn"] += 1
        for s, cnt in sub_counts.items():
            denom = cnt["tp"] + cnt["fp"]
            fp_rate = (cnt["fp"] / denom) if denom > 0 else (meta_summary[g]["weighted_fdr_fp_top25_pct"] / 100.0)
            subtype_empirical_fp[s][g] = {
                "tp": cnt["tp"], "fp": cnt["fp"], "fn": cnt["fn"], "tn": cnt["tn"],
                "rna_hi_n": denom, "fp_rate_pct": round(fp_rate * 100.0, 1),
            }
    print("  Empirical Subtype-Specific Pan-Threshold FP Rates (CPTAC+TCGA+Taiwan):")
    for s in ["HR+/HER2-", "HER2+", "TNBC"]:
        print("   ", s, {g: f"{subtype_empirical_fp[s][g]['fp_rate_pct']:.1f}% ({subtype_empirical_fp[s][g]['fp']}/{subtype_empirical_fp[s][g]['rna_hi_n']})" for g in ADC_TARGETS})

    # Population-Scale Translation: SCAN-B (n=3,207) & METABRIC (n=1,980) using TRUE subtype-specific empirical FP rates!
    pop_translation = {}
    for pname, pobj in pops.items():
        ex, cl = pobj["expr"], pobj["clin"]
        pct_p = ex.loc[ADC_TARGETS].rank(axis=1, pct=True) * 100.0
        pop_translation[pname] = {"n_profiled": int(ex.shape[1]), "n_registry": int(pobj["n_registry"]), "by_subtype": {}}
        for sub_nm in ["HR+/HER2-", "HER2+", "TNBC"]:
            sids = cl.index[cl["subtype"] == sub_nm].tolist()
            if len(sids) < 20:
                continue
            pm = pct_p[sids].to_numpy(dtype=float).T
            n_hi25 = (pm >= 75.0).sum(axis=1)
            t_rates = {}
            for i, g in enumerate(ADC_TARGETS):
                raw_hi = float((pm[:, i] >= 75.0).mean() * 100.0)
                emp_sub = subtype_empirical_fp[sub_nm][g]
                fdr = emp_sub["fp_rate_pct"] / 100.0
                expected_fp_patients = int(round(len(sids) * (raw_hi / 100.0) * fdr))
                t_rates[g] = {
                    "mrna_top25_pct": round(raw_hi, 1),
                    "subtype_empirical_fdr_pct": emp_sub["fp_rate_pct"],
                    "subtype_empirical_fp_num": emp_sub["fp"],
                    "subtype_empirical_rna_hi_den": emp_sub["rna_hi_n"],
                    "expected_fp_overselected_n": expected_fp_patients,
                    "expected_true_prot_hi_pct": round(raw_hi * (1.0 - fdr), 1),
                }
            pop_translation[pname]["by_subtype"][sub_nm] = {
                "n": int(len(sids)),
                "mrna_ge1_top25_pct": round(float((n_hi25 >= 1).mean() * 100.0), 1),
                "mrna_ge2_top25_pct": round(float((n_hi25 >= 2).mean() * 100.0), 1),
                "targets": t_rates,
            }

    # =========================================================================
    # MODULE 4: SEQUENTIAL ADC PAYLOAD CROSS-RESISTANCE ARCHITECTURE (7 MS COHORTS)
    # =========================================================================
    print("\n[MODULE 4] Sequential Payload Cross-Resistance Architecture Across 7 Clinical MS Proteomes...")
    payload_markers = ["TOP1", "SLFN11", "ABCG2", "TDP1", "PARP1", "TUBB3", "MAPT", "STMN1", "ABCB1", "ABCC1", "CTSB", "CTSL", "LAMP1", "RAB5A", "SLC46A3"]
    target_payload_meta = {}
    for g in ADC_TARGETS:
        target_payload_meta[g] = {}
        for pm in payload_markers:
            rs_c, ns_c = [], []
            for c in ms_cohorts:
                if g in c["prot"].index and pm in c["prot"].index:
                    v1 = c["prot"].loc[g].to_numpy(dtype=float)
                    v2 = c["prot"].loc[pm].to_numpy(dtype=float)
                    ok = np.isfinite(v1) & np.isfinite(v2)
                    if ok.sum() >= 15:
                        rs_c.append(float(stats.spearmanr(v1[ok], v2[ok]).statistic))
                        ns_c.append(int(ok.sum()))
            target_payload_meta[g][pm] = dl_meta_fisher_z(rs_c, ns_c)

    # Exact Pure-Payload Composite Axes (100% aligned with Methods 2.4!) + Lysosomal-Augmented Sensitivity
    # Primary Pure-Payload:
    #   TOP1i_res = mean(z_ABCG2, z_TDP1, z_PARP1, -z_SLFN11, -z_TOP1)
    #   MT_res    = mean(z_TUBB3, z_MAPT, z_ABCB1, z_ABCC1)
    # Sensitivity (Lysosomal-Augmented):
    #   TOP1i_sens = mean(z_ABCG2, z_TDP1, -z_SLFN11, -z_TOP1)
    #   MT_sens    = mean(z_TUBB3, z_ABCB1, z_ABCC1, -z_CTSB, -z_SLC46A3)
    PRIMARY_AXIS_GENES = ["ABCG2", "TDP1", "PARP1", "SLFN11", "TOP1", "TUBB3", "MAPT", "ABCB1", "ABCC1", "CTSB", "SLC46A3"]
    def _build_res_scores(prot_df: pd.DataFrame) -> pd.DataFrame:
        Z = robust_mad_z(prot_df)
        def _mean_signed(pos_g, neg_g):
            cols = []
            for g in pos_g:
                if g in Z.index:
                    cols.append(Z.loc[g])
            for g in neg_g:
                if g in Z.index:
                    cols.append(-Z.loc[g])
            if not cols:
                return pd.Series(np.nan, index=Z.columns)
            return pd.concat(cols, axis=1).mean(axis=1)
        top1_res = _mean_signed(["ABCG2", "TDP1", "PARP1"], ["SLFN11", "TOP1"])
        mt_res = _mean_signed(["TUBB3", "MAPT", "ABCB1", "ABCC1"], [])
        top1_sens = _mean_signed(["ABCG2", "TDP1"], ["SLFN11", "TOP1"])
        mt_sens = _mean_signed(["TUBB3", "ABCB1", "ABCC1"], ["CTSB", "SLC46A3"])
        lyso_proc = _mean_signed(["CTSB", "CTSL", "LAMP1", "RAB5A", "SLC46A3"], [])
        return pd.DataFrame({"top1_res": top1_res, "mt_res": mt_res, "top1_sens": top1_sens, "mt_sens": mt_sens, "lyso_proc": lyso_proc})

    axis_orthogonality_per_cohort = []
    axis_orthogonality_sens_per_cohort = []
    per_cohort_payload_gene_avail = {}
    quadrant_rows = []
    for c in ms_cohorts:
        sc = _build_res_scores(c["prot"])
        sc["subtype"] = c["clin"]["subtype"].reindex(sc.index).fillna("Other/Unknown")
        per_cohort_payload_gene_avail[c["name"]] = {
            g: int(c["prot"].loc[g].notna().sum()) if g in c["prot"].index else 0
            for g in PRIMARY_AXIS_GENES
        }
        # Primary pure-payload orthogonality
        ok = sc["top1_res"].notna() & sc["mt_res"].notna()
        r_ax, p_ax = stats.spearmanr(sc.loc[ok, "top1_res"], sc.loc[ok, "mt_res"])
        t_hi = sc.loc[ok, "top1_res"] >= sc.loc[ok, "top1_res"].median()
        m_hi = sc.loc[ok, "mt_res"] >= sc.loc[ok, "mt_res"].median()
        pct_mt_sens_among_top1_res = float((~m_hi[t_hi]).mean() * 100.0)
        axis_orthogonality_per_cohort.append({
            "cohort": c["name"], "ancestry": c["ancestry_group"], "n": int(ok.sum()),
            "spearman_rho_top1_vs_mt_res": round(float(r_ax), 4), "p": float(p_ax),
            "pct_mt_low_among_top1_res": round(pct_mt_sens_among_top1_res, 1),
        })
        # Sensitivity lysosomal-augmented orthogonality
        oks = sc["top1_sens"].notna() & sc["mt_sens"].notna()
        rs_ax, ps_ax = stats.spearmanr(sc.loc[oks, "top1_sens"], sc.loc[oks, "mt_sens"])
        ts_hi = sc.loc[oks, "top1_sens"] >= sc.loc[oks, "top1_sens"].median()
        ms_hi = sc.loc[oks, "mt_sens"] >= sc.loc[oks, "mt_sens"].median()
        axis_orthogonality_sens_per_cohort.append({
            "cohort": c["name"], "ancestry": c["ancestry_group"], "n": int(oks.sum()),
            "spearman_rho_top1_vs_mt_res": round(float(rs_ax), 4), "p": float(ps_ax),
            "pct_mt_low_among_top1_res": round(float((~ms_hi[ts_hi]).mean() * 100.0), 1),
        })
        sc["cohort"] = c["name"]
        sc["ancestry"] = c["ancestry_group"]
        sc["top1_res_hi"] = t_hi.reindex(sc.index)
        sc["mt_res_hi"] = m_hi.reindex(sc.index)
        quadrant_rows.append(sc.reset_index().rename(columns={"index": "sample_id"}))

    orth_meta = dl_meta_fisher_z([x["spearman_rho_top1_vs_mt_res"] for x in axis_orthogonality_per_cohort],
                                 [x["n"] for x in axis_orthogonality_per_cohort])
    orth_meta_sens = dl_meta_fisher_z([x["spearman_rho_top1_vs_mt_res"] for x in axis_orthogonality_sens_per_cohort],
                                      [x["n"] for x in axis_orthogonality_sens_per_cohort])
    # Export Module 4 per-cohort CSV for independent R 4.5.3 DL meta-analysis cross-verification!
    m4_r_rows = []
    for x in axis_orthogonality_per_cohort:
        m4_r_rows.append({"model": "primary_pure_payload", "cohort": x["cohort"], "n": x["n"], "spearman_rho": x["spearman_rho_top1_vs_mt_res"]})
    for x in axis_orthogonality_sens_per_cohort:
        m4_r_rows.append({"model": "sensitivity_lysosomal_augmented", "cohort": x["cohort"], "n": x["n"], "spearman_rho": x["spearman_rho_top1_vs_mt_res"]})
    pd.DataFrame(m4_r_rows).to_csv(RES_DIR / "module4_axis_orthogonality.csv", index=False)

    quad_all = pd.concat(quadrant_rows, ignore_index=True).dropna(subset=["top1_res_hi", "mt_res_hi"])
    quad_by_sub = {}
    for sub_nm in ["All", "HR+/HER2-", "HER2+", "TNBC"]:
        qd = quad_all if sub_nm == "All" else quad_all[quad_all["subtype"] == sub_nm]
        th = qd["top1_res_hi"].astype(bool)
        mh = qd["mt_res_hi"].astype(bool)
        quad_by_sub[sub_nm] = {
            "n": int(len(qd)),
            "dual_sensitive_pct": round(float((~th & ~mh).mean() * 100.0), 1),
            "top1_res_only_pct": round(float((th & ~mh).mean() * 100.0), 1),
            "mt_res_only_pct": round(float((~th & mh).mean() * 100.0), 1),
            "dual_resistant_pct": round(float((th & mh).mean() * 100.0), 1),
            "pct_mt_escape_given_top1_res": round(float((~mh[th]).mean() * 100.0), 1) if th.sum() else None,
        }
    print(f"  Primary Pure-Payload TOP1i vs MT Meta-rho = {orth_meta['pooled_rho']:+.4f} (95% CI {orth_meta['ci_lo']:+.3f}–{orth_meta['ci_hi']:+.3f}, I2={orth_meta['I2_pct']:.1f}%)")
    print(f"  Sensitivity Lysosomal-Augmented Meta-rho  = {orth_meta_sens['pooled_rho']:+.4f} (95% CI {orth_meta_sens['ci_lo']:+.3f}–{orth_meta_sens['ci_hi']:+.3f}, I2={orth_meta_sens['I2_pct']:.1f}%)")
    print(f"  Among TOP1i-Resistant clinical tumors, {quad_by_sub['All']['pct_mt_escape_given_top1_res']:.1f}% retain low Microtubule-Resistance!")

    # =========================================================================
    # MODULE 5: ORTHOGONAL PURE-TUMOR-CELL PHARMACOGENOMICS (Gygi CCLE + DepMap 24Q4 + PRISM 20Q2 AUC & 24Q2 LFC)
    # Strictly framed as INTRINSIC FREE-PAYLOAD SENSITIVITY & EFFLUX DECOUPLING!
    # =========================================================================
    print("\n[MODULE 5] Orthogonal Pure-Tumor-Cell Pharmacogenomics (Gygi CCLE + DepMap 24Q4 + PRISM 20Q2 AUC & 24Q2)...")
    comp = cell["prism24_comp"]
    pmat = cell["prism24_mat"]
    gy_p = cell["gygi_prot"]
    dm_r = cell["depmap_rna"]
    dm_c = cell["depmap_crispr"]

    top1_drug_names = ["EXATECAN-MESYLATE", "SN-38", "IRINOTECAN", "TOPOTECAN", "CAMPTOTHECIN", "10-HYDROXYCAMPTOTHECIN", "RUBITECAN", "BELOTECAN"]
    mt_drug_names = ["MERTANSINE", "DOLASTATIN-10", "ERIBULIN", "PACLITAXEL", "DOCETAXEL", "CABAZITAXEL", "VINORELBINE", "VINBLASTINE", "VINCRISTINE", "IXABEPILONE", "EPOTHILONE-B"]

    def _get_drug_profile(dname: str) -> pd.Series:
        rows = comp[comp["Drug.Name"].astype(str).str.upper() == dname]
        ids = [x for x in rows["IDs"].tolist() if x in pmat.index]
        if not ids:
            return pd.Series(dtype=float)
        return pmat.loc[ids].mean(axis=0)

    drug_series = {}
    for dn in top1_drug_names + mt_drug_names:
        s = _get_drug_profile(dn)
        if s.notna().sum() >= 20:
            drug_series[dn] = s
    drug_df = pd.DataFrame(drug_series).T  # PRISM 24Q2 LFC matrix (rows=drugs, cols=ACH breast cell lines)
    avail_top1 = [d for d in top1_drug_names if d in drug_df.index]
    avail_mt = [d for d in mt_drug_names if d in drug_df.index]

    # PRISM 24Q2 Pairwise Cross-Resistance Matrix (includes EXATECAN-MESYLATE, SN-38, MERTANSINE [DM1], DOLASTATIN-10!)
    intra_top1, intra_mt, cross_class = [], [], []
    drug_corr_mat = {}
    for d1 in avail_top1 + avail_mt:
        drug_corr_mat[d1] = {}
        for d2 in avail_top1 + avail_mt:
            v1, v2 = drug_df.loc[d1].to_numpy(dtype=float), drug_df.loc[d2].to_numpy(dtype=float)
            ok = np.isfinite(v1) & np.isfinite(v2)
            r = float(stats.spearmanr(v1[ok], v2[ok]).statistic) if ok.sum() >= 15 else np.nan
            drug_corr_mat[d1][d2] = round(r, 3) if np.isfinite(r) else None
            if d1 < d2 and np.isfinite(r):
                if d1 in avail_top1 and d2 in avail_top1:
                    intra_top1.append(r)
                elif d1 in avail_mt and d2 in avail_mt:
                    intra_mt.append(r)
                else:
                    cross_class.append(r)

    drug_z = drug_df.sub(drug_df.mean(axis=1), axis=0).div(drug_df.std(axis=1), axis=0)
    top1_comp_lfc = drug_z.loc[avail_top1].mean(axis=0)
    mt_comp_lfc = drug_z.loc[avail_mt].mean(axis=0)
    ok_cc = top1_comp_lfc.notna() & mt_comp_lfc.notna()
    r_class_decouple, p_class_decouple = stats.spearmanr(top1_comp_lfc[ok_cc], mt_comp_lfc[ok_cc])
    print(f"  PRISM 24Q2 Primary LFC (n={drug_df.shape[1]}): Intra-TOP1i={np.mean(intra_top1):.3f} (Exatecan vs SN-38={drug_corr_mat.get('EXATECAN-MESYLATE',{}).get('SN-38')}); Intra-MT={np.mean(intra_mt):.3f}; Cross-Class={np.mean(cross_class):.3f}")

    # PRIMARY QUANTITATIVE POTENCY BENCHMARK: PRISM 20Q2 Secondary 8-Point Dose-Response AUC (avoids 2.5 uM single-dose saturation!)
    p20 = cell["prism20_sec"]
    p20["name_up"] = p20["name"].astype(str).str.upper()
    p20_piv = p20[p20["name_up"].isin(top1_drug_names + mt_drug_names)].pivot_table(index="name_up", columns="depmap_id", values="auc", aggfunc="median")
    t1_20 = [d for d in top1_drug_names if d in p20_piv.index and p20_piv.loc[d].notna().sum() >= 15]
    mt_20 = [d for d in mt_drug_names if d in p20_piv.index and p20_piv.loc[d].notna().sum() >= 15]
    z20 = p20_piv.sub(p20_piv.mean(axis=1), axis=0).div(p20_piv.std(axis=1), axis=0)
    c_t1_auc = z20.loc[t1_20].mean(axis=0)
    c_mt_auc = z20.loc[mt_20].mean(axis=0)
    ok20 = c_t1_auc.notna() & c_mt_auc.notna()
    r20_cross, p20_cross = stats.spearmanr(c_t1_auc[ok20], c_mt_auc[ok20])
    # Exact pairwise AUC cross-resistance matrix in PRISM 20Q2
    p20_corr_mat = {}
    in_t1_20, in_mt_20, cr_20 = [], [], []
    for d1 in t1_20 + mt_20:
        p20_corr_mat[d1] = {}
        for d2 in t1_20 + mt_20:
            v1, v2 = p20_piv.loc[d1].to_numpy(dtype=float), p20_piv.loc[d2].to_numpy(dtype=float)
            ok = np.isfinite(v1) & np.isfinite(v2)
            r = float(stats.spearmanr(v1[ok], v2[ok]).statistic) if ok.sum() >= 12 else np.nan
            p20_corr_mat[d1][d2] = round(r, 3) if np.isfinite(r) else None
            if d1 < d2 and np.isfinite(r):
                if d1 in t1_20 and d2 in t1_20:
                    in_t1_20.append(r)
                elif d1 in mt_20 and d2 in mt_20:
                    in_mt_20.append(r)
                else:
                    cr_20.append(r)
    p20_summary = {
        "n_breast_lines": int(ok20.sum()),
        "top1_drugs": t1_20, "mt_drugs": mt_20,
        "intra_top1_mean_rho": round(float(np.nanmean(in_t1_20)), 4),
        "intra_mt_mean_rho": round(float(np.nanmean(in_mt_20)), 4),
        "cross_class_pairwise_mean_rho": round(float(np.nanmean(cr_20)), 4),
        "cross_class_composite_auc_rho": round(float(r20_cross), 4),
        "cross_class_p": round(float(p20_cross), 4),
        "pairwise_auc_corr": p20_corr_mat,
    }
    print(f"  PRISM 20Q2 8-Pt Dose-Response AUC (n={ok20.sum()}): Intra-TOP1i={p20_summary['intra_top1_mean_rho']:.3f}, Intra-MT={p20_summary['intra_mt_mean_rho']:.3f}, Cross-Class Pairwise={p20_summary['cross_class_pairwise_mean_rho']:.3f}, Composite={p20_summary['cross_class_composite_auc_rho']:.3f}")

    # Single-gene biomarker potency correlations on PRISM 20Q2 8-point AUC (Breast mRNA n=30 vs Gygi MS Protein n=10-22)
    biomarker_auc_corrs = {}
    for g in ["SLFN11", "TOP1", "ABCG2", "ABCB1", "ABCC1", "TDP1", "TUBB3", "MAPT", "CTSB", "LAMP1"]:
        rec = {}
        if g in dm_r.index:
            ov_r = sorted(set(dm_r.columns) & set(c_t1_auc.dropna().index))
            vr = dm_r.loc[g, ov_r].to_numpy(dtype=float)
            rt1, pt1 = stats.spearmanr(vr, c_t1_auc.reindex(ov_r).to_numpy(dtype=float), nan_policy="omit")
            rmt, pmt = stats.spearmanr(vr, c_mt_auc.reindex(ov_r).to_numpy(dtype=float), nan_policy="omit")
            rec.update({"n_mrna": len(ov_r), "mrna_top1_auc_rho": round(float(rt1), 3), "mrna_top1_p": round(float(pt1), 4),
                        "mrna_mt_auc_rho": round(float(rmt), 3), "mrna_mt_p": round(float(pmt), 4)})
        if g in gy_p.index:
            ov_p = sorted(set(gy_p.columns) & set(c_t1_auc.dropna().index))
            vp = gy_p.loc[g, ov_p].dropna()
            if len(vp) >= 10:
                rp1, pp1 = stats.spearmanr(vp.to_numpy(dtype=float), c_t1_auc.reindex(vp.index).to_numpy(dtype=float), nan_policy="omit")
                rp2, pp2 = stats.spearmanr(vp.to_numpy(dtype=float), c_mt_auc.reindex(vp.index).to_numpy(dtype=float), nan_policy="omit")
                rec.update({"n_prot": int(len(vp)), "prot_top1_auc_rho": round(float(rp1), 3), "prot_top1_p": round(float(pp1), 4),
                            "prot_mt_auc_rho": round(float(rp2), 3), "prot_mt_p": round(float(pp2), 4)})
        biomarker_auc_corrs[g] = rec

    # Parsimonious Tri-Omic MS Protein vs mRNA Incremental Partial R^2 & LOOCV on PRISM 20Q2 8-Pt Dose-Response AUC!
    ov_lines = sorted(set(gy_p.columns) & set(dm_r.columns) & set(c_t1_auc.dropna().index))
    print(f"  Tri-omic 8-Pt AUC overlap (Gygi MS ∩ DepMap RNA ∩ PRISM 20Q2 Breast lines): n = {len(ov_lines)}")

    def _eval_modality_prediction(y_series: pd.Series, feature_genes: list, signs: dict, label: str) -> dict:
        y = y_series.reindex(ov_lines).to_numpy(dtype=float)
        g_keep = [
            g for g in feature_genes
            if g in gy_p.index and g in dm_r.index
            and gy_p.loc[g, ov_lines].notna().mean() >= 0.75
            and dm_r.loc[g, ov_lines].notna().mean() >= 0.90
        ]
        ok = np.isfinite(y)
        yv = y[ok]
        Xp_raw = gy_p.loc[g_keep, ov_lines].T.apply(lambda col: col.fillna(col.median())).to_numpy(dtype=float)[ok]
        Xr_raw = dm_r.loc[g_keep, ov_lines].T.apply(lambda col: col.fillna(col.median())).to_numpy(dtype=float)[ok]
        Xp = (Xp_raw - Xp_raw.mean(axis=0)) / (Xp_raw.std(axis=0) + 1e-9)
        Xr = (Xr_raw - Xr_raw.mean(axis=0)) / (Xr_raw.std(axis=0) + 1e-9)
        Xb = np.hstack([Xr, Xp])

        # Parsimonious 1-DOF biology-signed composite module index (avoids p/n overfitting in n=22!)
        sgn = np.array([signs.get(g, 1.0) for g in g_keep], dtype=float)
        idx_p = (Xp * sgn).mean(axis=1)
        idx_r = (Xr * sgn).mean(axis=1)
        r_idx_r, p_idx_r = stats.spearmanr(idx_r, yv)
        r_idx_p, p_idx_p = stats.spearmanr(idx_p, yv)

        def _ols_r2(X_m):
            Xa = np.column_stack([np.ones(len(yv)), X_m])
            b, _, _, _ = np.linalg.lstsq(Xa, yv, rcond=None)
            sse = float(np.sum((yv - Xa @ b) ** 2))
            sst = float(np.sum((yv - np.mean(yv)) ** 2))
            return max(0.0, 1.0 - sse / sst), sse

        # Parsimonious 1-DOF nested OLS: y ~ idx_r vs y ~ idx_r + idx_p!
        r2_1d_r, sse_1d_r = _ols_r2(idx_r.reshape(-1, 1))
        r2_1d_p, sse_1d_p = _ols_r2(idx_p.reshape(-1, 1))
        r2_1d_b, sse_1d_b = _ols_r2(np.column_stack([idx_r, idx_p]))
        part_1d_p_over_r = max(0.0, (sse_1d_r - sse_1d_b) / sse_1d_r) if sse_1d_r > 0 else 0.0
        part_1d_r_over_p = max(0.0, (sse_1d_p - sse_1d_b) / sse_1d_p) if sse_1d_p > 0 else 0.0
        f_1d = ((sse_1d_r - sse_1d_b) / 1.0) / (sse_1d_b / max(len(yv) - 3, 1)) if sse_1d_b > 0 else 0.0
        p_1d = float(1.0 - stats.f.cdf(f_1d, 1, max(len(yv) - 3, 1)))

        # Full multivariable OLS + Ridge LOOCV
        r2_r, sse_r = _ols_r2(Xr)
        r2_p, sse_p = _ols_r2(Xp)
        r2_b, sse_b = _ols_r2(Xb)
        part_r2_prot = max(0.0, (sse_r - sse_b) / sse_r) if sse_r > 0 else 0.0
        df1 = Xp.shape[1]
        df2 = max(len(yv) - Xb.shape[1] - 1, 1)
        f_full = ((sse_r - sse_b) / df1) / (sse_b / df2) if sse_b > 0 else 0.0
        p_full = float(1.0 - stats.f.cdf(f_full, df1, df2))

        # Strictly leak-free LOOCV: median imputation & z-scaling computed inside EACH training fold!
        Xp_raw_nan = gy_p.loc[g_keep, ov_lines].T.to_numpy(dtype=float)[ok]
        Xr_raw_nan = dm_r.loc[g_keep, ov_lines].T.to_numpy(dtype=float)[ok]

        def _loocv_1d_leakfree(mode: str):
            loo = LeaveOneOut()
            preds = np.zeros(len(yv))
            for tr, te in loo.split(yv):
                def _fold_idx(X_arr):
                    X_tr = X_arr[tr].copy()
                    X_te = X_arr[te].copy()
                    med = np.nanmedian(X_tr, axis=0)
                    for j in range(X_tr.shape[1]):
                        X_tr[~np.isfinite(X_tr[:, j]), j] = med[j]
                        X_te[~np.isfinite(X_te[:, j]), j] = med[j]
                    mu = X_tr.mean(axis=0)
                    sd = X_tr.std(axis=0) + 1e-9
                    return ((X_tr - mu) / sd * sgn).mean(axis=1), ((X_te - mu) / sd * sgn).mean(axis=1)
                if mode == "mrna":
                    tr_x, te_x = _fold_idx(Xr_raw_nan)
                    Xtr, Xte = tr_x.reshape(-1, 1), te_x.reshape(-1, 1)
                elif mode == "prot":
                    tr_x, te_x = _fold_idx(Xp_raw_nan)
                    Xtr, Xte = tr_x.reshape(-1, 1), te_x.reshape(-1, 1)
                else:
                    tr_r, te_r = _fold_idx(Xr_raw_nan)
                    tr_p, te_p = _fold_idx(Xp_raw_nan)
                    Xtr, Xte = np.column_stack([tr_r, tr_p]), np.column_stack([te_r, te_p])
                mdl = Ridge(alpha=2.0).fit(Xtr, yv[tr])
                preds[te] = mdl.predict(Xte)
            return float(stats.pearsonr(yv, preds)[0]), float(stats.spearmanr(yv, preds)[0])

        lc_r, lcs_r = _loocv_1d_leakfree("mrna")
        lc_p, lcs_p = _loocv_1d_leakfree("prot")
        lc_b, lcs_b = _loocv_1d_leakfree("combined")

        out = {
            "label": label, "n_lines": int(ok.sum()), "genes_used": g_keep,
            "module_idx_mrna_rho": round(float(r_idx_r), 3), "module_idx_mrna_p": round(float(p_idx_r), 4),
            "module_idx_prot_rho": round(float(r_idx_p), 3), "module_idx_prot_p": round(float(p_idx_p), 4),
            "r2_1dof_mrna": round(r2_1d_r, 4), "r2_1dof_prot": round(r2_1d_p, 4), "r2_1dof_combined": round(r2_1d_b, 4),
            "partial_r2_1dof_prot_given_mrna": round(part_1d_p_over_r, 4),
            "partial_r2_1dof_mrna_given_prot": round(part_1d_r_over_p, 4),
            "f_test_1dof_prot_over_mrna_p": round(p_1d, 4),
            "loocv_1dof_r_mrna": round(lc_r, 3), "loocv_1dof_r_prot": round(lc_p, 3), "loocv_1dof_r_combined": round(lc_b, 3),
            "r2_multi_mrna": round(r2_r, 4), "r2_multi_prot": round(r2_p, 4), "r2_multi_combined": round(r2_b, 4),
            "partial_r2_multi_prot_given_mrna": round(part_r2_prot, 4), "f_test_multi_p": round(p_full, 4),
        }
        print(f"  AUC Modality [{label:22s}] (n={ok.sum()}, g={g_keep}): 1-DOF rho mRNA={r_idx_r:+.3f} vs Prot={r_idx_p:+.3f} (p={p_idx_p:.3f}) | R2 mRNA={r2_1d_r:.3f}, Prot={r2_1d_p:.3f}, Comb={r2_1d_b:.3f} | Partial-R2(Prot|mRNA)={part_1d_p_over_r:.3f} (p={p_1d:.3f}) | LOOCV r: mRNA={lc_r:.3f}, Prot={lc_p:.3f}")
        return out

    mod_top1 = _eval_modality_prediction(
        c_t1_auc, ["SLFN11", "TOP1", "ABCC1"], {"SLFN11": -1.0, "TOP1": -1.0, "ABCC1": 1.0}, "TOP1i_8pt_AUC"
    )
    mod_mt = _eval_modality_prediction(
        c_mt_auc, ["SLFN11", "CTSB", "ABCC1"], {"SLFN11": -1.0, "CTSB": -1.0, "ABCC1": 1.0}, "Microtubule_8pt_AUC"
    )
    mod_sn38 = _eval_modality_prediction(
        p20_piv.loc["SN-38"], ["SLFN11", "TOP1", "ABCC1"], {"SLFN11": -1.0, "TOP1": -1.0, "ABCC1": 1.0}, "SN38_8pt_AUC"
    ) if "SN-38" in p20_piv.index else {}
    mod_dola = _eval_modality_prediction(
        p20_piv.loc["DOLASTATIN-10"], ["SLFN11", "CTSB", "ABCC1"], {"SLFN11": -1.0, "CTSB": -1.0, "ABCC1": 1.0}, "Dolastatin10_MMAE_AUC"
    ) if "DOLASTATIN-10" in p20_piv.index else {}

    # Pre-specified sensitivity models on SN-38 (single-gene SLFN11 + exact Module 4 complete-gene subsets)
    sn38_sens = {}
    if "SN-38" in p20_piv.index:
        sn38_sens["SN38_SLFN11_only"] = _eval_modality_prediction(
            p20_piv.loc["SN-38"], ["SLFN11"], {"SLFN11": -1.0}, "SN38_SLFN11_Only"
        )
        sn38_sens["SN38_Mod4_SLFN11_TOP1_TDP1"] = _eval_modality_prediction(
            p20_piv.loc["SN-38"], ["SLFN11", "TOP1", "TDP1"], {"SLFN11": -1.0, "TOP1": -1.0, "TDP1": 1.0}, "SN38_Mod4_3Gene"
        )
        sn38_sens["SN38_Mod4_SLFN11_TOP1_TDP1_PARP1"] = _eval_modality_prediction(
            p20_piv.loc["SN-38"], ["SLFN11", "TOP1", "TDP1", "PARP1"], {"SLFN11": -1.0, "TOP1": -1.0, "TDP1": 1.0, "PARP1": 1.0}, "SN38_Mod4_4Gene"
        )

    # DepMap 24Q4 CRISPR dependency triangulation against 8-pt AUC
    crispr_tri = {}
    ov_cr = sorted(set(dm_c.columns) & set(c_t1_auc.dropna().index))
    for g in ["TOP1", "SLFN11", "ABCG2", "TUBB3", "ERBB2", "ERBB3"]:
        if g in dm_c.index:
            cv = dm_c.loc[g, ov_cr].to_numpy(dtype=float)
            t1v = c_t1_auc.reindex(ov_cr).to_numpy(dtype=float)
            mtv = c_mt_auc.reindex(ov_cr).to_numpy(dtype=float)
            ok1 = np.isfinite(cv) & np.isfinite(t1v)
            ok2 = np.isfinite(cv) & np.isfinite(mtv)
            r1, p1 = stats.spearmanr(cv[ok1], t1v[ok1]) if ok1.sum() >= 12 else (np.nan, np.nan)
            r2, p2 = stats.spearmanr(cv[ok2], mtv[ok2]) if ok2.sum() >= 12 else (np.nan, np.nan)
            crispr_tri[g] = {
                "n_lines": int(ok1.sum()),
                "median_chronos_effect": round(float(np.nanmedian(cv)), 3),
                "rho_vs_top1i_auc": round(float(r1), 3) if np.isfinite(r1) else None,
                "p_vs_top1i": round(float(p1), 4) if np.isfinite(p1) else None,
                "rho_vs_mt_auc": round(float(r2), 3) if np.isfinite(r2) else None,
                "p_vs_mt": round(float(p2), 4) if np.isfinite(p2) else None,
            }

    # Assemble frozen master_results.json
    master = {
        "study_id": "six_target_adc_proteogenomic_module",
        "raw_data_lock": {"total_files": sha_manifest["total_files"], "total_bytes": sha_manifest["total_bytes"]},
        "totals": {
            "n_clinical_ms_cohorts": 7,
            "n_paired_ms_rna_cohorts": 5,
            "n_continents": 3,
            "n_unique_clinical_ms_tumors": int(total_ms_patients),
            "n_paired_clinical_ms_rna": int(total_paired_ms_rna),
            "n_tcga_rppa": int(tcga["rppa_prot"].shape[1]),
            "n_tcga_rna": int(tcga["full_rna"].shape[1]),
            "n_scanb_rna": int(pops["scanb"]["expr"].shape[1]),
            "n_scanb_registry": int(pops["scanb"]["n_registry"]),
            "n_metabric_expr": int(pops["metabric"]["expr"].shape[1]),
            "n_metabric_registry": int(pops["metabric"]["n_registry"]),
            "n_gygi_breast_lines": int(gy_p.shape[1]),
            "n_depmap_breast_rna": int(dm_r.shape[1]),
            "n_depmap_breast_crispr": int(dm_c.shape[1]),
            "n_prism24_breast_lines": int(drug_df.shape[1]),
            "n_triomic_breast_lines": int(len(ov_lines)),
        },
        "cohort_inventory": inventory,
        "module1_proteome_decoupling": {
            "background_cdfs": {
                k: {
                    "n_genes": int(len(s)),
                    "median_rho": round(float(s.median()), 4),
                    "q25_rho": round(float(s.quantile(0.25)), 4),
                    "q75_rho": round(float(s.quantile(0.75)), 4),
                } for k, s in bg_rhos.items()
            },
            "meta_summary": meta_summary,
            "east_vs_west_concordance": {
                "n_panel_genes": len(ew_genes),
                "panel_spearman_rho": round(float(ew_rho_all), 4),
                "panel_p": float(ew_p_all),
                "adc6_spearman_rho": round(float(ew_rho_6), 4),
                "adc6_p": round(float(ew_p_6), 4),
            },
            "tcga_rppa_orthogonal": pc_df[pc_df["cohort"] == "TCGA_RPPA_Antibody"].set_index("gene").to_dict("index"),
        },
        "module2_misclassification_and_drivers": {
            "by_subtype": subtype_decoupling,
            "threshold_multiverse": thresh_sensitivity,
            "mechanistic_drivers_cptac": mech_drivers,
        },
        "module3_subtype_coexpression_and_coverage": {
            "coexpression_meta_6x6": subtype_coexpr,
            "coverage_by_subtype": subtype_coverage,
            "single_subtype_cohort_coverage": single_subtype_cohort_coverage,
            "ancestry_comparison": ancestry_comparison,
            "subtype_empirical_fp": subtype_empirical_fp,
            "population_translation": pop_translation,
        },
        "module4_payload_cross_resistance": {
            "target_x_payload_meta": target_payload_meta,
            "axis_orthogonality_per_cohort": axis_orthogonality_per_cohort,
            "axis_orthogonality_meta": orth_meta,
            "axis_orthogonality_sens_per_cohort": axis_orthogonality_sens_per_cohort,
            "axis_orthogonality_meta_sens": orth_meta_sens,
            "per_cohort_payload_gene_avail": per_cohort_payload_gene_avail,
            "quadrant_escape_by_subtype": quad_by_sub,
        },
        "module5_pharmacogenomics_free_payloads": {
            "top1_drugs": avail_top1,
            "microtubule_drugs": avail_mt,
            "n_prism24_breast_lines": int(drug_df.shape[1]),
            "intra_top1_mean_rho": round(float(np.mean(intra_top1)), 4),
            "intra_mt_mean_rho": round(float(np.mean(intra_mt)), 4),
            "cross_class_mean_rho": round(float(np.mean(cross_class)), 4),
            "composite_top1_vs_mt_rho": round(float(r_class_decouple), 4),
            "composite_top1_vs_mt_p": round(float(p_class_decouple), 4),
            "drug_pairwise_corr": drug_corr_mat,
            "prism20_secondary_auc_check": p20_summary,
            "biomarker_8pt_auc_corrs": biomarker_auc_corrs,
            "modality_prediction": {
                "TOP1i_8pt_AUC": mod_top1,
                "Microtubule_8pt_AUC": mod_mt,
                "SN38_8pt_AUC": mod_sn38,
                "Dolastatin10_MMAE_AUC": mod_dola,
            },
            "sn38_sensitivity_models": sn38_sens,
            "crispr_dependency_triangulation": crispr_tri,
        },
    }

    # Save master JSON + background CDF CSV (for Figure 1 ridge/CDF density!)
    (RES_DIR / "master_results.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    bg_rows = []
    for k, s in bg_rhos.items():
        for g, val in s.items():
            bg_rows.append({"cohort": k, "gene": g, "spearman_rho": round(float(val), 4)})
    pd.DataFrame(bg_rows).to_csv(RES_DIR / "module1_background_cdfs.csv.gz", index=False, compression="gzip")

    # Export PRISM 24Q2 drug matrix & PRISM 20Q2 AUC matrix for Figure 5
    drug_df.to_csv(RES_DIR / "module5_prism24_breast_payloads.csv")
    p20_piv.to_csv(RES_DIR / "module5_prism20_breast_auc.csv")
    print(f"\n[DONE] Frozen master_results.json -> {RES_DIR / 'master_results.json'}")


if __name__ == "__main__":
    main()
