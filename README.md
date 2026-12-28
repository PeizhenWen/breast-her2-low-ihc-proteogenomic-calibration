# HER2-Low Assay Variation and Six-Target ADC Proteogenomic Concordance in Breast Cancer

Reproducible Python and base-R analysis code, 50-fold cross-validation audit ledger, 48-model REML+KNHA verification inputs, and summary results accompanying the manuscript:

> **HER2-Low Assay Variation and Six-Target ADC Proteogenomic Concordance in Breast Cancer**
> Zhangyuan Gu, Peizhen Wen, Yongwei Lu, Hao Wei, Xingyan Gao, Cheng Wang

## Repository Contents

```text
.
├── code/
│   ├── 01_download_public_data.py        # Open-tier public cohort downloader (cBioPortal / PDC / GEO / Zenodo)
│   ├── stats_core.py                     # Logit-bootstrap OVL, fold-isolated CV, CV+ Mondrian conformal, REML+KNHA, permutations
│   ├── 02a_cohort_loaders.py             # Harmonized breast cancer cohort loaders (TCGA, CPTAC, Taiwan TSGH, Oslo2, SCAN-B, METABRIC, SMC, MBCProject, AURORA)
│   ├── 02b_adc_cohort_loaders.py         # Six-target ADC MS cohort loaders (APOLLO, Yonsei, CALGB 40601, PTRC, DepMap CCLE)
│   ├── 02c_adc_proteomics_helpers.py     # Multi-target proteogenomic helper routines
│   ├── 02d_run_proteogenomic_audit.py    # End-to-end audit pipeline (CLI: --data-dir, --out-dir)
│   ├── 02e_verify_reml_knha.R            # Independent base-R (v4.5.3) unrounded REML+KNHA verification across all 48 models
│   └── 03_generate_figures.py            # Vector PDF + 300-DPI PNG generator for Figures 1–3 and Supplementary Figures S1–S2
├── results/
│   ├── master_results.json               # Complete verified numerical ledger for all main and supplementary tables
│   ├── tcga_50fold_raw_ledger.csv        # Full 10×5 = 50-fold internal CV ledger (thresholds, event counts, per-fold AUROCs)
│   ├── tcga_within_fold_roc_50f.csv      # Vertically averaged 50-fold within-fold ROC curves (±1 SD)
│   ├── tcga_fold_isolated_oof.csv        # Single-split fold-isolated out-of-fold predictions
│   ├── reml_knha_r_input.csv             # Exact unrounded inputs for 48 REML+KNHA models (base-R cross-verification)
│   ├── moduleD_6target_per_cohort.csv    # Per-cohort six-target mRNA–MS correlations and benchmark controls
│   ├── moduleD_15pairs_reml_bh.csv       # 15-pair pooled protein co-expression matrix (7 clinical MS cohorts, N = 562)
│   ├── moduleD_all7ms_profiles.csv       # Harmonized 7-cohort MS cohort profiles
│   ├── multiverse_24spec.csv             # 24 normalization × purity × threshold sensitivity audit
│   └── plot_*.csv                        # Plotting summary tables for reproducible figure regeneration
└── environment/
    ├── python_environment.txt            # Exact Python package versions
    ├── r_session_info.txt                # Exact base-R session details
    └── manifest_sha256.json              # SHA-256 checksums for all tracked code and result artifacts
```

## Quick Verification Without Re-Downloading Raw Cohorts

1. **Verify all 48 REML+KNHA meta-analysis models against base R (zero external R packages required beyond `jsonlite`):**

```bash
Rscript code/02e_verify_reml_knha.R results/reml_knha_r_input.csv
```

All 48 Python REML+KNHA models (20 benchmark genes, 6 leave-Taiwan-out Western models, 6 HER2 non-amplified models, 15 co-expression pairs, and the exploratory payload axis) match base R version 4.5.3 within `max |Δρ| = 9.09 × 10⁻¹⁰` and `max |ΔP| = 5.17 × 10⁻⁹`.

2. **Regenerate all publication vector figures (Figures 1–3 and Supplementary Figures S1–S2) directly from `results/`:**

```bash
python3 code/03_generate_figures.py --results-dir results --out-dir figures
```

## Full End-to-End Pipeline From Public Raw Cohorts

```bash
python3 code/01_download_public_data.py
python3 code/02d_run_proteogenomic_audit.py --data-dir data/raw --out-dir results
Rscript code/02e_verify_reml_knha.R results/reml_knha_r_input.csv
python3 code/03_generate_figures.py --results-dir results --out-dir figures
```

## Data Sources and License

All 14 breast cancer datasets are openly accessible, de-identified public cohorts hosted by NCI Proteomic Data Commons (`PDC000120`, `PDC000173`, `PDC000408`, `PDC000461`, `PDC000582`, `PDC000695`, `PDC000757`), cBioPortal (TCGA-BRCA, CPTAC Prospective, METABRIC, Korea SMC, MBCProject, AURORA US Network, MSK ERBB2 2026), NCBI GEO (`GSE96058`, `GSE116335`), Mendeley Data (`SCAN-B v4`), DepMap/Gygi CCLE, and the Oslo2 HiRIEF proteogenomic release (`PMID: 30962452`). Code is released under the MIT License (`LICENSE`).
