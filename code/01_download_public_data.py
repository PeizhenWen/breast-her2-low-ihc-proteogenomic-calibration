#!/usr/bin/env python3
"""
Stage 0/1 Data Acquisition & SHA-256 Provenance Script for HER2-low proteogenomic calibration study:
HER2-Low and HER2-Ultralow Quantitative Transcriptomic-Proteomic Calibration
and T-DXd Eligibility Reclassification Across Multi-Continental Cohorts.

Downloads 100% real, instant-open public datasets (ZERO restricted/controlled
access, ZERO MSK-validating-MSK):
  1. SCAN-B Sweden: Staaf 2022 clinical table (N=9,206,  ESM) +
     GSE96058 SCAN-B RNA-seq (N=3,273 primary + 136 technical replicates, NCBI GEO FTP)
  2. TCGA-BRCA (US): brca_tcga & brca_tcga_pan_can_atlas_2018 via cBioPortal REST API
     (granular IHC 0/1+/2+/3+, FISH, RNA-seq, RPPA, GISTIC/linear CNA)
  3. Six Independent Quantitative MS Proteogenomic Cohorts (3 Continents):
     - US CPTAC Prospective BI Proteome (PDC000120 + cBioPortal brca_cptac_2020)
     - US CPTAC-TCGA Retrospective Proteome (PDC000173 + TCGA IHC link)
     - US PTRC CALGB40601 Neoadjuvant Trial Proteome (PDC000582 + sample_table_CRMpaper.xlsx)
     - US PTRC TNBC Proteome (PDC000408)
     - East Asia Taiwan Academia Sinica / TSGH Proteome (PDC000461 / PMID 42237381 ESM)
     - Europe Sweden Oslo2/Stockholm Johansson 2019 Proteome (PMID 30962452 ESM)
  4. UK/Canada METABRIC (brca_metabric, N=2,509, cBioPortal)
  5. East Asia Korea SMC (brca_smc_2018, N=187, cBioPortal)
  6. US MBCProject (brca_mbcproject_2022, N=379, cBioPortal)
  7. US AURORA US Network Matched Primary-Metastasis (brca_aurora_2023, N=155/55, cBioPortal)
  8. US MSK HER2-Low/HER2-Null T-DXd Targeted DNA Cohort (brca_msk_erbb2_2026, N=272;
     SOLE MSK study, strictly DNA ERBB2 CNA/mutation & survival anchor)
"""
import csv
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

import openpyxl
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "data/raw"
VER_DIR = BASE_DIR / "work/06_verification"
RAW_DIR.mkdir(parents=True, exist_ok=True)
VER_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (AcademicResearch/1.0; HER2CalibrationAudit)"}
SESSION = requests.Session()
SESSION.headers.update(HEADERS)

TARGET_GENES = [
    "ERBB2", "ESR1", "PGR", "MKI67", "GRB7", "PGAP3", "STARD3", "MIEN1",
    "GAPDH", "ACTB", "RPLP0", "TFRC", "GUSB", "EPCAM", "CDH1", "KRT19",
    "PTPRC", "CD3D", "FAP", "COL1A1", "TACSTD2", "ERBB3", "NECTIN4",
    "SLC39A6", "CD276", "TOP1", "ABCG2", "ABCB1", "EGFR", "FGFR4",
    "FOXA1", "GATA3", "BCL2", "CCNB1", "AURKA", "BIRC5", "MYBL2",
]
TARGET_GENE_SET = set(TARGET_GENES)

TAIWAN_UNIPROT_MAP = {
    "P04626": "ERBB2", "P03372": "ESR1", "P06401": "PGR", "P46013": "MKI67",
    "Q14451": "GRB7", "Q96FM1": "PGAP3", "Q14849": "STARD3", "Q9BRT3": "MIEN1",
    "P04406": "GAPDH", "P60709": "ACTB", "P05388": "RPLP0", "P02786": "TFRC",
    "P08236": "GUSB", "P16422": "EPCAM", "P12830": "CDH1", "P08727": "KRT19",
    "P08575": "PTPRC", "P04234": "CD3D", "Q12884": "FAP", "P02452": "COL1A1",
    "P09758": "TACSTD2", "P21860": "ERBB3", "Q96NY8": "NECTIN4",
    "Q13433": "SLC39A6", "Q5ZPR3": "CD276", "P11387": "TOP1",
    "Q9UNQ0": "ABCG2", "P08183": "ABCB1", "P00533": "EGFR", "P22455": "FGFR4",
    "P55317": "FOXA1", "P23771": "GATA3", "P10415": "BCL2",
}

MANIFEST_ENTRIES = []


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def record_file(path: Path, source_url: str, role: str, note: str):
    rel = str(path.relative_to(RAW_DIR))
    MANIFEST_ENTRIES.append({
        "relative_path": rel,
        "source_url": source_url,
        "downloaded_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "role": role,
        "note": note,
    })


def download_file(url: str, dest: Path, timeout: int = 120, retries: int = 3) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100:
        print(f"  [CACHE] {dest.name} ({dest.stat().st_size/1e6:.2f} MB)")
        return dest
    for attempt in range(1, retries + 1):
        try:
            with SESSION.get(url, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
            print(f"  [OK] {dest.name} ({dest.stat().st_size/1e6:.2f} MB)")
            return dest
        except Exception as e:
            print(f"  [WARN] attempt {attempt}/{retries} failed for {dest.name}: {e}")
            if attempt == retries:
                raise
            time.sleep(2 * attempt)
    return dest


# ---------------------------------------------------------------------------
# 1. SCAN-B Sweden (Staaf 2022 clinical N=9,206 + GSE96058 RNA-seq N=3,273+136)
# ---------------------------------------------------------------------------
def fetch_scanb():
    print("\n=== 1. SCAN-B Sweden (Staaf 2022 Clinical + GSE96058 RNA-seq) ===")
    d = RAW_DIR / "scanb"
    d.mkdir(parents=True, exist_ok=True)

    # 1a. Staaf 2022 clinical MOESM2 (N=9,206)
    u_clin = "https://static-content.springer.com/esm/art%3A10.1038%2Fs41523-022-00465-3/MediaObjects/41523_2022_465_MOESM2_ESM.xlsx"
    p_clin = download_file(u_clin, d / "scanb_staaf2022_clinical_MOESM2_ESM.xlsx")
    record_file(p_clin, u_clin, "primary_clinical", "SCAN-B v4 Staaf 2022 clinical + PAM50/ROR + 10yr outcomes (N=9,206)")

    # 1b. GSE96058 series matrices (GPL11154 & GPL18573)
    for plat in ("GPL11154", "GPL18573"):
        u_sm = f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96058/matrix/GSE96058-{plat}_series_matrix.txt.gz"
        p_sm = download_file(u_sm, d / f"GSE96058-{plat}_series_matrix.txt.gz")
        record_file(p_sm, u_sm, "primary_clinical", f"SCAN-B GSE96058 {plat} clinical metadata")

    # 1c. Resumable curl (--http1.1 -C - with stall detection) download of GSE96058 gzip,
    # extract exact 37-gene panel, then unlink temp 591MB .gz for disk hygiene!
    u_expr = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96058/suppl/GSE96058_gene_expression_3273_samples_and_136_replicates_transformed.csv.gz"
    p_sub = d / "GSE96058_selected_genes_3409.csv"
    p_tmp = d / ".tmp_GSE96058_expr.csv.gz"
    if not p_sub.exists() or p_sub.stat().st_size < 10000:
        print("  [DL] Resumable HTTP/1.1 download of GSE96058 expression gzip (591 MB)...", flush=True)
        for attempt in range(1, 15):
            rc = subprocess.call([
                "curl", "-fSL", "--http1.1", "-C", "-",
                "--connect-timeout", "20", "--speed-limit", "20000", "--speed-time", "20",
                "-o", str(p_tmp), u_expr
            ])
            sz = p_tmp.stat().st_size if p_tmp.exists() else 0
            print(f"    attempt {attempt}: rc={rc}, bytes={sz:,} ({sz/1e6:.1f} MB)", flush=True)
            if rc == 0 and sz > 580_000_000:
                break
            time.sleep(2)
        if not p_tmp.exists() or p_tmp.stat().st_size < 580_000_000:
            raise RuntimeError(f"GSE96058 download failed after retries: size={p_tmp.stat().st_size if p_tmp.exists() else 0}")
        print("  [PARSE] Extracting 37 target/control genes from local GSE96058 gzip...", flush=True)
        kept_rows = []
        found_genes = []
        with gzip.open(p_tmp, "rt", encoding="utf-8", errors="ignore") as gz:
            kept_rows.append(gz.readline())
            for ln in gz:
                comma = ln.find(",")
                if comma == -1:
                    continue
                gene = ln[:comma].strip().strip('"')
                if gene in TARGET_GENE_SET:
                    kept_rows.append(ln)
                    found_genes.append(gene)
        p_sub.write_text("".join(kept_rows), encoding="utf-8")
        p_tmp.unlink(missing_ok=True)
        print(f"  [OK] Extracted {len(found_genes)}/{len(TARGET_GENES)} genes from GSE96058 -> {p_sub.name} ({p_sub.stat().st_size/1e6:.2f} MB)", flush=True)
    else:
        print(f"  [CACHE] {p_sub.name} ({p_sub.stat().st_size/1e6:.2f} MB)")
    record_file(p_sub, u_expr, "primary_rnaseq", "SCAN-B GSE96058 log2(FPKM+0.1) expression for 37 target/control genes across 3,273 primary + 136 replicate tumors")


# ---------------------------------------------------------------------------
# 2. cBioPortal Helpers & 7 Breast Studies
# ---------------------------------------------------------------------------
def cb_get(endpoint: str, params=None):
    url = f"https://www.cbioportal.org/api/{endpoint.lstrip('/')}"
    for attempt in range(1, 4):
        try:
            r = SESSION.get(url, params=params, timeout=60)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if attempt == 3:
                raise
            time.sleep(2 * attempt)


def cb_post(endpoint: str, payload):
    url = f"https://www.cbioportal.org/api/{endpoint.lstrip('/')}"
    for attempt in range(1, 4):
        try:
            r = SESSION.post(url, json=payload, timeout=90)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if attempt == 3:
                raise
            time.sleep(2 * attempt)


def get_entrez_map(genes):
    res = cb_post("genes/fetch?geneIdType=HUGO_GENE_SYMBOL", list(genes))
    return {g["hugoGeneSymbol"]: g["entrezGeneId"] for g in res}


def fetch_cbioportal_clinical(study_id: str, out_dir: Path):
    for ctype, fname in [("PATIENT", f"{study_id}_clinical_patient.tsv"), ("SAMPLE", f"{study_id}_clinical_sample.tsv")]:
        dest = out_dir / fname
        if not dest.exists() or dest.stat().st_size < 100:
            rows = cb_get(f"studies/{study_id}/clinical-data", {"clinicalDataType": ctype, "pageSize": 200000})
            # Pivot to wide table
            id_col = "patientId" if ctype == "PATIENT" else "sampleId"
            rec = {}
            for x in rows:
                k = x[id_col]
                if k not in rec:
                    rec[k] = {"PATIENT_ID": x["patientId"]}
                    if ctype == "SAMPLE":
                        rec[k]["SAMPLE_ID"] = x["sampleId"]
                rec[k][x["clinicalAttributeId"]] = x["value"]
            df = pd.DataFrame(list(rec.values()))
            df.to_csv(dest, sep="\t", index=False)
            print(f"  [OK] {fname} ({len(df)} rows, {len(df.columns)} cols)")
        else:
            print(f"  [CACHE] {fname}")
        record_file(dest, f"https://www.cbioportal.org/api/studies/{study_id}/clinical-data?clinicalDataType={ctype}", "cbioportal_clinical", f"{study_id} {ctype} clinical attributes")


def fetch_cbioportal_mol(study_id: str, profile_id: str, entrez_map: dict, out_dir: Path, suffix: str):
    dest = out_dir / f"{study_id}_{suffix}.tsv"
    if not dest.exists() or dest.stat().st_size < 50:
        samples = [s["sampleId"] for s in cb_get(f"studies/{study_id}/samples", {"pageSize": 10000})]
        rev_entrez = {v: k for k, v in entrez_map.items()}
        eids = list(entrez_map.values())
        data = cb_post(f"molecular-profiles/{profile_id}/molecular-data/fetch", {
            "sampleIds": samples,
            "entrezGeneIds": eids,
        })
        rec = {}
        for row in data:
            sid = row["sampleId"]
            gene = rev_entrez.get(row["entrezGeneId"], str(row["entrezGeneId"]))
            rec.setdefault(sid, {"SAMPLE_ID": sid, "PATIENT_ID": row.get("patientId", "")})[gene] = row.get("value")
        df = pd.DataFrame(list(rec.values()))
        df.to_csv(dest, sep="\t", index=False)
        print(f"  [OK] {dest.name} ({len(df)} samples, {max(0, len(df.columns)-2)} genes)")
    else:
        print(f"  [CACHE] {dest.name}")
    record_file(dest, f"https://www.cbioportal.org/api/molecular-profiles/{profile_id}/molecular-data/fetch", "cbioportal_molecular", f"{study_id} {profile_id}")


def fetch_cbioportal_rppa(study_id: str, profile_id: str, out_dir: Path):
    """Fetch RPPA antibody-level data (generic-assay-data) for ERBB2 / ESR1 / controls."""
    dest = out_dir / f"{study_id}_rppa.tsv"
    if not dest.exists() or dest.stat().st_size < 50:
        # First try molecular-data/fetch with entrezGeneIds (older cBioPortal studies store RPPA as gene-level!)
        entrez_map = get_entrez_map(TARGET_GENES)
        samples = [s["sampleId"] for s in cb_get(f"studies/{study_id}/samples", {"pageSize": 10000})]
        rev_entrez = {v: k for k, v in entrez_map.items()}
        data = cb_post(f"molecular-profiles/{profile_id}/molecular-data/fetch", {
            "sampleIds": samples,
            "entrezGeneIds": list(entrez_map.values()),
        })
        rec = {}
        for row in data:
            sid = row["sampleId"]
            gene = rev_entrez.get(row["entrezGeneId"], str(row["entrezGeneId"]))
            rec.setdefault(sid, {"SAMPLE_ID": sid, "PATIENT_ID": row.get("patientId", "")})[gene] = row.get("value")
        df = pd.DataFrame(list(rec.values()))
        df.to_csv(dest, sep="\t", index=False)
        print(f"  [OK] {dest.name} ({len(df)} samples, {max(0, len(df.columns)-2)} RPPA proteins)")
    else:
        print(f"  [CACHE] {dest.name}")
    record_file(dest, f"https://www.cbioportal.org/api/molecular-profiles/{profile_id}/molecular-data/fetch", "cbioportal_rppa", f"{study_id} RPPA protein quantification")


def fetch_all_cbioportal():
    print("\n=== 2. cBioPortal 7 Studies (TCGA, CPTAC, METABRIC, Korea SMC, MBCProject, AURORA, MSK-ERBB2) ===")
    d = RAW_DIR / "cbioportal"
    d.mkdir(parents=True, exist_ok=True)
    entrez_map = get_entrez_map(TARGET_GENES)
    print(f"  Resolved {len(entrez_map)}/{len(TARGET_GENES)} HUGO -> Entrez IDs")

    # 2a. TCGA Firehose Legacy (granular IHC 0/1+/2+/3+, FISH, RNA-seq, RPPA, MS protein, CNA)
    fetch_cbioportal_clinical("brca_tcga", d)
    fetch_cbioportal_mol("brca_tcga", "brca_tcga_rna_seq_v2_mrna", entrez_map, d, "mrna_rsem")
    fetch_cbioportal_rppa("brca_tcga", "brca_tcga_rppa", d)
    fetch_cbioportal_mol("brca_tcga", "brca_tcga_protein_quantification", entrez_map, d, "ms_protein")
    fetch_cbioportal_mol("brca_tcga", "brca_tcga_gistic", entrez_map, d, "gistic")
    fetch_cbioportal_mol("brca_tcga", "brca_tcga_linear_CNA", entrez_map, d, "linear_cna")

    # 2b. TCGA PanCanAtlas 2018 (PAM50 SUBTYPE + OS/PFS/DSS)
    fetch_cbioportal_clinical("brca_tcga_pan_can_atlas_2018", d)

    # 2c. CPTAC 2020 (N=122 paired TMT10 MS, RNA-seq, clinical IHC, ischemia, ESTIMATE purity)
    fetch_cbioportal_clinical("brca_cptac_2020", d)
    fetch_cbioportal_mol("brca_cptac_2020", "brca_cptac_2020_rna_seq_v2_mrna", entrez_map, d, "mrna")
    fetch_cbioportal_mol("brca_cptac_2020", "brca_cptac_2020_protein_quantification", entrez_map, d, "ms_protein")
    fetch_cbioportal_mol("brca_cptac_2020", "brca_cptac_2020_gistic", entrez_map, d, "gistic")
    fetch_cbioportal_mol("brca_cptac_2020", "brca_cptac_2020_log2CNA", entrez_map, d, "log2cna")

    # 2d. METABRIC (N=2,509 UK/Canada microarray + clinical + survival)
    fetch_cbioportal_clinical("brca_metabric", d)
    fetch_cbioportal_mol("brca_metabric", "brca_metabric_mrna", entrez_map, d, "mrna_microarray")
    fetch_cbioportal_mol("brca_metabric", "brca_metabric_cna", entrez_map, d, "gistic")

    # 2e. Korea SMC (N=187 East Asian RNA-seq TPM + IHC + tumor purity)
    fetch_cbioportal_clinical("brca_smc_2018", d)
    fetch_cbioportal_mol("brca_smc_2018", "brca_smc_2018_mrna_seq_tpm", entrez_map, d, "mrna_tpm")

    # 2f. MBCProject (N=379 metastatic granular BX_HER2IHC + RNA-seq)
    fetch_cbioportal_clinical("brca_mbcproject_2022", d)
    fetch_cbioportal_mol("brca_mbcproject_2022", "brca_mbcproject_2022_rna_seq_v2_mrna", entrez_map, d, "mrna")
    fetch_cbioportal_mol("brca_mbcproject_2022", "brca_mbcproject_2022_gistic", entrez_map, d, "gistic")

    # 2g. AURORA US Network (N=155 samples / 55 pts matched primary-metastasis RNA-seq + CNA)
    fetch_cbioportal_clinical("brca_aurora_2023", d)
    fetch_cbioportal_mol("brca_aurora_2023", "brca_aurora_2023_rna_seq_v2_mrna_median_all_sample_Zscores", entrez_map, d, "mrna_z")
    fetch_cbioportal_mol("brca_aurora_2023", "brca_aurora_2023_log2CNA", entrez_map, d, "log2cna")

    # 2h. MSK HER2-Low & HER2-Null T-DXd Targeted DNA Cohort (SOLE MSK cohort! Download full datahub tarball incl. hg19 seg!)
    u_msk = "https://datahub.assets.cbioportal.org/brca_msk_erbb2_2026.tar.gz"
    p_msk = download_file(u_msk, d / "brca_msk_erbb2_2026.tar.gz")
    record_file(p_msk, u_msk, "msk_tdxd_dna_only", "Sole MSK cohort (N=272 T-DXd-treated HER2-low/null MBC; targeted DNA GISTIC/hg19.seg/mutations + OS)")


# ---------------------------------------------------------------------------
# 3. NCI PDC Mass-Spectrometry Proteomes + Taiwan PDC000461 + Sweden Johansson 2019
# ---------------------------------------------------------------------------
def pdc_graphql(query: str, variables=None, timeout: int = 90):
    url = "https://pdc.cancer.gov/graphql"
    for attempt in range(1, 4):
        try:
            r = SESSION.post(url, json={"query": query, "variables": variables or {}}, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if attempt == 3:
                raise
            time.sleep(2 * attempt)


def fetch_pdc_and_international_ms():
    print("\n=== 3. Six Independent Quantitative MS Proteomes (US PDC + East Asia Taiwan + Europe Sweden) ===")
    d = RAW_DIR / "proteomics"
    d.mkdir(parents=True, exist_ok=True)

    # 3a. Live PDC quantDataMatrix for PDC000120, PDC000173, PDC000582, PDC000408
    for pid, label in [
        ("PDC000120", "CPTAC Prospective BI TMT10 Proteome"),
        ("PDC000173", "CPTAC-TCGA Retrospective iTRAQ4 Proteome"),
        ("PDC000582", "PTRC CALGB40601 Neoadjuvant Trial TMT16 Proteome"),
        ("PDC000408", "PTRC TNBC TMT11 Proteome"),
    ]:
        dest = d / f"{pid}_quant_selected_genes.tsv"
        if not dest.exists() or dest.stat().st_size < 100:
            q = 'query($id: String!) { quantDataMatrix(pdc_study_id: $id, data_type: "log2_ratio", acceptDUA: true) }'
            res = pdc_graphql(q, {"id": pid}, timeout=120)
            mat = res.get("data", {}).get("quantDataMatrix") or []
            if not mat:
                raise RuntimeError(f"Empty quantDataMatrix for {pid}")
            header = mat[0]
            kept = [row for row in mat[1:] if row and str(row[0]).upper() in TARGET_GENE_SET]
            with open(dest, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f, delimiter="\t")
                w.writerow(header)
                w.writerows(kept)
            print(f"  [OK] {dest.name} ({len(kept)} target genes x {len(header)-1} aliquots; total PDC genes={len(mat)-1})")
        else:
            print(f"  [CACHE] {dest.name}")
        record_file(dest, f"https://pdc.cancer.gov/graphql?pdc_study_id={pid}", "pdc_ms_proteome", f"{pid}: {label}")

    # 3b. PDC clinical/sample metadata files via signedUrl (small spreadsheets)
    pdc_meta_targets = [
        ("PDC000120", "Other Metadata", "S039_BRCA_prospective_clinical_data_r2.xlsx"),
        ("PDC000173", "Other Metadata", "CPTAC_TCGA_BreastCancer_select_clinical_data_r1.xlsx"),
        ("PDC000173", "Other Metadata", "CPTAC_TCGA_Breast_Cancer_iTRAQ_Sample_Mapping.xlsx"),
        ("PDC000582", "Supplementary Data", "sample_table_CRMpaper.xlsx"),
    ]
    for pid, cat, fname in pdc_meta_targets:
        dest = d / f"{pid}_{fname}"
        if not dest.exists() or dest.stat().st_size < 100:
            q = f'{{ filesPerStudy(pdc_study_id: "{pid}", data_category: "{cat}", acceptDUA: true) {{ file_name signedUrl {{ url }} }} }}'
            res = pdc_graphql(q)
            files = res.get("data", {}).get("filesPerStudy") or []
            match = [f for f in files if f["file_name"] == fname]
            if match and match[0].get("signedUrl", {}).get("url"):
                download_file(match[0]["signedUrl"]["url"], dest)
            else:
                print(f"  [WARN] Could not get signedUrl for {pid}/{fname}")
                continue
        else:
            print(f"  [CACHE] {dest.name}")
        record_file(dest, f"https://pdc.cancer.gov/graphql?pdc_study_id={pid}&file={fname}", "pdc_clinical", f"{pid} clinical/sample mapping")

    # 3c. East Asia Taiwan Academia Sinica / TSGH Proteogenomics (PDC000461 / PMID 42237381)
    u_tw = "https://static-content.springer.com/esm/art%3A10.1186%2Fs12943-026-02701-x/MediaObjects/12943_2026_2701_MOESM3_ESM.zip"
    p_tw_zip = RAW_DIR / "taiwan_pdc000461_moesm3.zip"
    download_file(u_tw, p_tw_zip, timeout=180)
    record_file(p_tw_zip, u_tw, "east_asia_ms_proteome", "Taiwan Academia Sinica / TSGH Breast Proteogenomics (PDC000461 / PMID 42237381; n=140 clinical IHC 0/1+/2+/3+, 138 RNA-seq, 118 TMT10 MS)")

    tw_clin_csv = d / "taiwan_pdc000461_clinical_140.csv"
    tw_rna_csv = d / "taiwan_pdc000461_rna_selected.csv"
    tw_ms_csv = d / "taiwan_pdc000461_ms_selected.csv"
    if not (tw_clin_csv.exists() and tw_rna_csv.exists() and tw_ms_csv.exists()):
        tw_dir = RAW_DIR / "taiwan_pdc000461"
        if not (tw_dir / "Table S1.xlsx").exists():
            tw_dir.mkdir(parents=True, exist_ok=True)
            subprocess.check_call(["bsdtar", "-xf", str(p_tw_zip), "-C", str(tw_dir)])
        wb = openpyxl.loadworkbook(tw_dir / "Table S1.xlsx", read_only=True)
        # Clinical
        ws_c = wb["Table S1Ａ_clinical_140patients"]
        rows_c = list(ws_c.iter_rows(values_only=True))
        df_c = pd.DataFrame(rows_c[3:], columns=rows_c[2]).dropna(how="all")
        df_c.to_csv(tw_clin_csv, index=False)
        # RNA
        ws_r = wb["Table S1E_geneExpression_log2TN"]
        r_head = None
        r_kept = []
        for i, row in enumerate(ws_r.iter_rows(values_only=True)):
            if i == 2:
                r_head = list(row)
            elif i >= 3 and row[0] and str(row[0]).upper() in TARGET_GENE_SET:
                r_kept.append(list(row))
        pd.DataFrame(r_kept, columns=r_head).to_csv(tw_rna_csv, index=False)
        # MS Proteome
        ws_p = wb["TableS1F_proteome_log2TN"]
        p_head = None
        p_kept = []
        seen_genes = set()
        for i, row in enumerate(ws_p.iter_rows(values_only=True)):
            if i == 2:
                p_head = ["Gene", "Accession"] + list(row[1:])
            elif i >= 3 and row[0]:
                acc = str(row[0]).split("-")[0].split(";")[0].strip()
                if acc in TAIWAN_UNIPROT_MAP and TAIWAN_UNIPROT_MAP[acc] not in seen_genes:
                    g = TAIWAN_UNIPROT_MAP[acc]
                    seen_genes.add(g)
                    p_kept.append([g, row[0]] + list(row[1:]))
        pd.DataFrame(p_kept, columns=p_head).to_csv(tw_ms_csv, index=False)
        wb.close()
        # Clean up extracted 86 MB xlsx copies to keep disk lean (original 7z archive retained & SHA256-verified!)
        for f in tw_dir.glob("*.xlsx"):
            f.unlink()
        try:
            tw_dir.rmdir()
        except OSError:
            pass
        print(f"  [OK] Extracted Taiwan PDC000461: clinical={len(df_c)}, RNA={len(r_kept)} genes, MS={len(p_kept)} proteins")
    record_file(tw_clin_csv, u_tw, "east_asia_clinical", "Extracted Taiwan PDC000461 clinical table (n=140)")
    record_file(tw_rna_csv, u_tw, "east_asia_rnaseq", "Extracted Taiwan PDC000461 RNA-seq target panel (n=138)")
    record_file(tw_ms_csv, u_tw, "east_asia_ms_proteome", "Extracted Taiwan PDC000461 TMT10 MS target panel (n=118)")

    # 3d. Europe Sweden Johansson 2019 (PMID 30962452, n=45 TMT10 MS proteome)
    u_se = "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-019-09018-y/MediaObjects/41467_2019_9018_MOESM3_ESM.xlsx"
    p_se = download_file(u_se, d / "johansson2019_sweden_ms_MOESM3_ESM.xlsx", timeout=120)
    record_file(p_se, u_se, "europe_ms_proteome", "Sweden Johansson Nat Commun 2019 (PMID 30962452) TMT10 MS proteome & tumor annotations (n=45)")


def write_checksums():
    print("\n=== 4. Freezing SHA256SUMS.txt & raw_data_sha256.json ===")
    # Deduplicate by relative_path
    seen = {}
    for entry in MANIFEST_ENTRIES:
        seen[entry["relative_path"]] = entry
    entries = [seen[k] for k in sorted(seen.keys())]

    sha_lines = [f"{e['sha256']}  {e['relative_path']}" for e in entries]
    (RAW_DIR / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    payload = {
        "topic_id": "HER2Low",
        "article": "HER2-low proteogenomic study",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_files": len(entries),
        "total_bytes": sum(e["bytes"] for e in entries),
        "files": entries,
    }
    (RAW_DIR / "DATA_MANIFEST.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (VER_DIR / "raw_data_sha256.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"  [OK] SHA256SUMS.txt & raw_data_sha256.json written ({len(entries)} files, {payload['total_bytes']/1e6:.2f} MB total)")


def main():
    fetch_all_cbioportal()
    fetch_pdc_and_international_ms()
    fetch_scanb()
    write_checksums()
    # Self-verify shasum -a 256 -c
    out = subprocess.check_output(["shasum", "-a", "256", "-c", "SHA256SUMS.txt"], cwd=RAW_DIR, text=True)
    ok_cnt = sum(1 for ln in out.splitlines() if ln.endswith(": OK"))
    print(f"\n[VERIFIED] shasum -a 256 -c SHA256SUMS.txt -> {ok_cnt} files OK!")


if __name__ == "__main__":
    main()
