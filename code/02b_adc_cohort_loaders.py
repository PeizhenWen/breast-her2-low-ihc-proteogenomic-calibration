#!/usr/bin/env python3
"""
Modular Multi-Continental Data Loaders for Six-target ADC proteogenomic study:
Loads and harmonizes strictly WITHIN each independent cohort (ZERO cross-cohort raw MS intensity pooling!):
  1. US CPTAC Prospective (PDC000120 / brca_cptac_2020, n=122 paired MS + RNA + CNA + Purity + Cold Ischemia)
  2. US CPTAC-TCGA Retrospective (PDC000173 / brca_tcga, n=105 paired MS + RNA + CNA + 876 RPPA + 1,082 RNA-seq)
  3. US PTRC CALGB 40601 HER2+ Trial (PDC000582 + GSE116335, n=54 unique patients, 33 paired pretreatment MS + RNA)
  4. US APOLLO-BRCA-1 (PDC000757, n=69 tumors via official PDC GraphQL gene_id UUID map)
  5. East Asia Taiwan Academia Sinica (PDC000461, PMID 42237381, n=118 MS, 116 paired MS + RNA via UniProt map)
  6. East Asia South Korea Yonsei TNBC (PDC000695, PMID 41975515, n=50 TNBC MS via UniProt map)
  7. Europe Sweden Oslo2 Johansson 2019 (PMID 30962452, n=45 MS + 9,856-gene official mRNA-protein Spearman table)
  8. Population-Scale Translation: SCAN-B (n=3,207 RNA-seq TPM) & METABRIC (n=1,980 microarray)
  9. Pure-Tumor-Cell Pharmacogenomics: Gygi CCLE TMT Proteomics + DepMap 24Q4 (RNA + CRISPR) + PRISM 24Q2 & 20Q2
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ADC_TARGETS = ["ERBB2", "TACSTD2", "ERBB3", "NECTIN4", "SLC39A6", "CD276"]
TARGET_DISPLAY = {
    "ERBB2": "HER2 (ERBB2)",
    "TACSTD2": "TROP2 (TACSTD2)",
    "ERBB3": "HER3 (ERBB3)",
    "NECTIN4": "NECTIN4",
    "SLC39A6": "LIV1 (SLC39A6)",
    "CD276": "B7-H3 (CD276)",
}
POS_CONTROLS = ["ESR1", "PGR", "GATA3", "MKI67"]
NEG_CONTROLS = ["RPL5", "RPL11", "RPL23", "RPS6", "RPS19", "PSMA1", "PSMA2", "PSMB5", "PSMC2", "PSMD2"]

TOP1_GENES = ["TOP1", "SLFN11", "ABCG2", "TDP1", "PARP1", "ATM", "ATR", "CHEK1", "XRCC1"]
MICROTUBULE_GENES = ["TUBB3", "TUBA1A", "MAPT", "STMN1", "ABCB1", "ABCC1", "ABCC2", "ABCC4"]
LYSOSOMAL_GENES = ["CTSB", "CTSL", "CTSD", "LAMP1", "LAMP2", "RAB5A", "RAB7A", "SLC46A3", "CAV1", "CLTC"]
STROMA_GENES = ["FAP", "COL1A1", "COL1A2", "FN1", "ACTA2", "PDGFRB"]
IMMUNE_GENES = ["PTPRC", "CD3D", "CD3E", "CD8A", "CD68", "STAT1", "CXCL9"]


def canon_sym(s: str) -> str:
    if not isinstance(s, str):
        return ""
    g = s.strip().upper()
    if g == "PVRL4":
        return "NECTIN4"
    return g


def load_uniprot_map(raw_dir: Path) -> dict:
    up = pd.read_csv(raw_dir / "mappings/uniprot_human_sprot_map.tsv.gz", sep="\t")
    u2g = {}
    for acc, gprim in zip(up["Entry"].astype(str), up["Gene Names (primary)"].fillna("").astype(str)):
        sym = canon_sym(gprim.split()[0] if gprim.strip() else "")
        if sym:
            u2g[acc.strip()] = sym
    return u2g


def robust_mad_z(df: pd.DataFrame) -> pd.DataFrame:
    """Within-cohort gene-wise robust Z-score using median & MAD (1.4826 * MAD, fallback SD)."""
    med = df.median(axis=1)
    mad = (df.sub(med, axis=0)).abs().median(axis=1) * 1.4826
    sd = df.std(axis=1)
    scale = mad.where(mad > 1e-6, sd).replace(0, np.nan)
    return df.sub(med, axis=0).div(scale, axis=0)


def _derive_subtype(er, pr, her2, pam50=None):
    e = str(er).strip().lower()
    p = str(pr).strip().lower()
    h = str(her2).strip().lower()
    if any(k in h for k in ("pos", "equivocal_pos", "amplified", "3+", "1")):
        if "neg" not in h and h != "0":
            return "HER2+"
    hr_pos = ("pos" in e or "positve" in e or e == "1") or ("pos" in p or "positve" in p or p == "1")
    hr_neg = ("neg" in e or e == "0") and ("neg" in p or p == "0" or p in ("nan", "", "na", "none"))
    h_neg = ("neg" in h or h in ("0", "1+", "low", "her2-"))
    if hr_pos and h_neg:
        return "HR+/HER2-"
    if hr_neg and h_neg:
        return "TNBC"
    # Fallback to PAM50 only if IHC missing
    pm = str(pam50).strip().lower()
    if "her2" in pm:
        return "HER2+"
    if "basal" in pm:
        return "TNBC"
    if "lum" in pm:
        return "HR+/HER2-"
    return "Other/Unknown"


def load_cptac_prospective(raw_dir: Path) -> dict:
    """US CPTAC Prospective (PDC000120 / brca_cptac_2020, n=122)."""
    cb = raw_dir / "cbioportal"
    prot = pd.read_csv(cb / "brca_cptac_2020_protein_panel.tsv", sep="\t").drop(columns=["entrezGeneId"])
    prot["hugoGeneSymbol"] = prot["hugoGeneSymbol"].map(canon_sym)
    prot = prot.groupby("hugoGeneSymbol").first()

    rna = pd.read_csv(cb / "brca_cptac_2020_mrna_panel.tsv", sep="\t").drop(columns=["entrezGeneId"])
    rna["hugoGeneSymbol"] = rna["hugoGeneSymbol"].map(canon_sym)
    rna = rna.groupby("hugoGeneSymbol").first()

    cna = pd.read_csv(cb / "brca_cptac_2020_cna_panel.tsv", sep="\t").drop(columns=["entrezGeneId"])
    cna["hugoGeneSymbol"] = cna["hugoGeneSymbol"].map(canon_sym)
    cna = cna.groupby("hugoGeneSymbol").first()

    # Background 1,500-gene proteome-wide matrices for exact CDF percentile rank
    bg_p = pd.read_csv(cb / "brca_cptac_2020_bg1500_protein.tsv.gz", sep="\t", index_col=0)
    bg_p.index = [canon_sym(x) for x in bg_p.index]
    bg_p = bg_p[~bg_p.index.duplicated(keep="first")]

    bg_r = pd.read_csv(cb / "brca_cptac_2020_bg1500_mrna.tsv.gz", sep="\t", index_col=0)
    bg_r.index = [canon_sym(x) for x in bg_r.index]
    bg_r = bg_r[~bg_r.index.duplicated(keep="first")]

    # Merge clinical sample & patient tables
    cs = pd.read_csv(cb / "brca_cptac_2020_clinical_sample.tsv", sep="\t")
    cp = pd.read_csv(cb / "brca_cptac_2020_clinical_patient.tsv", sep="\t")
    clin = cs.merge(cp, on="patientId", how="left").set_index("sampleId")

    subtypes = {}
    for sid, row in clin.iterrows():
        if str(row.get("TNBC_UPDATED_CLINICAL_STATUS", "")).strip().lower() in ("positive", "yes", "tnbc", "true"):
            subtypes[sid] = "TNBC"
        else:
            subtypes[sid] = _derive_subtype(
                row.get("ER_UPDATED_CLINICAL_STATUS"),
                row.get("PR_CLINICAL_STATUS"),
                row.get("ERBB2_UPDATED_CLINICAL_STATUS"),
                row.get("PAM50"),
            )
    clin["subtype"] = pd.Series(subtypes)
    for col in ("ESTIMATE_TUMORPURITY", "ESTIMATE_STROMAL_SCORE", "ESTIMATE_IMMUNE_SCORE", "ISCHEMIA_TIME_IN_MINUTES", "AGE"):
        if col in clin.columns:
            clin[col] = pd.to_numeric(clin[col], errors="coerce")

    # Align exact common samples
    common = sorted(set(prot.columns) & set(rna.columns) & set(clin.index))
    return {
        "name": "CPTAC_Prospective_US",
        "pdc_id": "PDC000120",
        "region": "North America (US)",
        "ancestry_group": "West",
        "prot": prot[common].apply(pd.to_numeric, errors="coerce"),
        "rna": rna[common].apply(pd.to_numeric, errors="coerce"),
        "cna": cna.reindex(columns=common).apply(pd.to_numeric, errors="coerce"),
        "bg_prot": bg_p.reindex(columns=common).apply(pd.to_numeric, errors="coerce"),
        "bg_rna": bg_r.reindex(columns=common).apply(pd.to_numeric, errors="coerce"),
        "clin": clin.loc[common],
        "has_rna": True,
    }


def load_tcga_cptac_and_rppa(raw_dir: Path) -> dict:
    """US CPTAC-TCGA Retrospective (PDC000173, n=105 MS) + TCGA PanCanAtlas (n=876 RPPA, n=1,082 RNA)."""
    cb = raw_dir / "cbioportal"
    ms = pd.read_csv(cb / "tcga_cptac_ms_panel.tsv", sep="\t").drop(columns=["entrezGeneId"])
    ms["hugoGeneSymbol"] = ms["hugoGeneSymbol"].map(canon_sym)
    ms = ms.groupby("hugoGeneSymbol").first()

    rppa = pd.read_csv(cb / "tcga_rppa_panel.tsv", sep="\t").drop(columns=["entrezGeneId"])
    rppa["hugoGeneSymbol"] = rppa["hugoGeneSymbol"].map(canon_sym)
    rppa = rppa.groupby("hugoGeneSymbol").first()

    rna_raw = pd.read_csv(cb / "tcga_mrna_panel.tsv", sep="\t").drop(columns=["entrezGeneId"])
    rna_raw["hugoGeneSymbol"] = rna_raw["hugoGeneSymbol"].map(canon_sym)
    rna = np.log2(rna_raw.groupby("hugoGeneSymbol").first().apply(pd.to_numeric, errors="coerce").clip(lower=0) + 1.0)

    cna = pd.read_csv(cb / "tcga_cna_panel.tsv", sep="\t").drop(columns=["entrezGeneId"])
    cna["hugoGeneSymbol"] = cna["hugoGeneSymbol"].map(canon_sym)
    cna = cna.groupby("hugoGeneSymbol").first().apply(pd.to_numeric, errors="coerce")

    bg_p = pd.read_csv(cb / "tcga_bg1500_ms.tsv.gz", sep="\t", index_col=0)
    bg_p.index = [canon_sym(x) for x in bg_p.index]
    bg_p = bg_p[~bg_p.index.duplicated(keep="first")]

    bg_r_raw = pd.read_csv(cb / "tcga_bg1500_mrna.tsv.gz", sep="\t", index_col=0)
    bg_r_raw.index = [canon_sym(x) for x in bg_r_raw.index]
    bg_r = np.log2(bg_r_raw[~bg_r_raw.index.duplicated(keep="first")].apply(pd.to_numeric, errors="coerce").clip(lower=0) + 1.0)

    # Clinical IHC/FISH from official Firehose brca_tcga + PanCanAtlas subtype
    cs_pc = pd.read_csv(cb / "brca_tcga_pan_can_atlas_2018_clinical_sample.tsv", sep="\t")
    cp_pc = pd.read_csv(cb / "brca_tcga_pan_can_atlas_2018_clinical_patient.tsv", sep="\t")
    cp_ihc = pd.read_csv(cb / "brca_tcga_clinical_patient.tsv", sep="\t")
    clin = cs_pc.merge(cp_pc, on="patientId", how="left").merge(
        cp_ihc[[c for c in ["patientId", "ER_STATUS_BY_IHC", "PR_STATUS_BY_IHC", "IHC_HER2", "HER2_FISH_STATUS"] if c in cp_ihc.columns]],
        on="patientId", how="left", suffixes=("", "_ihc")
    ).set_index("sampleId")

    def _tcga_sub(row):
        er = str(row.get("ER_STATUS_BY_IHC", "")).strip().lower()
        pr = str(row.get("PR_STATUS_BY_IHC", "")).strip().lower()
        h2 = str(row.get("IHC_HER2", "")).strip().lower()
        fish = str(row.get("HER2_FISH_STATUS", "")).strip().lower()
        h2_final = h2
        if "equivocal" in h2 or h2 in ("", "nan", "indeterminate"):
            if "pos" in fish:
                h2_final = "positive"
            elif "neg" in fish:
                h2_final = "negative"
        return _derive_subtype(er, pr, h2_final, row.get("SUBTYPE"))

    clin["subtype"] = clin.apply(_tcga_sub, axis=1)

    common_ms = sorted(set(ms.columns) & set(rna.columns) & set(clin.index))
    common_rppa = sorted(set(rppa.columns) & set(rna.columns) & set(clin.index))
    common_rna = sorted(set(rna.columns) & set(clin.index))

    return {
        "name": "CPTAC_TCGA_US",
        "pdc_id": "PDC000173",
        "region": "North America (US)",
        "ancestry_group": "West",
        "prot": ms[common_ms].apply(pd.to_numeric, errors="coerce"),
        "rna": rna[common_ms],
        "cna": cna.reindex(columns=common_ms),
        "bg_prot": bg_p.reindex(columns=common_ms).apply(pd.to_numeric, errors="coerce"),
        "bg_rna": bg_r.reindex(columns=common_ms),
        "clin": clin.loc[common_ms],
        "has_rna": True,
        # Full TCGA RPPA & RNA-seq orthogonal cohorts
        "rppa_prot": rppa[common_rppa].apply(pd.to_numeric, errors="coerce"),
        "rppa_rna": rna[common_rppa],
        "rppa_cna": cna.reindex(columns=common_rppa),
        "rppa_clin": clin.loc[common_rppa],
        "full_rna": rna[common_rna],
        "full_clin": clin.loc[common_rna],
    }


def load_calgb40601(raw_dir: Path) -> dict:
    """US PTRC CALGB 40601 HER2+ Trial (PDC000582 + GSE116335): deduplicated to unique baseline patients."""
    pdc = raw_dir / "pdc_ms"
    p582 = pd.read_csv(pdc / "PDC000582_quant_log2ratio.tsv.gz", sep="\t", index_col=0)
    p582.index = [canon_sym(x) for x in p582.index]
    p582 = p582[~p582.index.duplicated(keep="first")].apply(pd.to_numeric, errors="coerce")

    # Collapse replicate pretreatment aliquots (_1, _2) strictly to unique patient-level baseline mean (0 pseudoreplication!)
    pt_cols = {}
    for c in p582.columns:
        m = re.search(r":x(\d+)_(\d+)$", c)
        if m:
            pt_cols.setdefault(m.group(1), []).append(c)
    prot_pt = pd.DataFrame({pt: p582[cols].mean(axis=1) for pt, cols in sorted(pt_cols.items())}, index=p582.index)

    # Load GSE116335 pretreatment RNA-seq (log2 UQN1000)
    gse = pd.read_csv(pdc / "GSE116335_CALGB40601_265Pre_star-salmon_UQN1000.txt.gz", sep="\t", index_col=0)
    gse.index = [canon_sym(x) for x in gse.index]
    gse = gse[~gse.index.duplicated(keep="first")].apply(pd.to_numeric, errors="coerce")
    gse_log = np.log2(gse.clip(lower=0) + 1.0)

    gse_num = {}
    for c in gse_log.columns:
        m = re.search(r"CALGB(\d+)", c)
        if m:
            gse_num[m.group(1)] = c

    paired_pts = sorted(set(prot_pt.columns) & set(gse_num.keys()))
    rna_paired = pd.DataFrame({pt: gse_log[gse_num[pt]] for pt in paired_pts}, index=gse_log.index)

    clin = pd.DataFrame(index=prot_pt.columns)
    clin["subtype"] = "HER2+"  # CALGB 40601 enrolled exclusively HER2+ early breast cancer
    clin["paired_rna"] = clin.index.isin(paired_pts)

    return {
        "name": "CALGB40601_US",
        "pdc_id": "PDC000582",
        "region": "North America (US)",
        "ancestry_group": "West",
        "prot": prot_pt,
        "rna": rna_paired,
        "paired_ids": paired_pts,
        "bg_prot": prot_pt[paired_pts],
        "bg_rna": rna_paired,
        "clin": clin,
        "has_rna": True,
    }


def load_apollo_brca(raw_dir: Path) -> dict:
    """US APOLLO-BRCA-1 (PDC000757, n=68 tumors via official PDC GraphQL gene_id UUID map)."""
    umap = json.loads((raw_dir / "mappings/pdc_gene_uuid_map.json").read_text())["uuid_to_gene"]
    df = pd.read_csv(raw_dir / "pdc_ms/PDC000757_quant_log2ratio.tsv.gz", sep="\t")
    df["sym"] = df.iloc[:, 0].map(umap).map(canon_sym)
    df = df.dropna(subset=["sym"])
    df = df[df["sym"] != ""]
    # Drop BOTH left metadata columns (Gene/Aliquot UUID + gene_name) so only the 68 real tumor aliquots remain!
    drop_cols = [c for c in [df.columns[0], "gene_name"] if c in df.columns]
    prot = df.drop(columns=drop_cols).groupby("sym").first().apply(pd.to_numeric, errors="coerce")
    # Clean aliquot column names to unique patient/aliquot IDs
    prot.columns = [c.split(":")[-1] for c in prot.columns]
    clin = pd.DataFrame(index=prot.columns)
    clin["subtype"] = "Mixed/All"
    return {
        "name": "APOLLO_BRCA1_US",
        "pdc_id": "PDC000757",
        "region": "North America (US)",
        "ancestry_group": "West",
        "prot": prot,
        "clin": clin,
        "has_rna": False,
    }


def load_taiwan_pdc000461(raw_dir: Path, u2g: dict) -> dict:
    """East Asia Taiwan Academia Sinica (PDC000461, PMID 42237381, n=118 proteomes, n=116 paired MS + RNA)."""
    tw_p = raw_dir / "europe_asia_ms/taiwan_pdc000461/Table S1.xlsx"
    tw_a = pd.read_excel(tw_p, sheet_name="Table S1Ａ_clinical_140patients", header=2)
    tw_f = pd.read_excel(tw_p, sheet_name="TableS1F_proteome_log2TN", header=2)
    tw_e = pd.read_excel(tw_p, sheet_name="Table S1E_geneExpression_log2TN", header=2)

    tw_f["acc"] = tw_f["Accession"].astype(str).str.split("-").str[0].str.strip()
    tw_f["sym"] = tw_f["acc"].map(u2g).fillna("").map(canon_sym)
    tw_f = tw_f[tw_f["sym"] != ""]
    pcols_raw = [c for c in tw_f.columns if c not in ("Accession", "acc", "sym")]
    # When multiple isoforms map to same gene, keep isoform with highest non-null count then median absolute variance
    tw_f["_nn"] = tw_f[pcols_raw].notna().sum(axis=1)
    prot_raw = tw_f.sort_values("_nn", ascending=False).drop_duplicates("sym").set_index("sym")[pcols_raw].apply(pd.to_numeric, errors="coerce")

    tw_e["sym"] = tw_e["Gene"].astype(str).map(canon_sym)
    tw_e = tw_e[tw_e["sym"] != ""]
    rna_raw = tw_e.drop_duplicates("sym").set_index("sym").drop(columns=["Gene"]).apply(pd.to_numeric, errors="coerce")

    # Link Batch Number (B01-1 -> B01r1) to canonical patient ID (BC-135)
    tw_a["pcol"] = tw_a["Batch Number"].astype(str).str.replace("-", "r", regex=False).str.strip()
    tw_a["ID"] = tw_a["ID"].astype(str).str.strip()
    tw_a = tw_a[tw_a["pcol"].isin(prot_raw.columns)].drop_duplicates("ID")

    # Rename prot columns to canonical BC-IDs
    pcol_to_id = dict(zip(tw_a["pcol"], tw_a["ID"]))
    prot = prot_raw[[c for c in tw_a["pcol"] if c in prot_raw.columns]].rename(columns=pcol_to_id)

    def _tw_sub(row):
        cs = str(row.get("Clinical subtype", "")).strip()
        if cs in ("HER2", "LumB2"):
            return "HER2+"
        if cs == "TNBC":
            return "TNBC"
        if cs in ("LumA", "LumB1"):
            return "HR+/HER2-"
        return _derive_subtype(row.get("ER"), row.get("PR"), row.get("Her2"))

    tw_a["subtype"] = tw_a.apply(_tw_sub, axis=1)
    clin = tw_a.set_index("ID").loc[prot.columns]
    paired_ids = sorted(set(prot.columns) & set(rna_raw.columns))

    return {
        "name": "Taiwan_AcademiaSinica_EA",
        "pdc_id": "PDC000461",
        "region": "East Asia (Taiwan)",
        "ancestry_group": "East Asia",
        "prot": prot,
        "rna": rna_raw[paired_ids],
        "paired_ids": paired_ids,
        "bg_prot": prot[paired_ids],
        "bg_rna": rna_raw[paired_ids],
        "clin": clin,
        "has_rna": True,
    }


def load_korea_yonsei_pdc000695(raw_dir: Path, u2g: dict) -> dict:
    """East Asia South Korea Yonsei TNBC (PDC000695, PMID 41975515, n=50 TNBC proteomes)."""
    kr = pd.read_excel(raw_dir / "europe_asia_ms/korea_yonsei_pdc000695_moesm2.xlsx", sheet_name="Table S2", header=1)
    kr["acc"] = kr["ProteinID"].astype(str).str.split("-").str[0].str.split(";").str[0].str.strip()
    kr["sym"] = kr["acc"].map(u2g).fillna("").map(canon_sym)
    kr = kr[kr["sym"] != ""]
    scols = [c for c in kr.columns if str(c).startswith("T")]
    kr["_nn"] = kr[scols].notna().sum(axis=1)
    prot = kr.sort_values("_nn", ascending=False).drop_duplicates("sym").set_index("sym")[scols].apply(pd.to_numeric, errors="coerce")
    clin = pd.DataFrame(index=prot.columns)
    clin["subtype"] = "TNBC"
    return {
        "name": "Korea_Yonsei_TNBC_EA",
        "pdc_id": "PDC000695",
        "region": "East Asia (South Korea)",
        "ancestry_group": "East Asia",
        "prot": prot,
        "clin": clin,
        "has_rna": False,
    }


def load_sweden_johansson(raw_dir: Path) -> dict:
    """Europe Sweden Oslo2 Johansson 2019 (PMID 30962452, n=45 MS + 9,856-gene mRNA-protein Spearman benchmark)."""
    ea = raw_dir / "europe_asia_ms"
    sw_q = pd.read_excel(ea / "sweden_johansson2019_moesm3.xlsx", sheet_name="1 Prot FDR 9995 quant", header=2)
    sw_a = pd.read_excel(ea / "sweden_johansson2019_moesm3.xlsx", sheet_name="Tumor annotations", header=0)

    # Map "Set {n} TMT10Tag_{tag}" -> Tumor ID
    col_to_tid = {}
    clin_rows = []
    for _, row in sw_a.iterrows():
        tid = str(row.get("Tumor ID", "")).strip()
        if not tid or tid == "nan":
            continue
        tset = int(row["TMT set nr"])
        ttag = str(row["TMT tag"]).strip()
        cname = f"Set {tset} TMT10Tag_{ttag}"
        if cname in sw_q.columns:
            col_to_tid[cname] = tid
            sub = _derive_subtype(row.get("ER"), row.get("PR"), row.get("HER2"), row.get("PAM50 subtype"))
            clin_rows.append({"sample_id": tid, "subtype": sub, "pam50": row.get("PAM50 subtype"), "er": row.get("ER"), "pr": row.get("PR"), "her2": row.get("HER2")})

    sw_q["sym"] = sw_q["Gene Symbol"].astype(str).map(canon_sym)
    sw_q = sw_q[sw_q["sym"] != ""]
    qcols = list(col_to_tid.keys())
    prot = sw_q.drop_duplicates("sym").set_index("sym")[qcols].rename(columns=col_to_tid).apply(pd.to_numeric, errors="coerce")
    clin = pd.DataFrame(clin_rows).set_index("sample_id").loc[prot.columns]

    # Official 9,856-gene mRNA-to-protein Spearman correlation table (MOESM6)
    d6 = pd.read_excel(ea / "sweden_johansson2019_moesm6.xlsx", sheet_name="Gene", header=2)
    d6["sym"] = d6["Gene symbol"].astype(str).map(canon_sym)
    d6["rho"] = pd.to_numeric(d6["mRNA-protein correlation (Spearman)"], errors="coerce")
    d6 = d6.dropna(subset=["rho"]).drop_duplicates("sym").set_index("sym")

    return {
        "name": "Sweden_Oslo2_EU",
        "pdc_id": "PMID30962452",
        "region": "Europe (Sweden/Norway)",
        "ancestry_group": "West",
        "prot": prot,
        "clin": clin,
        "official_mrna_prot_rho": d6["rho"],
        "has_rna": True,  # Official per-gene paired Spearman rho table across n=45
    }


def load_population_cohorts(raw_dir: Path) -> dict:
    """Population-scale SCAN-B (n=3,207) and METABRIC (n=1,980) for MS-calibrated translation."""
    # SCAN-B
    sb_expr = pd.read_csv(raw_dir / "scanb/GSE202203_TPM_adc_panel.tsv", sep="\t", index_col=0)
    sb_expr.index = [canon_sym(x) for x in sb_expr.index]
    sb_expr = np.log2(sb_expr[~sb_expr.index.duplicated(keep="first")].apply(pd.to_numeric, errors="coerce").clip(lower=0) + 1.0)
    sb_clin_raw = pd.read_excel(raw_dir / "scanb/41523_2022_465_MOESM2_ESM.xlsx")
    # Identify sample ID col matching sb_expr columns
    id_col = None
    for c in sb_clin_raw.columns:
        overlap = len(set(sb_clin_raw[c].astype(str)) & set(sb_expr.columns))
        if overlap > 1000:
            id_col = c
            break
    sb_clin = sb_clin_raw.dropna(subset=[id_col]).drop_duplicates(id_col).set_index(id_col)
    common_sb = sorted(set(sb_expr.columns) & set(sb_clin.index))
    sb_clin = sb_clin.loc[common_sb].copy()

    def _sb_sub(row):
        er = str(row.get("ER", "")).strip().lower()
        pr = str(row.get("PR", "")).strip().lower()
        h2 = str(row.get("HER2", "")).strip().lower()
        if h2 in ("positive", "pos", "1", "1.0"):
            return "HER2+"
        if er in ("positive", "pos", "1", "1.0") or pr in ("positive", "pos", "1", "1.0"):
            return "HR+/HER2-"
        if er in ("negative", "neg", "0", "0.0") and h2 in ("negative", "neg", "0", "0.0"):
            return "TNBC"
        return "Other/Unknown"

    sb_clin["subtype"] = sb_clin.apply(_sb_sub, axis=1)

    # METABRIC
    cb = raw_dir / "cbioportal"
    mb_expr = pd.read_csv(cb / "metabric_mrna_panel.tsv", sep="\t").drop(columns=["entrezGeneId"])
    mb_expr["hugoGeneSymbol"] = mb_expr["hugoGeneSymbol"].map(canon_sym)
    mb_expr = mb_expr.groupby("hugoGeneSymbol").first().apply(pd.to_numeric, errors="coerce")
    mb_cs = pd.read_csv(cb / "brca_metabric_clinical_sample.tsv", sep="\t")
    mb_cp = pd.read_csv(cb / "brca_metabric_clinical_patient.tsv", sep="\t")
    mb_clin = mb_cs.merge(mb_cp, on="patientId", how="left").set_index("sampleId")
    common_mb = sorted(set(mb_expr.columns) & set(mb_clin.index))
    mb_clin = mb_clin.loc[common_mb].copy()
    mb_clin["subtype"] = mb_clin.apply(
        lambda r: _derive_subtype(r.get("ER_IHC") or r.get("ER_STATUS"), r.get("PR_STATUS"), r.get("HER2_STATUS"), r.get("CLAUDIN_SUBTYPE")),
        axis=1,
    )

    return {
        "scanb": {"expr": sb_expr[common_sb], "clin": sb_clin, "n_registry": len(sb_clin_raw)},
        "metabric": {"expr": mb_expr[common_mb], "clin": mb_clin, "n_registry": len(mb_cp)},
    }


def load_depmap_prism_gygi(raw_dir: Path) -> dict:
    """Pure-tumor-cell (zero-stroma) Gygi CCLE TMT Proteomics + DepMap 24Q4 (RNA + CRISPR) + PRISM 24Q2/20Q2."""
    dp = raw_dir / "depmap_prism_gygi"
    mod = pd.read_csv(dp / "DepMap_24Q4_Model.csv")
    bmod = mod[mod["OncotreeLineage"].astype(str).str.contains("Breast", case=False, na=False)].copy()
    # Map stripped CCLE name -> ModelID (ACH-xxxxxx)
    ccle_to_ach = {}
    for _, r in bmod.iterrows():
        ach = str(r["ModelID"]).strip()
        for col in ("CCLEName", "StrippedCellLineName", "CellLineName"):
            v = str(r.get(col, "")).strip().upper()
            if v and v != "NAN":
                ccle_to_ach[v] = ach
                ccle_to_ach[v.split("_")[0]] = ach

    # Gygi CCLE TMT Proteomics (breast lines)
    gy = pd.read_csv(dp / "gygi_ccle_protein_quant_normalized.csv.gz", low_memory=False)
    gy["sym"] = gy["Gene_Symbol"].astype(str).map(canon_sym)
    gy = gy[gy["sym"] != ""]
    bcols = [c for c in gy.columns if "_BREAST_" in c.upper()]
    gy_sub = gy[["sym"] + bcols].copy()
    gy_sub["_nn"] = gy_sub[bcols].notna().sum(axis=1)
    gy_mat = gy_sub.sort_values("_nn", ascending=False).drop_duplicates("sym").set_index("sym")[bcols].apply(pd.to_numeric, errors="coerce")
    # Rename Gygi columns -> ACH IDs (average duplicates if any cell line appears in >1 plex)
    col_ach = {}
    for c in gy_mat.columns:
        prefix = c.upper().split("_BREAST_")[0]
        ach = ccle_to_ach.get(prefix + "_BREAST") or ccle_to_ach.get(prefix)
        if ach:
            col_ach.setdefault(ach, []).append(c)
    gy_ach = pd.DataFrame({ach: gy_mat[cols].mean(axis=1) for ach, cols in sorted(col_ach.items())}, index=gy_mat.index)

    # DepMap 24Q4 Expression TPM (log2[TPM+1] already in DepMap OmicsExpressionProteinCodingGenesTPMLogp1)
    ex = pd.read_csv(dp / "DepMap_24Q4_Breast_Expression_TPM.csv", index_col=0)
    ex.columns = [canon_sym(c.split(" (")[0]) for c in ex.columns]
    ex = ex.loc[:, ~pd.Index(ex.columns).duplicated()].T.apply(pd.to_numeric, errors="coerce")

    # DepMap 24Q4 CRISPR Gene Effect
    cr = pd.read_csv(dp / "DepMap_24Q4_Breast_CRISPRGeneEffect.csv", index_col=0)
    cr.columns = [canon_sym(c.split(" (")[0]) for c in cr.columns]
    cr = cr.loc[:, ~pd.Index(cr.columns).duplicated()].T.apply(pd.to_numeric, errors="coerce")

    # PRISM 24Q2 Extended Primary LFC Matrix (rows=IDs, cols=ACH-xxxxxx)
    comp = pd.read_csv(dp / "PRISM_24Q2_Compound_List.csv")
    pmat = pd.read_csv(dp / "PRISM_24Q2_Extended_Primary_Matrix.csv", index_col=0)
    b_achs = sorted(set(bmod["ModelID"]) & set(pmat.columns))
    pmat_b = pmat[b_achs].apply(pd.to_numeric, errors="coerce")

    # PRISM 20Q2 Secondary Dose-Response AUC (optional if present)
    p20_path = dp / "PRISM_20Q2_Breast_Secondary_DoseResponse.csv"
    p20 = pd.read_csv(p20_path, low_memory=False) if p20_path.exists() and p20_path.stat().st_size > 10000 else None

    return {
        "models": bmod.set_index("ModelID"),
        "gygi_prot": gy_ach,
        "depmap_rna": ex,
        "depmap_crispr": cr,
        "prism24_comp": comp,
        "prism24_mat": pmat_b,
        "prism20_sec": p20,
    }
