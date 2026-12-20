"""
Data loading for the two endometriosis datasets.

1) GSE51981 (NCBI GEO) - Affymetrix HG-U133 Plus 2.0 microarray of eutopic
   endometrium from 148 women with / without endometriosis (Tamaresis et al., 2014).
   Input: the GEO "series matrix" file (GSE51981_series_matrix.txt.gz).

2) Kaggle "Endometriosis Dataset" - 10,000 rows, six clinical/symptom features
   and a binary Diagnosis column (structured_endometriosis_data.csv).
"""
import gzip
import re
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------
# GEO series matrix
# --------------------------------------------------------------------------
def _open(path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "rt", encoding="utf-8", errors="replace")


def _split(line):
    return [c.strip().strip('"') for c in line.rstrip("\n").split("\t")]


def parse_series_matrix(path):
    """Return (expression DataFrame [samples x probes], metadata DataFrame)."""
    sample_rows = {}          # e.g. "!Sample_title" -> list of values
    characteristics = []      # list of rows (each a list of "key: value")
    table_lines = []
    in_table = False
    with _open(path) as fh:
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            if line.startswith("!series_matrix_table_end"):
                in_table = False
                continue
            if in_table:
                table_lines.append(_split(line))
            elif line.startswith("!Sample_characteristics"):
                characteristics.append(_split(line)[1:])
            elif line.startswith("!Sample_"):
                cells = _split(line)
                sample_rows.setdefault(cells[0], cells[1:])

    header, body = table_lines[0], table_lines[1:]
    expr = pd.DataFrame(body, columns=header).set_index(header[0])
    expr = expr.apply(pd.to_numeric, errors="coerce").T   # samples x probes
    expr.index.name = "sample"

    # Metadata: one dict per sample built from "key: value" characteristic cells
    gsm = sample_rows.get("!Sample_geo_accession", list(expr.index))
    meta = pd.DataFrame(index=gsm)
    meta["title"] = sample_rows.get("!Sample_title", [""] * len(gsm))
    meta["source"] = sample_rows.get("!Sample_source_name_ch1", [""] * len(gsm))
    for row in characteristics:
        for sample, cell in zip(gsm, row):
            if ":" in cell:
                k, v = cell.split(":", 1)
                meta.loc[sample, k.strip().lower()] = v.strip()
    meta = meta.loc[expr.index]
    return expr, meta


def _derive_labels(meta):
    """Find the disease label, cycle phase and control sub-type columns.

    GEO characteristic keys are free text, so we search for them by keyword
    rather than hard-coding a column name.
    """
    cols = list(meta.columns)
    label_col = next((c for c in cols if "endometriosis" in c), None)
    if label_col is None:  # fall back to sample titles
        text = meta["title"].str.lower()
        y = (~text.str.contains(r"\bno[n\- ]?endo|control|normal")).astype(int)
    else:
        v = meta[label_col].str.lower().fillna("")
        y = (~v.str.contains(r"^no|non[\- ]?endo|without|control|normal")).astype(int)
    phase_col = next((c for c in cols if "phase" in c or "cycle" in c), None)
    phase = meta[phase_col] if phase_col else pd.Series("unknown", index=meta.index)

    # Control sub-type: controls are either "normal" or have other pelvic pathology
    other_cols = [c for c in cols if c not in (label_col, phase_col, "title", "source")]
    def control_type(row):
        if y[row.name] == 1:
            return "endometriosis"
        vals = " ".join(str(row[c]).lower() for c in other_cols + ["title", "source"])
        return "normal control" if re.search(r"\bnormal\b|no uterine", vals) else "other pathology"
    ctype = meta.apply(control_type, axis=1)
    sev_col = next((c for c in cols if "severity" in c or "stage" in c), None)
    severity = meta[sev_col] if sev_col else pd.Series("", index=meta.index)
    return y, phase, ctype, severity, label_col


def load_annotation(path):
    """Map probe ID -> gene symbol from GEO GPL570.annot(.gz) (optional)."""
    if path is None or not Path(path).exists():
        return {}
    rows, started = [], False
    with _open(path) as fh:
        for line in fh:
            if line.startswith("!platform_table_begin"):
                started = True
                continue
            if line.startswith("!platform_table_end"):
                break
            if started:
                rows.append(line.rstrip("\n").split("\t"))
    ann = pd.DataFrame(rows[1:], columns=rows[0])
    sym_col = next(c for c in ann.columns if "symbol" in c.lower())
    return dict(zip(ann["ID"], ann[sym_col].replace("", np.nan).fillna(ann["ID"])))


def load_gene_data(matrix_path, annot_path=None):
    expr, meta = parse_series_matrix(matrix_path)
    expr = expr.dropna(axis=1)                      # drop probes with missing values
    if expr.values.max() > 50:                      # raw intensities -> log2 scale
        expr = np.log2(expr.clip(lower=1))
    # Drop Affymetrix control probes (AFFX-*)
    expr = expr.loc[:, ~expr.columns.str.startswith("AFFX")]
    y, phase, ctype, severity, label_col = _derive_labels(meta)
    info = pd.DataFrame({"y": y, "phase": phase, "control_type": ctype,
                         "severity": severity}, index=expr.index)
    probe2gene = load_annotation(annot_path)
    return expr, info, probe2gene, meta, label_col


# --------------------------------------------------------------------------
# Kaggle symptom table
# --------------------------------------------------------------------------
SYMPTOM_FEATURES = ["Age", "Menstrual_Irregularity", "Chronic_Pain_Level",
                    "Hormone_Level_Abnormality", "Infertility", "BMI"]


def load_symptom_data(csv_path):
    df = pd.read_csv(csv_path)
    df = df.dropna()
    X = df[SYMPTOM_FEATURES].astype(float)
    y = df["Diagnosis"].astype(int)
    return X, y
