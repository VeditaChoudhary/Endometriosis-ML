"""Generate small FAKE files in the same formats as the real data.

Only for testing that the pipeline runs end-to-end. Results on these files
mean nothing and must never be reported.
"""
import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(sys.argv[1] if len(sys.argv) > 1 else "tests/fake")
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

# --- fake GEO series matrix ------------------------------------------------
n, p = 148, 3000
y = np.r_[np.ones(77, int), np.zeros(71, int)]
phase = rng.choice(["PE", "ESE", "MSE"], n)
ctrl = np.where(y == 1, "Endometriosis", np.where(np.arange(n) < 77 + 34, "Normal", "Fibroids"))
X = rng.normal(7, 1, (n, p))
X[:, :40] += 0.6 * y[:, None]                                     # disease signal
X[:, 40:400] += np.array([{"PE": -1, "ESE": 0, "MSE": 1}[s] for s in phase])[:, None]
gsm = [f"GSM{1000+i}" for i in range(n)]
probes = [f"{200000+j}_at" for j in range(p)] + ["AFFX-test_at"]
X = np.c_[X, rng.normal(7, 1, n)]
lines = ["!Series_title\t\"fake\"",
         "!Sample_title\t" + "\t".join(f'"sample {i}"' for i in range(n)),
         "!Sample_geo_accession\t" + "\t".join(f'"{g}"' for g in gsm),
         "!Sample_characteristics_ch1\t" + "\t".join(
             f'"endometriosis/no endometriosis: {"Endometriosis" if v else "Non-Endometriosis"}"' for v in y),
         "!Sample_characteristics_ch1\t" + "\t".join(f'"phase: {s}"' for s in phase),
         "!Sample_characteristics_ch1\t" + "\t".join(f'"severity: {c}"' for c in ctrl),
         "!series_matrix_table_begin",
         '"ID_REF"\t' + "\t".join(f'"{g}"' for g in gsm)]
lines += [f'"{pr}"\t' + "\t".join(f"{v:.4f}" for v in X[:, j]) for j, pr in enumerate(probes)]
lines += ["!series_matrix_table_end"]
with gzip.open(out / "GSE51981_series_matrix.txt.gz", "wt") as fh:
    fh.write("\n".join(lines) + "\n")

# --- fake annotation ---------------------------------------------------------
with gzip.open(out / "GPL570.annot.gz", "wt") as fh:
    fh.write("!platform_table_begin\nID\tGene title\tGene symbol\n")
    for j, pr in enumerate(probes[:-1]):
        fh.write(f"{pr}\tgene {j}\tGENE{j}\n")
    fh.write("!platform_table_end\n")

# --- fake symptom CSV --------------------------------------------------------
m = 10000
df = pd.DataFrame({"Age": rng.integers(18, 50, m),
                   "Menstrual_Irregularity": rng.integers(0, 2, m),
                   "Chronic_Pain_Level": rng.uniform(0, 10, m).round(2),
                   "Hormone_Level_Abnormality": rng.integers(0, 2, m),
                   "Infertility": rng.integers(0, 2, m),
                   "BMI": rng.normal(25, 4, m).round(1)})
logit = -1.3 + 0.15 * df.Chronic_Pain_Level + 0.5 * df.Menstrual_Irregularity + 0.4 * df.Infertility
df["Diagnosis"] = (rng.random(m) < 1 / (1 + np.exp(-logit))).astype(int)
df.to_csv(out / "structured_endometriosis_data.csv", index=False)
print("fake data written to", out)
