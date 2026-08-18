"""
Downloads the two source datasets this project uses.

1. Modeling dataset: "Graduate Admission 2" (Mohan S Acharya, Kaggle).
   Graduate-school admissions data for an international-applicant population
   (GRE/TOEFL/CGPA) -- used for all model training in this project. It is
   NOT U.S. undergraduate admissions data; see README "Why this dataset"
   for why no such public dataset exists.
   Original: https://www.kaggle.com/datasets/mohansacharya/graduate-admissions
   Mirrored here as a raw CSV (Kaggle's own download requires an API token)
   from a repo that republishes the file unmodified.

2. Evidence dataset: Opportunity Insights "Mobility Report Cards"
   (Chetty et al., Harvard/NBER). College x parental-income-bracket level,
   never individual students. Used ONLY for the limitations section's
   evidence and one small, clearly-separated secondary analysis -- never
   for prediction. Pulled directly from Opportunity Insights' own site
   (the primary source), not a third-party mirror:
     - mrc_table2.csv:  mobility outcomes by college x parent-income quintile
     - mrc_table10.csv: college characteristics (SAT average, rejection rate)
   Source: https://opportunityinsights.org/data/
   Also mirrored on Kaggle: https://www.kaggle.com/datasets/samsonqian/college-admissions
"""

import sys
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

MODELING_URL = (
    "https://raw.githubusercontent.com/divyansha1115/Graduate-Admission-Prediction"
    "/master/Admission_Predict_Ver1.1.csv"
)
MODELING_PATH = DATA_DIR / "raw" / "Admission_Predict_Ver1.1.csv"

OI_BASE = "https://opportunityinsights.org/wp-content/uploads/2018/04"
EVIDENCE_FILES = {
    "mrc_table2.csv": DATA_DIR / "evidence" / "mrc_table2.csv",
    "mrc_table10.csv": DATA_DIR / "evidence" / "mrc_table10.csv",
}


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}\n  -> {dest}")
    # opportunityinsights.org sits behind Cloudflare and 403s the default
    # urllib User-Agent; a normal browser-looking UA is enough to pass.
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp, open(dest, "wb") as f:
        f.write(resp.read())


def main() -> None:
    download(MODELING_URL, MODELING_PATH)

    n_lines = sum(1 for _ in open(MODELING_PATH))
    if n_lines != 501:  # header + 500 rows
        print(
            f"WARNING: expected 501 lines (header + 500 rows), got {n_lines}. "
            "The mirror may have changed -- verify before trusting results.",
            file=sys.stderr,
        )
    else:
        print(f"OK: {MODELING_PATH.name} has the expected 500 rows.")

    for name, dest in EVIDENCE_FILES.items():
        download(f"{OI_BASE}/{name}", dest)


if __name__ == "__main__":
    main()
