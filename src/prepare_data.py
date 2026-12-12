import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import nibabel as nib
from scipy.ndimage import zoom
from sklearn.model_selection import train_test_split

def load_phenotype(pheno_path: Path) -> pd.DataFrame:
    if pheno_path.is_dir():
        csvs = sorted(pheno_path.glob(".csv"))
        if not csvs:
            raise FileNotFoundError(f"No CSV file in {pheno_path}")
        df = pd.concat([pd.read_csv(p, encoding="latin1") for p in csvs], ignore_index=True)
    else:
        df = pd.read_csv(pheno_path, encoding="latin1")

    df.columns = [c.strip().upper() for c in df.columns]
    df = df[df["DX_GROUP"].isin([1, 2])].copy()
    df["SUB_ID"] = df["SUB_ID"].astype(str).str.strip()
    df["SITE_ID"] = df["SITE_ID"].astype(str).str.strip()
    # ABIDE2: Autism[1], Control[0]
    df["label"] = (df["DX_GROUP"] == 1).astype(int)
    return df[["SUB_ID", "SITE_ID", "label"]].drop_duplicates(subset=["SUB_ID"])


