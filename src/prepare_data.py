import argparse
import re
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import yaml
from scipy.ndimage import zoom
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(cfg_path: Path) -> dict:
    cfg = yaml.safe_load(cfg_path.read_text()) or {}
    return {
        "data_root": Path(cfg["data_root"]),
        "pheno_csv": Path(cfg["pheno_csv"]),
        "work_dir": Path(cfg["work_dir"]),
    }


def load_phenotypic(pheno_path: Path) -> pd.DataFrame:
    if pheno_path.is_dir():
        csvs = sorted(pheno_path.glob("*.csv"))
        if not csvs:
            raise FileNotFoundError(f"No CSV files found in {pheno_path}")
        df = pd.concat([pd.read_csv(p, encoding="latin1") for p in csvs], ignore_index=True)
    else:
        df = pd.read_csv(pheno_path, encoding="latin1")

    df.columns = [c.strip().upper() for c in df.columns]
    df = df[df["DX_GROUP"].isin([1, 2])].copy()
    df["SUB_ID"] = df["SUB_ID"].astype(str).str.strip()
    df["SITE_ID"] = df["SITE_ID"].astype(str).str.strip()
    df["label"] = (df["DX_GROUP"] == 1).astype(int)
    return df[["SUB_ID", "SITE_ID", "label"]].drop_duplicates(subset=["SUB_ID"])


def find_t1_scans(data_root: Path) -> pd.DataFrame:
    records = []
    for nii_path in sorted(data_root.glob("*/*/session_*/anat_*/anat.nii.gz")):
        parts = nii_path.relative_to(data_root).parts
        site_dir, sub_id = parts[0], parts[1]
        clean_site = re.sub(r"(_\d+_\d+|_part\d+)$", "", site_dir)
        records.append({"SUB_ID": str(sub_id), "SITE_ID_DIR": clean_site, "raw_path": str(nii_path)})

    scans = pd.DataFrame(records)
    if scans.empty:
        raise RuntimeError(f"No anat.nii.gz files found under {data_root}")
    return scans.drop_duplicates(subset=["SUB_ID"], keep="first")


def make_splits(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    strat_col = df["SITE_ID"] + "_" + df["label"].astype(str)
    counts = strat_col.value_counts()
    strat_safe = np.where(strat_col.map(counts) >= 5, strat_col, df["label"].astype(str))

    train_idx, temp_idx = train_test_split(
        df.index, test_size=0.30, random_state=seed, stratify=strat_safe
    )
    temp_strat = strat_safe[temp_idx]
    t_counts = pd.Series(temp_strat).value_counts()
    temp_strat_safe = np.where(
        pd.Series(temp_strat).map(t_counts) >= 2, temp_strat, df.loc[temp_idx, "label"].astype(str)
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, random_state=seed, stratify=temp_strat_safe
    )

    df["split"] = "train"
    df.loc[val_idx, "split"] = "val"
    df.loc[test_idx, "split"] = "test"
    return df


def get_skullstripped_mni_template(work_dir: Path):
    """Builds and caches a skull-stripped 1mm MNI152 T1w template for brain-to-brain registration."""
    import ants
    from nilearn import datasets

    cache_path = work_dir / "templates" / "mni152_t1_brain_1mm.nii.gz"
    if not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tpl = datasets.load_mni152_template(resolution=1)
        msk = datasets.load_mni152_brain_mask(resolution=1)
        data = tpl.get_fdata().astype(np.float32) * (msk.get_fdata() > 0)
        nib.save(nib.Nifti1Image(data, tpl.affine), str(cache_path))
    return ants.image_read(str(cache_path))


def run_skullstrip(in_path: Path, out_path: Path, gpu_sem: threading.Semaphore, device: str):
    with gpu_sem:
        cmd = ["hd-bet", "-i", str(in_path), "-o", str(out_path), "-device", device]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 and device != "cpu":
            cmd_alt = ["hd-bet", "-i", str(in_path), "-o", str(out_path), "-device", "0"]
            res = subprocess.run(cmd_alt, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"hd-bet failed on {in_path}: {res.stderr.strip()}")


def preprocess_subject(
    raw_path: str,
    mni_brain_out: Path,
    anatcl_out: Path,
    mni_template_ants,
    gpu_sem: threading.Semaphore,
    device: str,
    anatcl_reg: str,
    target: str,
    force: bool,
):
    import ants

    need_mni = target in ("all", "mni_brain") and (force or not mni_brain_out.exists())
    need_anatcl = target in ("all", "anatcl") and (force or not anatcl_out.exists())
    if not need_mni and not need_anatcl:
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        ras_path = tmp_dir / "t1_ras.nii.gz"
        n4_path = tmp_dir / "t1_n4.nii.gz"
        brain_path = tmp_dir / "t1_brain.nii.gz"

        # 1. Reorient to RAS
        img_ras = nib.as_closest_canonical(nib.load(raw_path))
        nib.save(img_ras, str(ras_path))

        # 2. N4 bias field correction
        img_ants = ants.image_read(str(ras_path))
        img_n4 = ants.n4_bias_field_correction(img_ants)
        ants.image_write(img_n4, str(n4_path))

        # 3. Skull-stripping (HD-BET)
        run_skullstrip(n4_path, brain_path, gpu_sem, device)
        brain_native = ants.image_read(str(brain_path))

        # 4a. BrainIAC & BrainSegFounder: 12-DOF Affine MNI152 (1mm, 182x218x182)
        if need_mni:
            reg_affine = ants.registration(
                fixed=mni_template_ants,
                moving=brain_native,
                type_of_transform="Affine",
                random_seed=42,
            )
            mni_brain_out.parent.mkdir(parents=True, exist_ok=True)
            ants.image_write(reg_affine["warpedmovout"], str(mni_brain_out))

        # 4b. AnatCL: Nonlinear SyN (or Affine) MNI152 -> (121, 128, 121) at 1.5mm
        if need_anatcl:
            reg_anatcl = ants.registration(
                fixed=mni_template_ants,
                moving=brain_native,
                type_of_transform="SyN" if anatcl_reg == "syn" else "Affine",
                random_seed=42,
            )
            anatcl_mni = reg_anatcl["warpedmovout"].numpy().astype(np.float32)
            target_shape = (121, 128, 121)
            factors = [t / s for t, s in zip(target_shape, anatcl_mni.shape)]
            anatcl_vol = zoom(anatcl_mni, factors, order=1).astype(np.float32)
            anatcl_affine = np.diag([1.5, 1.5, 1.5, 1.0])
            anatcl_out.parent.mkdir(parents=True, exist_ok=True)
            nib.save(nib.Nifti1Image(anatcl_vol, anatcl_affine), str(anatcl_out))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config.yaml")
    parser.add_argument("--data_root", type=Path, default=None)
    parser.add_argument("--pheno_csv", type=Path, default=None)
    parser.add_argument("--work_dir", type=Path, default=None)
    parser.add_argument(
        "--target",
        choices=["all", "mni_brain", "anatcl"],
        default="all",
        help="Which preprocessed output(s) to generate without touching the other",
    )
    parser.add_argument("--anatcl_reg", choices=["syn", "affine"], default="syn")
    parser.add_argument("--device", default="cuda", help="Device for hd-bet (cuda or cpu)")
    parser.add_argument("--workers", type=int, default=8, help="Parallel CPU workers for N4 & ANTs registration")
    parser.add_argument("--gpu_slots", type=int, default=2, help="Max concurrent hd-bet GPU processes")
    parser.add_argument("--force", action="store_true", help="Overwrite existing files for --target only")
    parser.add_argument("--resplit", action="store_true", help="Recompute train/val/test split even if manifest exists")
    parser.add_argument("--skip_preproc", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_root = args.data_root or cfg["data_root"]
    pheno_csv = args.pheno_csv or cfg["pheno_csv"]
    work_dir = args.work_dir or cfg["work_dir"]
    manifest_path = work_dir / "manifest.csv"

    pheno = load_phenotypic(pheno_csv)
    scans = find_t1_scans(data_root)
    df = pd.merge(scans, pheno, on="SUB_ID", how="inner")
    df["SITE_ID"] = df["SITE_ID"].fillna(df["SITE_ID_DIR"])

    if manifest_path.exists() and not args.resplit:
        old_df = pd.read_csv(manifest_path, dtype={"SUB_ID": str})[["SUB_ID", "split"]]
        df = pd.merge(df, old_df, on="SUB_ID", how="left")
        if df["split"].isna().any():
            df = make_splits(df.drop(columns=["split"]))
        else:
            print(f"[prepare_data] Preserved existing splits from {manifest_path}")
    else:
        df = make_splits(df)

    if args.limit > 0:
        df = df.head(args.limit).copy()

    mni_paths, anatcl_paths = [], []
    tasks = []
    for _, row in df.iterrows():
        sub_dir = work_dir / "preprocessed" / row["SITE_ID"] / row["SUB_ID"]
        mni_p = sub_dir / "mni_brain.nii.gz"
        anatcl_p = sub_dir / "anatcl_121x128x121.nii.gz"
        mni_paths.append(str(mni_p))
        anatcl_paths.append(str(anatcl_p))
        tasks.append((row["raw_path"], mni_p, anatcl_p))

    if not args.skip_preproc:
        gpu_sem = threading.Semaphore(args.gpu_slots)
        mni_template_ants = get_skullstripped_mni_template(work_dir)
        print(
            f"[prepare_data] Running hd-bet + N4 + ANTs MNI152 (target={args.target}, anatcl_reg={args.anatcl_reg}) "
            f"with workers={args.workers}, gpu_slots={args.gpu_slots}",
            flush=True,
        )

        total = len(tasks)
        done = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(
                    preprocess_subject,
                    raw_p,
                    mni_p,
                    anatcl_p,
                    mni_template_ants,
                    gpu_sem,
                    args.device,
                    args.anatcl_reg,
                    args.target,
                    args.force,
                )
                for raw_p, mni_p, anatcl_p in tasks
            ]
            for fut in as_completed(futures):
                fut.result()
                done += 1
                if done % 25 == 0 or done == total:
                    print(f"[prepare_data] {done}/{total} subjects processed", flush=True)

    df["mni_brain_path"] = mni_paths
    df["anatcl_path"] = anatcl_paths

    work_dir.mkdir(parents=True, exist_ok=True)
    out_manifest = work_dir / f"manifest_limit{args.limit}.csv" if args.limit > 0 else manifest_path
    df.to_csv(out_manifest, index=False)

    print(f"Saved {out_manifest} ({len(df)} subjects)")
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
