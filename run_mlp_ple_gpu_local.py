"""Step 1 & 2 (Local RTX 4060 GPU):
  1. Deterministically select inside-fold target transforms (Identity vs Signed-Log vs Yeo-Johnson)
     strictly via inner 3-fold CV on each outer training fold, saving oof/target_transforms_25.json.
  2. Run Gorishniy (NeurIPS 2022) Piecewise-Linear-Embedding Tabular ResNet (MLP_PLE) on CUDA
     across all 25 OpenML-CTR23 datasets (5 outer folds + 3 nested inner folds), plus identity
     ablation on folds where a nonlinear target transform was selected.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets"
OOF_DIR = ROOT / "oof"
OOF_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

from tabreg_core import (
    FoldRegPreprocessor,
    TargetTransform,
    compute_regression_metrics,
    fit_predict_reg_family,
    select_target_transform_inner_cv,
)


def run_mlp_one_transform(
    X_df: pd.DataFrame,
    y: np.ndarray,
    outer_splits: list,
    tt_modes: list[str],
    did: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (outer_pred [N], inner_preds [5, max_tr], inner_idx_len [5]) using list-padded arrays."""
    n = len(y)
    outer_pred = np.zeros(n, dtype=np.float64)
    inner_oof_list = []

    for f_idx, (tr_idx, te_idx) in enumerate(outer_splits):
        mode = tt_modes[f_idx]
        df_tr = X_df.iloc[tr_idx].reset_index(drop=True)
        y_tr = y[tr_idx]
        df_te = X_df.iloc[te_idx].reset_index(drop=True)

        # Nested inner 3-fold OOF strictly inside outer training fold
        ikf = KFold(n_splits=3, shuffle=True, random_state=100 + f_idx)
        in_oof = np.zeros(len(tr_idx), dtype=np.float64)
        for j_idx, (itr, iva) in enumerate(ikf.split(df_tr)):
            prep_in = FoldRegPreprocessor().fit(df_tr.iloc[itr])
            X_ple_itr = prep_in.transform_ple(df_tr.iloc[itr])
            X_ple_iva = prep_in.transform_ple(df_tr.iloc[iva])
            tt_in = TargetTransform(mode).fit(y_tr[itr])
            z_itr = tt_in.transform(y_tr[itr])
            p_z = fit_predict_reg_family(
                "MLP_PLE",
                None,
                None,
                X_ple_itr,
                z_itr,
                None,
                None,
                X_ple_iva,
                seed=42 + f_idx * 10 + j_idx,
                fast_inner=True,
            )
            in_oof[iva] = tt_in.inverse_transform(p_z)
        inner_oof_list.append(in_oof)

        # Full outer training fold -> outer test fold
        prep_out = FoldRegPreprocessor().fit(df_tr)
        X_ple_tr = prep_out.transform_ple(df_tr)
        X_ple_te = prep_out.transform_ple(df_te)
        tt_out = TargetTransform(mode).fit(y_tr)
        z_tr = tt_out.transform(y_tr)
        p_z_te = fit_predict_reg_family(
            "MLP_PLE",
            None,
            None,
            X_ple_tr,
            z_tr,
            None,
            None,
            X_ple_te,
            seed=42 + f_idx,
            fast_inner=False,
        )
        outer_pred[te_idx] = tt_out.inverse_transform(p_z_te)

    return outer_pred, inner_oof_list


def main():
    import torch

    print(f"[INFO] PyTorch CUDA available: {torch.cuda.is_available()} | Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)
    manifest = json.loads((DATA_DIR / "manifest_tabreg_sha256.json").read_text(encoding="utf-8"))
    datasets = manifest["datasets"]

    # Step 1: Load deterministic inside-fold target transform map (computed by select_target_transforms.py)
    tt_path = OOF_DIR / "target_transforms_25.json"
    if not tt_path.exists():
        raise FileNotFoundError(f"Missing {tt_path}; run select_target_transforms.py first!")
    tt_map = json.loads(tt_path.read_text(encoding="utf-8"))
    print(f"[OK] Loaded {tt_path} ({len(tt_map)} datasets)", flush=True)

    # Step 2: Run MLP_PLE on local RTX 4060 GPU across all 25 datasets
    t0 = time.time()
    for idx, ent in enumerate(datasets, 1):
        did = ent["openml_id"]
        out_npz = OOF_DIR / f"mlp_ple_{did}.npz"
        if out_npz.exists():
            print(f"[{idx:02d}/25] SKIP existing {out_npz.name}", flush=True)
            continue

        ds_t = time.time()
        df = pd.read_parquet(DATA_DIR / ent["parquet_file"])
        X_df = df.drop(columns=["__target__"])
        y = df["__target__"].to_numpy(dtype=np.float64)
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        outer_splits = list(kf.split(X_df))
        modes = tt_map[str(did)]["fold_modes"]

        outer_pred, inner_list = run_mlp_one_transform(X_df, y, outer_splits, modes, did)

        # Identity ablation (only recompute folds where mode != "identity")
        if any(m != "identity" for m in modes):
            id_outer = outer_pred.copy()
            id_inner_list = [arr.copy() for arr in inner_list]
            for f_idx, (tr_idx, te_idx) in enumerate(outer_splits):
                if modes[f_idx] == "identity":
                    continue
                sub_o, sub_i = run_mlp_one_transform(
                    X_df, y, [(tr_idx, te_idx)], ["identity"], did
                )
                id_outer[te_idx] = sub_o[te_idx]
                id_inner_list[f_idx] = sub_i[0]
        else:
            id_outer = outer_pred.copy()
            id_inner_list = [arr.copy() for arr in inner_list]

        save_dict = {
            "y_true": y.astype(np.float64),
            "outer_pred": outer_pred.astype(np.float64),
            "id_outer_pred": id_outer.astype(np.float64),
        }
        for f_idx in range(5):
            save_dict[f"inner_f{f_idx}"] = inner_list[f_idx].astype(np.float64)
            save_dict[f"id_inner_f{f_idx}"] = id_inner_list[f_idx].astype(np.float64)
        np.savez_compressed(out_npz, **save_dict)

        met = compute_regression_metrics(y, outer_pred)
        met_id = compute_regression_metrics(y, id_outer)
        print(
            f"[{idx:02d}/25] MLP_PLE id={did:5d} {ent['name']:28s} N={len(y):5d} "
            f"NRMSE={met['nrmse']:.4f} (id={met_id['nrmse']:.4f}) R2={met['r2']:.4f} ({time.time()-ds_t:.1f}s)",
            flush=True,
        )
    print(f"[DONE] All 25 MLP_PLE datasets complete in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
