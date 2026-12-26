"""Run the 6 commercial-safe CPU regression families (Ridge, ExtraTrees, BW_RFF_KRR,
XGBoost, LightGBM, CatBoost) + fold-local LightGBM Quantile (0.05, 0.95) models
across specified OpenML-CTR23 dataset IDs (5 outer folds + 3 nested inner folds each),
including identity-transform ablation on folds where a nonlinear transform was chosen.

Supports running locally OR on Account #2 CPU #1 in parallel via --ids.
"""
from __future__ import annotations

import argparse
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
    fit_predict_quantile_bounds,
    fit_predict_reg_family,
)

CPU_FAMILIES = ["Ridge", "ExtraTrees", "BW_RFF_KRR", "XGBoost", "LightGBM", "CatBoost"]


def run_fold_all_cpu(
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    df_te: pd.DataFrame,
    f_idx: int,
    mode: str,
    n_jobs: int,
    compute_quantiles: bool = True,
):
    """Run all 6 CPU families + optional CQR quantiles strictly inside one outer fold."""
    n_tr = len(y_tr)
    n_te = len(df_te)
    n_fam = len(CPU_FAMILIES)

    in_preds = np.zeros((n_tr, n_fam), dtype=np.float64)
    out_preds = np.zeros((n_te, n_fam), dtype=np.float64)
    q_lo_in = np.zeros(n_tr, dtype=np.float64) if compute_quantiles else None
    q_hi_in = np.zeros(n_tr, dtype=np.float64) if compute_quantiles else None
    q_lo_te = np.zeros(n_te, dtype=np.float64) if compute_quantiles else None
    q_hi_te = np.zeros(n_te, dtype=np.float64) if compute_quantiles else None

    # 1. Nested 3-fold inner OOF strictly inside outer training fold
    ikf = KFold(n_splits=3, shuffle=True, random_state=100 + f_idx)
    for j_idx, (itr, iva) in enumerate(ikf.split(df_tr)):
        prep_in = FoldRegPreprocessor().fit(df_tr.iloc[itr])
        Xs_itr = prep_in.transform_std(df_tr.iloc[itr])
        Xs_iva = prep_in.transform_std(df_tr.iloc[iva])
        Xt_itr = prep_in.transform_tree(df_tr.iloc[itr])
        Xt_iva = prep_in.transform_tree(df_tr.iloc[iva])

        tt_in = TargetTransform(mode).fit(y_tr[itr])
        z_itr = tt_in.transform(y_tr[itr])

        for m_i, fam in enumerate(CPU_FAMILIES):
            pz = fit_predict_reg_family(
                fam,
                Xs_itr,
                Xt_itr,
                None,
                z_itr,
                Xs_iva,
                Xt_iva,
                None,
                seed=42 + f_idx * 10 + j_idx,
                n_jobs=n_jobs,
                fast_inner=True,
            )
            in_preds[iva, m_i] = tt_in.inverse_transform(pz)

        if compute_quantiles:
            ql, qh = fit_predict_quantile_bounds(
                Xt_itr, y_tr[itr], Xt_iva, alpha=0.10, seed=42 + f_idx * 10 + j_idx, n_jobs=n_jobs, fast_inner=True
            )
            q_lo_in[iva] = ql
            q_hi_in[iva] = qh

    # 2. Full outer training fold -> outer test fold
    prep_out = FoldRegPreprocessor().fit(df_tr)
    Xs_tr = prep_out.transform_std(df_tr)
    Xs_te = prep_out.transform_std(df_te)
    Xt_tr = prep_out.transform_tree(df_tr)
    Xt_te = prep_out.transform_tree(df_te)

    tt_out = TargetTransform(mode).fit(y_tr)
    z_tr = tt_out.transform(y_tr)
    for m_i, fam in enumerate(CPU_FAMILIES):
        pz = fit_predict_reg_family(
            fam,
            Xs_tr,
            Xt_tr,
            None,
            z_tr,
            Xs_te,
            Xt_te,
            None,
            seed=42 + f_idx,
            n_jobs=n_jobs,
            fast_inner=False,
        )
        out_preds[:, m_i] = tt_out.inverse_transform(pz)

    if compute_quantiles:
        q_lo_te, q_hi_te = fit_predict_quantile_bounds(
            Xt_tr, y_tr, Xt_te, alpha=0.10, seed=42 + f_idx, n_jobs=n_jobs, fast_inner=False
        )

    return in_preds, out_preds, q_lo_in, q_hi_in, q_lo_te, q_hi_te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=str, default="all", help="Comma-separated OpenML IDs or 'all'")
    ap.add_argument("--n-jobs", type=int, default=6)
    args = ap.parse_args()

    manifest = json.loads((DATA_DIR / "manifest_tabreg_sha256.json").read_text(encoding="utf-8"))
    tt_map = json.loads((OOF_DIR / "target_transforms_25.json").read_text(encoding="utf-8"))

    if args.ids.lower() == "all":
        target_ids = [e["openml_id"] for e in manifest["datasets"]]
    else:
        target_ids = [int(x.strip()) for x in args.ids.split(",") if x.strip()]

    entries = [e for e in manifest["datasets"] if e["openml_id"] in target_ids]
    print(f"[INFO] Running CPU families on {len(entries)} datasets with n_jobs={args.n_jobs}", flush=True)

    t0 = time.time()
    for idx, ent in enumerate(entries, 1):
        did = ent["openml_id"]
        out_npz = OOF_DIR / f"cpu_reg_{did}.npz"
        if out_npz.exists():
            print(f"[{idx:02d}/{len(entries)}] SKIP existing {out_npz.name}", flush=True)
            continue

        ds_t = time.time()
        df = pd.read_parquet(DATA_DIR / ent["parquet_file"])
        X_df = df.drop(columns=["__target__"])
        y = df["__target__"].to_numpy(dtype=np.float64)
        n = len(y)
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        outer_splits = list(kf.split(X_df))
        modes = tt_map[str(did)]["fold_modes"]

        n_fam = len(CPU_FAMILIES)
        outer_all = np.zeros((n, n_fam), dtype=np.float64)
        id_outer_all = np.zeros((n, n_fam), dtype=np.float64)
        q_lo_outer = np.zeros(n, dtype=np.float64)
        q_hi_outer = np.zeros(n, dtype=np.float64)

        save_dict = {
            "y_true": y.astype(np.float64),
            "families": np.array(CPU_FAMILIES),
        }

        for f_idx, (tr_idx, te_idx) in enumerate(outer_splits):
            df_tr = X_df.iloc[tr_idx].reset_index(drop=True)
            y_tr = y[tr_idx]
            df_te = X_df.iloc[te_idx].reset_index(drop=True)
            mode = modes[f_idx]

            in_p, out_p, qli, qhi, qlt, qht = run_fold_all_cpu(
                df_tr, y_tr, df_te, f_idx, mode, args.n_jobs, compute_quantiles=True
            )
            outer_all[te_idx] = out_p
            q_lo_outer[te_idx] = qlt
            q_hi_outer[te_idx] = qht
            save_dict[f"inner_f{f_idx}"] = in_p
            save_dict[f"q_lo_in_f{f_idx}"] = qli
            save_dict[f"q_hi_in_f{f_idx}"] = qhi

            if mode == "identity":
                id_outer_all[te_idx] = out_p
                save_dict[f"id_inner_f{f_idx}"] = in_p
            else:
                id_in_p, id_out_p, _, _, _, _ = run_fold_all_cpu(
                    df_tr, y_tr, df_te, f_idx, "identity", args.n_jobs, compute_quantiles=False
                )
                id_outer_all[te_idx] = id_out_p
                save_dict[f"id_inner_f{f_idx}"] = id_in_p

        save_dict["outer_preds"] = outer_all
        save_dict["id_outer_preds"] = id_outer_all
        save_dict["q_lo_outer"] = q_lo_outer
        save_dict["q_hi_outer"] = q_hi_outer
        np.savez_compressed(out_npz, **save_dict)

        krr_m = compute_regression_metrics(y, outer_all[:, 2])
        cb_m = compute_regression_metrics(y, outer_all[:, 5])
        lgb_m = compute_regression_metrics(y, outer_all[:, 4])
        print(
            f"[{idx:02d}/{len(entries)}] CPU id={did:5d} {ent['name']:26s} N={n:5d} "
            f"KRR={krr_m['nrmse']:.4f} LGB={lgb_m['nrmse']:.4f} CB={cb_m['nrmse']:.4f} ({time.time()-ds_t:.1f}s)",
            flush=True,
        )
    print(f"[DONE] Completed {len(entries)} CPU datasets in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
