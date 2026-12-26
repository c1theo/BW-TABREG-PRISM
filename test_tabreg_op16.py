"""Automated Hostile OP-16 Verification Suite for BW-TABREG-PRISM
(25 Official OpenML-CTR23 Regression Datasets, 125 Outer Folds, 137,468 Rows, Zero TabPFN).
"""
from __future__ import annotations

import ast
import hashlib
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.model_selection import KFold

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets"
OOF_DIR = ROOT / "oof"
RES_DIR = ROOT / "results"
sys.path.insert(0, str(ROOT))

from tabreg_core import (
    BASE_FAMILIES,
    FoldRegPreprocessor,
    TargetTransform,
    compute_interval_metrics,
    compute_regression_metrics,
    fit_predict_reg_family,
)


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_1_zero_tabpfn_and_cleanroom_hygiene():
    """AST + text scan asserting ZERO TabPFN references, ZERO em/en dashes, and ZERO leaks."""
    py_files = [
        "fetch_tabreg_datasets.py",
        "tabreg_core.py",
        "select_target_transforms.py",
        "run_mlp_ple_gpu_local.py",
        "run_cpu_reg_families.py",
        "run_tabreg_prism_stack_and_report.py",
    ]
    for fn in py_files:
        src = (ROOT / fn).read_text(encoding="utf-8")
        assert "\u2014" not in src and "\u2013" not in src, f"Em/en dash in {fn}"
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                names = [a.name for a in node.names]
                for s in [mod] + names:
                    assert "tabpfn" not in s.lower(), f"TabPFN import in {fn}: {s}"
            elif isinstance(node, ast.Name):
                assert "tabpfn" not in node.id.lower(), f"TabPFN identifier in {fn}: {node.id}"
            elif isinstance(node, ast.Attribute):
                assert "tabpfn" not in node.attr.lower(), f"TabPFN attribute in {fn}: {node.attr}"

    rep = (ROOT / "BW_TABREG_PRISM_REPORT.md").read_text(encoding="utf-8")
    assert "\u2014" not in rep and "\u2013" not in rep, "Em/en dash found in BW_TABREG_PRISM_REPORT.md!"
    for pat in [r"[A-Za-z]:\\Users\\", r"[A-Za-z]:/Users/", r"sk-or-", r"ghp_", r"gho_"]:
        assert not re.search(pat, rep), f"Forbidden leak pattern {pat} in report!"


def test_2_dataset_manifest_sha256_pinned():
    """Verify all 25 official OpenML-CTR23 parquet files match their pinned 64-hex SHA-256 digests."""
    m = json.loads((DATA_DIR / "manifest_tabreg_sha256.json").read_text(encoding="utf-8"))
    assert m["n_datasets"] == 25 and len(m["datasets"]) == 25
    row_sum = 0
    for ent in m["datasets"]:
        p = DATA_DIR / ent["parquet_file"]
        assert p.exists(), f"Missing {p}"
        assert p.stat().st_size == ent["bytes"]
        assert sha256_file(p) == ent["sha256"]
        row_sum += ent["n_rows"]
    assert row_sum == m["total_rows"]


def test_3_hostile_test_target_corruption_invariance_zero_drift():
    """Live OP-16 proof: overwriting 100% of outer-test targets with +/-1e9 produces 0.0 drift."""
    df = pd.read_parquet(DATA_DIR / "openml_44960.parquet")
    X_df = df.drop(columns=["__target__"])
    y_clean = df["__target__"].to_numpy(dtype=np.float64)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, te_idx = next(kf.split(X_df))

    rng = np.random.default_rng(12345)
    y_corrupt = y_clean.copy()
    y_corrupt[te_idx] = 1e9 * rng.standard_normal(len(te_idx))

    def run_fold(y_vec):
        prep = FoldRegPreprocessor().fit(X_df.iloc[tr_idx])
        Xs_tr = prep.transform_std(X_df.iloc[tr_idx])
        Xs_te = prep.transform_std(X_df.iloc[te_idx])
        Xt_tr = prep.transform_tree(X_df.iloc[tr_idx])
        Xt_te = prep.transform_tree(X_df.iloc[te_idx])
        tt = TargetTransform("yeo_johnson").fit(y_vec[tr_idx])
        z_tr = tt.transform(y_vec[tr_idx])
        p_r = tt.inverse_transform(fit_predict_reg_family("Ridge", Xs_tr, Xt_tr, None, z_tr, Xs_te, Xt_te, None, seed=42, n_jobs=1))
        p_k = tt.inverse_transform(fit_predict_reg_family("BW_RFF_KRR", Xs_tr, Xt_tr, None, z_tr, Xs_te, Xt_te, None, seed=42, n_jobs=1))
        p_l = tt.inverse_transform(fit_predict_reg_family("LightGBM", Xs_tr, Xt_tr, None, z_tr, Xs_te, Xt_te, None, seed=42, n_jobs=1))
        return Xs_te, p_r, p_k, p_l

    X1, r1, k1, l1 = run_fold(y_clean)
    X2, r2, k2, l2 = run_fold(y_corrupt)
    assert float(np.max(np.abs(X1 - X2))) == 0.0
    assert float(np.max(np.abs(r1 - r2))) == 0.0
    assert float(np.max(np.abs(k1 - k2))) == 0.0
    assert float(np.max(np.abs(l1 - l2))) == 0.0


def test_4_independent_disk_oof_replay_and_fold_disjointness():
    """Independently replay all 25 persisted prism_reg_final_*.npz archives across all 12+3 arms."""
    summary = json.loads((RES_DIR / "tabreg_prism_summary.json").read_text(encoding="utf-8"))
    assert summary["n_datasets"] == 25 and summary["n_outer_folds_total"] == 125

    arms = list(summary["aggregate_metrics"].keys())
    replayed = {a: {"nrmse": [], "r2": [], "nmae": []} for a in arms}
    replayed_iv = {k: {"cov": [], "nmpiw": [], "nwinkler": []} for k in ("CQR_PRISM", "HomoConformal_PRISM", "RawQuantile_LGBM")}
    total_rows = 0

    for ds in summary["per_dataset"]:
        did = ds["openml_id"]
        z = np.load(OOF_DIR / f"prism_reg_final_{did}.npz")
        y = z["y_true"].astype(np.float64)
        fids = z["fold_ids"]
        n = len(y)
        total_rows += n
        assert n == ds["n_rows"]

        # Verify exact KFold(5, shuffle=True, random_state=42) disjointness
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        expected_fids = np.zeros(n, dtype=np.int32)
        for fi, (_, te_idx) in enumerate(kf.split(np.arange(n))):
            expected_fids[te_idx] = fi
        assert np.array_equal(fids, expected_fids), f"Fold mismatch on {did}"

        for a in arms:
            p = z[f"pred_{a}"].astype(np.float64)
            assert np.all(np.isfinite(p)), f"Non-finite pred in {did} {a}"
            m = compute_regression_metrics(y, p)
            assert abs(m["nrmse"] - ds["metrics"][a]["nrmse"]) < 1e-5
            assert abs(m["r2"] - ds["metrics"][a]["r2"]) < 1e-5
            assert abs(m["nmae"] - ds["metrics"][a]["nmae"]) < 1e-5
            replayed[a]["nrmse"].append(m["nrmse"])
            replayed[a]["r2"].append(m["r2"])
            replayed[a]["nmae"].append(m["nmae"])

        for im, (lk, hk) in [
            ("CQR_PRISM", ("cqr_lo", "cqr_hi")),
            ("HomoConformal_PRISM", ("homo_lo", "homo_hi")),
            ("RawQuantile_LGBM", ("raw_q_lo", "raw_q_hi")),
        ]:
            lo = z[lk].astype(np.float64)
            hi = z[hk].astype(np.float64)
            assert np.all(hi >= lo - 1e-9), f"Inverted interval on {did} {im}"
            ivm = compute_interval_metrics(y, lo, hi, alpha=0.10)
            assert abs(ivm["coverage"] - ds["intervals"][im]["coverage"]) < 1e-5
            assert abs(ivm["nmpiw"] - ds["intervals"][im]["nmpiw"]) < 1e-5
            assert abs(ivm["nwinkler"] - ds["intervals"][im]["nwinkler"]) < 1e-5
            replayed_iv[im]["cov"].append(ivm["coverage"])
            replayed_iv[im]["nmpiw"].append(ivm["nmpiw"])
            replayed_iv[im]["nwinkler"].append(ivm["nwinkler"])

    assert total_rows == summary["total_rows"]
    for a in arms:
        assert abs(np.mean(replayed[a]["nrmse"]) - summary["aggregate_metrics"][a]["mean_nrmse"]) < 1e-5
        assert abs(np.mean(replayed[a]["r2"]) - summary["aggregate_metrics"][a]["mean_r2"]) < 1e-5

    # Independently verify Friedman chi2 on NRMSE across 8 Base+PRISM arms
    f_arms = BASE_FAMILIES + ["BW_TABREG_PRISM"]
    mat = np.array([replayed[a]["nrmse"] for a in f_arms], dtype=np.float64)
    chi2, pv = friedmanchisquare(*[mat[i] for i in range(len(f_arms))])
    assert abs(chi2 - summary["friedman_nemenyi_7base_plus_prism"]["nrmse"]["friedman_chi2"]) < 1e-3

    # Independently verify Paired Wilcoxon vs CatBoost on NRMSE
    diff = np.array(replayed["CatBoost"]["nrmse"]) - np.array(replayed["BW_TABREG_PRISM"]["nrmse"])
    _, wp = wilcoxon(diff[np.abs(diff) > 1e-12], alternative="two-sided")
    assert abs(wp - summary["paired_wilcoxon"]["nrmse"]["BW_TABREG_PRISM_vs_CatBoost"]["wilcoxon_p_two_sided"]) < 1e-9


def test_5_summary_null_controls_report_and_dashboard_parity():
    """Verify shuffled-target null controls collapse, report matches summary, and dashboard PNG is valid."""
    summary = json.loads((RES_DIR / "tabreg_prism_summary.json").read_text(encoding="utf-8"))
    nc = summary["op16_audits"]["shuffled_target_null_controls"]
    assert len(nc) == 3
    for k, v in nc.items():
        assert v["r2"] <= 0.05, f"Null control failed on {k}: R^2={v['r2']}"
        assert v["nrmse"] >= 0.97, f"Null control NRMSE too low on {k}: {v['nrmse']}"

    rep = (ROOT / "BW_TABREG_PRISM_REPORT.md").read_text(encoding="utf-8")
    assert f"{summary['total_rows']:,}" in rep
    assert f"{summary['aggregate_metrics']['BW_TABREG_PRISM']['mean_nrmse']:.4f}" in rep
    assert f"{summary['aggregate_metrics']['BW_TABREG_PRISM']['mean_r2']:.4f}" in rep

    png = RES_DIR / "bw_tabreg_prism_dashboard.png"
    assert png.exists() and png.stat().st_size > 100_000
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
