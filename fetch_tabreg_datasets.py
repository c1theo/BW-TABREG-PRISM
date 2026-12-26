"""Download and 64-hex SHA-256 pin all 25 official OpenML-CTR23 (Suite 353)
regression datasets with N <= 21,000 rows (strict deterministic selection,
zero cherry-picking, zero TabPFN).
"""
from __future__ import annotations

import hashlib
import json
import pathlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Deterministic rule: ALL 25 official OpenML-CTR23 (Suite 353) datasets with N <= 21,000
CTR23_25_IDS = [
    44962,  # forest_fires (517)
    44967,  # student_performance_por (649)
    44960,  # energy_efficiency (768)
    44994,  # cars (804)
    44970,  # QSAR_fish_toxicity (908)
    44959,  # concrete_compressive_strength (1030)
    44965,  # geographical_origin_of_music (1059)
    44966,  # solar_flare (1066)
    44987,  # socmob (1156)
    41021,  # Moneyball (1232)
    44957,  # airfoil_self_noise (1503)
    44972,  # red_wine (1599)
    44958,  # auction_verification (2043)
    45402,  # space_ga (3107)
    44956,  # abalone (4177)
    44971,  # white_wine (4898)
    44978,  # cpu_activity (8192)
    44980,  # kin8nm (8192)
    44981,  # pumadyn32nh (8192)
    44973,  # grid_stability (10000)
    44990,  # brazilian_houses (10692)
    44969,  # naval_propulsion_plant (11934)
    44983,  # miami_housing (13932)
    45012,  # fifa (19178)
    44977,  # california_housing (20640)
]


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    manifest_entries = []
    total_rows = 0
    for idx, did in enumerate(CTR23_25_IDS, 1):
        out_pq = DATA_DIR / f"openml_{did}.parquet"
        bunch = fetch_openml(data_id=did, as_frame=True, parser="auto")
        df = bunch.frame.copy()
        target_col = bunch.target.name if bunch.target is not None else df.columns[-1]
        y = pd.to_numeric(df[target_col], errors="coerce")
        valid_mask = y.notna() & np.isfinite(y.to_numpy(dtype=np.float64))
        df = df.loc[valid_mask].reset_index(drop=True)
        y = y.loc[valid_mask].reset_index(drop=True)

        # Move target to canonical last column "__target__"
        X = df.drop(columns=[target_col]).copy()
        for c in X.columns:
            if isinstance(X[c].dtype, pd.CategoricalDtype) or X[c].dtype == object or str(X[c].dtype) == "string":
                X[c] = X[c].astype(str).replace({"nan": "__MISSING__", "None": "__MISSING__", "<NA>": "__MISSING__"})
            else:
                X[c] = pd.to_numeric(X[c], errors="coerce").astype(np.float64)
        X["__target__"] = y.astype(np.float64)
        X.to_parquet(out_pq, index=False)

        n_rows = len(X)
        n_feat = X.shape[1] - 1
        n_cat = sum(1 for c in X.columns[:-1] if X[c].dtype == object or str(X[c].dtype) == "string")
        y_vals = X["__target__"].to_numpy(dtype=np.float64)
        y_std = float(np.std(y_vals))
        y_skew = float(pd.Series(y_vals).skew())
        digest = sha256_file(out_pq)
        nbytes = out_pq.stat().st_size
        total_rows += n_rows

        name = bunch.details.get("name", f"openml_{did}")
        manifest_entries.append({
            "openml_id": did,
            "name": name,
            "parquet_file": out_pq.name,
            "n_rows": n_rows,
            "n_features": n_feat,
            "n_categorical": n_cat,
            "target_col_original": str(target_col),
            "target_mean": round(float(np.mean(y_vals)), 6),
            "target_std": round(y_std, 6),
            "target_skew": round(y_skew, 4),
            "bytes": nbytes,
            "sha256": digest,
        })
        print(
            f"[{idx:02d}/25] id={did:5d} {name:32s} N={n_rows:6d} d={n_feat:3d} cat={n_cat:2d} "
            f"skew={y_skew:+6.2f} sha={digest[:12]}",
            flush=True,
        )

    manifest = {
        "suite": "Official OpenML-CTR23 (Suite 353) Deterministic All-N<=21000 Subset",
        "selection_rule": "All 25 official OpenML-CTR23 (Suite 353) regression datasets with N <= 21,000 instances",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_datasets": len(manifest_entries),
        "total_rows": total_rows,
        "datasets": manifest_entries,
    }
    mpath = DATA_DIR / "manifest_tabreg_sha256.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] Pinned {len(manifest_entries)} datasets ({total_rows:,} rows) -> {mpath}")


if __name__ == "__main__":
    main()
