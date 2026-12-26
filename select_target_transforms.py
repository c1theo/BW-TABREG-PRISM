"""Step 1 (Pure CPU, zero PyTorch OpenMP conflict):
Deterministically select strictly inside-fold target transforms
(Identity vs Signed-Log vs Yeo-Johnson) across all 25 OpenML-CTR23 datasets
(125 outer folds), persisting oof/target_transforms_25.json.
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

from tabreg_core import select_target_transform_inner_cv


def main():
    manifest = json.loads((DATA_DIR / "manifest_tabreg_sha256.json").read_text(encoding="utf-8"))
    tt_path = OOF_DIR / "target_transforms_25.json"
    tt_map = json.loads(tt_path.read_text(encoding="utf-8")) if tt_path.exists() else {}

    t0 = time.time()
    for idx, ent in enumerate(manifest["datasets"], 1):
        did = str(ent["openml_id"])
        if did in tt_map:
            continue
        df = pd.read_parquet(DATA_DIR / ent["parquet_file"])
        X_df = df.drop(columns=["__target__"])
        y = df["__target__"].to_numpy(dtype=np.float64)
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        modes = []
        for f_idx, (tr_idx, _) in enumerate(kf.split(X_df)):
            m = select_target_transform_inner_cv(
                X_df.iloc[tr_idx].reset_index(drop=True),
                y[tr_idx],
                seed=42 + f_idx,
                n_jobs=4,
            )
            modes.append(m)
        tt_map[did] = {"name": ent["name"], "skew": ent["target_skew"], "fold_modes": modes}
        tt_path.write_text(json.dumps(tt_map, indent=2), encoding="utf-8")
        print(f"[{idx:02d}/25] id={did:5s} {ent['name']:30s} skew={ent['target_skew']:+6.2f} -> {modes}", flush=True)
    print(f"[DONE] All 25 target transforms selected in {time.time() - t0:.1f}s -> {tt_path}", flush=True)


if __name__ == "__main__":
    main()
