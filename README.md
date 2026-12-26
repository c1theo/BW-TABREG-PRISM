# BW-TABREG-PRISM

**Commercial-Safe Multi-Family Nested Regression Stacking, Exact LOO Spectral Kernel Fusion, Piecewise-Linear Tabular ResNet, and Heteroscedastic Conformalized Quantile Regression on Official OpenML-CTR23**

- **Author:** Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai))
- **License:** MIT (code) / CC-BY-4.0 (report and results)
- **Commercial Safety:** 100% commercial-safe weights ONLY (`CatBoost`, `LightGBM`, `XGBoost`, `MLP_PLE`, `BW_RFF_KRR`, `ExtraTrees`, `Ridge`; **ZERO** `TabPFN v2.5` non-commercial weights)

![BW-TABREG-PRISM 4-Panel Dashboard](results/bw_tabreg_prism_dashboard.png)

## Verified Headline Results (All 25 Official OpenML-CTR23 Datasets N <= 21,000, 125 Outer Folds, 137,468 Rows)

| Model Arm | Mean NRMSE (Rank) | Mean R^2 (Rank) | Mean NMAE (Rank) | Paired Wilcoxon NRMSE vs PRISM |
|---|---:|---:|---:|---|
| **BW_TABREG_PRISM** | **0.4484 (1.48)** | **0.7063 (1.48)** | **0.2645 (1.80)** | Reference (#1 Overall) |
| CatBoost | 0.4774 (3.52) | 0.6732 (3.52) | 0.2836 (3.60) | 23W-0T-2L (`p=1.97e-06`) |
| Abl_EqualBlend | 0.4789 | 0.6839 | 0.2897 | 23W-0T-2L (`p=1.49e-06`) |
| XGBoost | 0.4872 (4.16) | 0.6538 (4.16) | 0.2871 (3.76) | 22W-0T-3L (`p=1.01e-05`) |
| LightGBM | 0.4888 (4.76) | 0.6615 (4.76) | 0.2918 (4.80) | 25W-0T-0L (`p=5.96e-08`) |
| MLP_PLE | 0.4908 (5.24) | 0.6637 (5.24) | 0.2946 (5.20) | 24W-0T-1L (`p=4.17e-07`) |
| ExtraTrees | 0.4993 (4.56) | 0.6660 (4.56) | 0.2945 (4.48) | 23W-0T-2L (`p=6.56e-06`) |
| BW_RFF_KRR | 0.5253 (5.32) | 0.6343 (5.32) | 0.3279 (5.28) | 23W-0T-2L (`p=1.49e-06`) |
| Ridge | 0.6769 (6.96) | 0.4966 (6.96) | 0.4366 (7.08) | 23W-0T-2L (`p=4.17e-07`) |

- **Heteroscedastic 90% CQR Intervals:** `90.18%` empirical coverage, `#1` Normalized Winkler Score **`1.8103`** (`22W-0T-3L, p=1.97e-06` vs Raw LGBM Quantiles `77.68% / 2.0143`; `14W-0T-11L, p=0.396` NS vs Homoscedastic Conformal `91.26% / 1.8998`).

## Zero-Leakage Reproducibility

This repository ships all 25 persisted outer-fold prediction archives (`oof/prism_reg_final_*.npz`, `137,468` rows across `125` outer folds, `12` point arms, and `3` interval arms), the 64-hex SHA-256 dataset manifest (`datasets/manifest_tabreg_sha256.json`), the full summary JSON (`results/tabreg_prism_summary.json`), the full scientific report (`BW_TABREG_PRISM_REPORT.md`), and the automated verification suite (`test_tabreg_op16.py`).

```bash
# 1. Fetch and verify all 25 SHA-256 pinned official OpenML-CTR23 datasets
python fetch_tabreg_datasets.py

# 2. Run the full 5-test zero-leakage and independent OOF replay audit
python -m pytest -v test_tabreg_op16.py

# 3. Regenerate the 300-DPI dashboard and report from persisted results
python run_tabreg_prism_stack_and_report.py --regen-only
```

See [BW_TABREG_PRISM_REPORT.md](BW_TABREG_PRISM_REPORT.md) for complete per-dataset tables, Friedman/Nemenyi tests, paired Wilcoxon statistics, and honest scientific disclosures.
