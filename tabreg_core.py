"""BW-TABREG-PRISM Core Library (100% Commercial-Safe, Strictly Fold-Local, Zero TabPFN).

Implements:
  1. FoldRegPreprocessor: strictly fold-local median imputation, missing indicators,
     quantile Winsorization, standardization, frequency + capped one-hot categorical encoding,
     and train-only quantile bin edges for Piecewise Linear Embeddings (PLE).
  2. Inside-Fold TargetTransformSelector: Identity vs Signed-Log vs Yeo-Johnson selected
     strictly via inner CV evaluated on exact inverse-transformed original target scale.
  3. BW_RFF_KRR: Exact Closed-Form Multi-Scale RBF + Laplace Random Fourier Features +
     Orthogonalized Nystrom RBF/Matern-3/2 Kernel Ridge with Analytic LOO-CV via one
     Gram eigendecomposition (zero inner refitting).
  4. MLP_PLE: Piecewise-Linear-Embedding Tabular ResNet (Gorishniy et al., NeurIPS 2022)
     on PyTorch CUDA (RTX 4060) / CPU with strictly train-internal early stopping.
  5. Commercial-safe tree/linear baselines: Ridge (analytic LOO), ExtraTrees, XGBoost,
     LightGBM, CatBoost, plus fold-local LightGBM Quantile (0.05 / 0.95) for Heteroscedastic CQR.
  6. Regression & Conformal metrics: NRMSE, RMSE, R^2, MAE, NMAE, 90% Coverage, NMPIW, Winkler Score.
"""
from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import PowerTransformer

warnings.filterwarnings("ignore")

BASE_FAMILIES = [
    "Ridge",
    "ExtraTrees",
    "BW_RFF_KRR",
    "MLP_PLE",
    "XGBoost",
    "LightGBM",
    "CatBoost",
]


class FoldRegPreprocessor:
    """Strictly fold-local tabular preprocessor (never touches target y or outer test)."""

    def __init__(self, max_onehot: int = 12, n_ple_bins: int = 16):
        self.max_onehot = max_onehot
        self.n_ple_bins = n_ple_bins
        self.num_cols: List[str] = []
        self.cat_cols: List[str] = []
        self.num_medians: Dict[str, float] = {}
        self.num_has_na: List[str] = []
        self.num_lo: Dict[str, float] = {}
        self.num_hi: Dict[str, float] = {}
        self.num_mean: Optional[np.ndarray] = None
        self.num_std: Optional[np.ndarray] = None
        self.ple_edges: List[np.ndarray] = []
        self.cat_freqs: Dict[str, Dict[str, float]] = {}
        self.cat_top: Dict[str, List[str]] = {}
        self.cat_ord: Dict[str, Dict[str, int]] = {}
        self.std_mean: Optional[np.ndarray] = None
        self.std_scale: Optional[np.ndarray] = None

    def fit(self, df: pd.DataFrame) -> "FoldRegPreprocessor":
        self.num_cols = []
        self.cat_cols = []
        for c in df.columns:
            if df[c].dtype == object or str(df[c].dtype) == "string" or isinstance(df[c].dtype, pd.CategoricalDtype):
                self.cat_cols.append(c)
            else:
                self.num_cols.append(c)

        self.num_medians = {}
        self.num_has_na = []
        self.num_lo = {}
        self.num_hi = {}
        self.ple_edges = []

        for c in self.num_cols:
            arr = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
            finite = np.isfinite(arr)
            if not np.all(finite):
                self.num_has_na.append(c)
            med = float(np.median(arr[finite])) if np.any(finite) else 0.0
            self.num_medians[c] = med
            filled = np.where(finite, arr, med)
            lo = float(np.quantile(filled, 0.005))
            hi = float(np.quantile(filled, 0.995))
            if hi <= lo:
                hi = lo + 1.0
            self.num_lo[c] = lo
            self.num_hi[c] = hi
            clipped = np.clip(filled, lo, hi)
            # Strictly train-fold quantile edges for Gorishniy PLE
            qs = np.linspace(0.0, 1.0, self.n_ple_bins + 1)
            edges = np.unique(np.quantile(clipped, qs))
            if len(edges) < 2:
                edges = np.array([clipped[0] - 0.5, clipped[0] + 0.5], dtype=np.float64)
            self.ple_edges.append(edges)

        n = max(len(df), 1)
        self.cat_freqs = {}
        self.cat_top = {}
        self.cat_ord = {}
        for c in self.cat_cols:
            s = df[c].astype(str).fillna("__MISSING__")
            vc = s.value_counts()
            self.cat_freqs[c] = (vc / float(n)).to_dict()
            self.cat_top[c] = list(vc.index[: self.max_onehot])
            self.cat_ord[c] = {k: i + 1 for i, k in enumerate(vc.index)}

        X_raw = self._build_dense_matrix(df, winsor=True)
        self.std_mean = np.mean(X_raw, axis=0)
        sc = np.std(X_raw, axis=0)
        self.std_scale = np.where(sc > 1e-8, sc, 1.0)
        return self

    def _build_dense_matrix(self, df: pd.DataFrame, winsor: bool) -> np.ndarray:
        parts = []
        for c in self.num_cols:
            arr = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
            finite = np.isfinite(arr)
            filled = np.where(finite, arr, self.num_medians[c])
            if winsor:
                filled = np.clip(filled, self.num_lo[c], self.num_hi[c])
            parts.append(filled.reshape(-1, 1))
            if c in self.num_has_na:
                parts.append((~finite).astype(np.float64).reshape(-1, 1))

        for c in self.cat_cols:
            s = df[c].astype(str).fillna("__MISSING__")
            fmap = self.cat_freqs[c]
            freq = s.map(lambda v: fmap.get(v, 0.0)).to_numpy(dtype=np.float64).reshape(-1, 1)
            parts.append(freq)
            for top_v in self.cat_top[c]:
                parts.append((s.to_numpy() == top_v).astype(np.float64).reshape(-1, 1))

        if not parts:
            return np.zeros((len(df), 1), dtype=np.float64)
        return np.hstack(parts)

    def transform_std(self, df: pd.DataFrame) -> np.ndarray:
        X = self._build_dense_matrix(df, winsor=True)
        Xs = (X - self.std_mean) / self.std_scale
        return np.clip(Xs, -10.0, 10.0).astype(np.float64)

    def transform_tree(self, df: pd.DataFrame) -> np.ndarray:
        parts = []
        for c in self.num_cols:
            arr = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
            finite = np.isfinite(arr)
            filled = np.where(finite, arr, self.num_medians[c])
            parts.append(filled.reshape(-1, 1))
            if c in self.num_has_na:
                parts.append((~finite).astype(np.float64).reshape(-1, 1))
        for c in self.cat_cols:
            s = df[c].astype(str).fillna("__MISSING__")
            fmap = self.cat_freqs[c]
            omap = self.cat_ord[c]
            parts.append(s.map(lambda v: fmap.get(v, 0.0)).to_numpy(dtype=np.float64).reshape(-1, 1))
            parts.append(s.map(lambda v: float(omap.get(v, 0))).to_numpy(dtype=np.float64).reshape(-1, 1))
            for top_v in self.cat_top[c]:
                parts.append((s.to_numpy() == top_v).astype(np.float64).reshape(-1, 1))
        if not parts:
            return np.zeros((len(df), 1), dtype=np.float32)
        return np.hstack(parts).astype(np.float32)

    def transform_ple(self, df: pd.DataFrame) -> np.ndarray:
        """Exact Gorishniy et al. (NeurIPS 2022) Piecewise Linear Embeddings on train quantile bins."""
        parts = []
        for idx, c in enumerate(self.num_cols):
            arr = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
            finite = np.isfinite(arr)
            filled = np.where(finite, arr, self.num_medians[c])
            clipped = np.clip(filled, self.num_lo[c], self.num_hi[c])
            edges = self.ple_edges[idx]
            lo_e = edges[:-1]
            hi_e = edges[1:]
            widths = np.maximum(hi_e - lo_e, 1e-8)
            # PLE_t(x) = clip((x - b_t) / (b_{t+1} - b_t), 0, 1)
            ple = np.clip((clipped[:, None] - lo_e[None, :]) / widths[None, :], 0.0, 1.0)
            parts.append(ple)
            if c in self.num_has_na:
                parts.append((~finite).astype(np.float64).reshape(-1, 1))

        for c in self.cat_cols:
            s = df[c].astype(str).fillna("__MISSING__")
            fmap = self.cat_freqs[c]
            parts.append(s.map(lambda v: fmap.get(v, 0.0)).to_numpy(dtype=np.float64).reshape(-1, 1))
            for top_v in self.cat_top[c]:
                parts.append((s.to_numpy() == top_v).astype(np.float64).reshape(-1, 1))

        if not parts:
            return np.zeros((len(df), 1), dtype=np.float32)
        return np.hstack(parts).astype(np.float32)


class TargetTransform:
    """Strictly fold-local reversible target transformation."""

    def __init__(self, mode: str = "identity"):
        assert mode in ("identity", "signed_log", "yeo_johnson")
        self.mode = mode
        self.med = 0.0
        self.scale = 1.0
        self.pt: Optional[PowerTransformer] = None
        self.y_min = -1e12
        self.y_max = 1e12
        self.z_min = -1e12
        self.z_max = 1e12

    def fit(self, y: np.ndarray) -> "TargetTransform":
        y = np.asarray(y, dtype=np.float64)
        self.med = float(np.median(y))
        iqr = float(np.quantile(y, 0.75) - np.quantile(y, 0.25))
        sd = float(np.std(y))
        span = max(float(np.max(y) - np.min(y)), sd, 1e-6)
        self.y_min = float(np.min(y)) - 1.5 * span
        self.y_max = float(np.max(y)) + 1.5 * span
        self.scale = max(iqr / 1.349, sd * 0.25, 1e-6)

        if self.mode == "yeo_johnson":
            try:
                self.pt = PowerTransformer(method="yeo-johnson", standardize=True)
                z = self.pt.fit_transform(y.reshape(-1, 1)).ravel()
                if not np.all(np.isfinite(z)):
                    self.mode = "identity"
                    self.pt = None
                else:
                    z_span = max(float(np.max(z) - np.min(z)), 1.0)
                    self.z_min = float(np.min(z)) - 0.75 * z_span
                    self.z_max = float(np.max(z)) + 0.75 * z_span
            except Exception:
                self.mode = "identity"
                self.pt = None
        elif self.mode == "signed_log":
            z = self.transform(y)
            z_span = max(float(np.max(z) - np.min(z)), 1.0)
            self.z_min = float(np.min(z)) - 0.75 * z_span
            self.z_max = float(np.max(z)) + 0.75 * z_span
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64)
        if self.mode == "identity":
            return y.copy()
        if self.mode == "signed_log":
            diff = (y - self.med) / self.scale
            return np.sign(diff) * np.log1p(np.abs(diff))
        z = self.pt.transform(y.reshape(-1, 1)).ravel()
        return np.nan_to_num(z, nan=0.0, posinf=self.z_max, neginf=self.z_min)

    def inverse_transform(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        if self.mode == "identity":
            return z.copy()
        zc = np.clip(z, self.z_min, self.z_max)
        if self.mode == "signed_log":
            zc = np.clip(zc, -18.0, 18.0)
            out = self.med + np.sign(zc) * self.scale * np.expm1(np.abs(zc))
            return np.clip(out, self.y_min, self.y_max)
        out = self.pt.inverse_transform(zc.reshape(-1, 1)).ravel()
        out = np.nan_to_num(out, nan=self.med, posinf=self.y_max, neginf=self.y_min)
        return np.clip(out, self.y_min, self.y_max)


def exact_loo_ridge_fit_predict(
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    Z_te: np.ndarray,
    lambdas: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Exact Closed-Form Analytic LOO-CV Ridge via single Gram eigendecomposition.

    Uses Z^T Z = V diag(ev) V^T so hat-matrix diagonal H_ii(lam) and exact LOO
    residuals e_i^{LOO}(lam) = (y_i - yhat_i) / (1 - H_ii) are evaluated in closed form
    across all candidate lambdas with zero inner refitting.
    """
    n, d = Z_tr.shape
    y_mean = float(np.mean(y_tr))
    yc = y_tr - y_mean

    z_mean = np.mean(Z_tr, axis=0)
    Zc_tr = Z_tr - z_mean
    Zc_te = Z_te - z_mean

    G = Zc_tr.T @ Zc_tr  # (d, d)
    ev, V = np.linalg.eigh(G)
    ev = np.maximum(ev, 0.0)

    # Project onto eigenbasis: A = Zc_tr @ V (n x d), b = A^T yc (d,)
    A = Zc_tr @ V
    A_sq = A * A
    b = A.T @ yc

    if lambdas is None:
        ev_max = max(float(ev[-1]), 1.0)
        lambdas = ev_max * np.logspace(-6, 1.5, 28)

    best_loo = np.inf
    best_lam = float(lambdas[0])
    best_coeff = None

    inv_n = 1.0 / max(n, 1)
    for lam in lambdas:
        denom = ev + lam
        filt = 1.0 / np.maximum(denom, 1e-12)
        c = filt * b  # (d,)
        yhat = A @ c
        # Exact hat diagonal including intercept (1/n)
        h_diag = inv_n + (A_sq @ filt)
        one_minus_h = np.maximum(1.0 - h_diag, 1e-4)
        loo_err = (yc - yhat) / one_minus_h
        loo_mse = float(np.mean(loo_err * loo_err))
        if loo_mse < best_loo:
            best_loo = loo_mse
            best_lam = float(lam)
            best_coeff = c

    w = V @ best_coeff
    pred = y_mean + (Zc_te @ w)
    return pred.astype(np.float64), best_lam


def build_multiscale_rff_nystrom(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int = 42,
    n_rff_per_scale: int = 64,
    max_nystrom: int = 224,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build Multi-Scale RBF + Laplace RFF + Orthogonalized Nystrom RBF/Matern-3/2 features."""
    rng = np.random.default_rng(seed)
    n_tr, d = X_tr.shape

    # Train-only median heuristic for kernel bandwidth
    sub_n = min(n_tr, 512)
    sub_idx = rng.choice(n_tr, size=sub_n, replace=False) if n_tr > sub_n else np.arange(n_tr)
    X_sub = X_tr[sub_idx]
    sq_norms = np.sum(X_sub * X_sub, axis=1, keepdims=True)
    d2 = np.maximum(sq_norms + sq_norms.T - 2.0 * (X_sub @ X_sub.T), 0.0)
    tri = d2[np.triu_indices(sub_n, k=1)]
    pos = tri[tri > 1e-10]
    med_dist = float(np.sqrt(np.median(pos))) if len(pos) > 0 else float(np.sqrt(max(d, 1)))
    med_dist = max(med_dist, 1e-3)

    scales = [0.5 * med_dist, 1.0 * med_dist, 2.0 * med_dist]
    tr_blocks = [X_tr]
    te_blocks = [X_te]

    # 1. Multi-scale RBF (Gaussian) + Laplace (Cauchy) Random Fourier Features
    for s in scales:
        # Gaussian RBF frequencies
        W_rbf = rng.normal(0.0, 1.0 / s, size=(d, n_rff_per_scale))
        b_rbf = rng.uniform(0.0, 2.0 * np.pi, size=(1, n_rff_per_scale))
        scale_c = np.sqrt(2.0 / n_rff_per_scale)
        tr_blocks.append(scale_c * np.cos(X_tr @ W_rbf + b_rbf))
        te_blocks.append(scale_c * np.cos(X_te @ W_rbf + b_rbf))

        # Heavy-tailed Laplace (Cauchy) frequencies
        W_lap = rng.standard_cauchy(size=(d, n_rff_per_scale)) / s
        W_lap = np.clip(W_lap, -30.0 / s, 30.0 / s)
        b_lap = rng.uniform(0.0, 2.0 * np.pi, size=(1, n_rff_per_scale))
        tr_blocks.append(scale_c * np.cos(X_tr @ W_lap + b_lap))
        te_blocks.append(scale_c * np.cos(X_te @ W_lap + b_lap))

    # 2. Orthogonalized Nystrom Exact Kernel Landmarks (RBF + Matern-3/2)
    m_nys = min(max_nystrom, max(24, n_tr // 3))
    if m_nys >= n_tr:
        m_nys = n_tr
    lm_idx = rng.choice(n_tr, size=m_nys, replace=False) if m_nys < n_tr else np.arange(n_tr)
    L = X_tr[lm_idx]
    l_sq = np.sum(L * L, axis=1, keepdims=True)
    xtr_sq = np.sum(X_tr * X_tr, axis=1, keepdims=True)
    xte_sq = np.sum(X_te * X_te, axis=1, keepdims=True)

    d2_mm = np.maximum(l_sq + l_sq.T - 2.0 * (L @ L.T), 0.0)
    d2_trm = np.maximum(xtr_sq + l_sq.T - 2.0 * (X_tr @ L.T), 0.0)
    d2_tem = np.maximum(xte_sq + l_sq.T - 2.0 * (X_te @ L.T), 0.0)

    # Matern-3/2 kernel + RBF kernel average at median scale
    s2 = med_dist * med_dist
    r_mm = np.sqrt(d2_mm) * (np.sqrt(3.0) / med_dist)
    r_trm = np.sqrt(d2_trm) * (np.sqrt(3.0) / med_dist)
    r_tem = np.sqrt(d2_tem) * (np.sqrt(3.0) / med_dist)

    K_mm = 0.5 * np.exp(-0.5 * d2_mm / s2) + 0.5 * (1.0 + r_mm) * np.exp(-r_mm)
    K_trm = 0.5 * np.exp(-0.5 * d2_trm / s2) + 0.5 * (1.0 + r_trm) * np.exp(-r_trm)
    K_tem = 0.5 * np.exp(-0.5 * d2_tem / s2) + 0.5 * (1.0 + r_tem) * np.exp(-r_tem)

    K_mm[np.diag_indices_from(K_mm)] += 1e-5
    ev_k, U_k = np.linalg.eigh(K_mm)
    keep = ev_k > 1e-7 * max(float(ev_k[-1]), 1.0)
    inv_sqrt = U_k[:, keep] * (1.0 / np.sqrt(ev_k[keep]))[None, :]
    tr_blocks.append(K_trm @ inv_sqrt)
    te_blocks.append(K_tem @ inv_sqrt)

    return np.hstack(tr_blocks), np.hstack(te_blocks)


def fit_predict_mlp_ple_torch(
    X_ple_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ple_te: np.ndarray,
    seed: int = 42,
    epochs: int = 45,
) -> np.ndarray:
    """Gorishniy (NeurIPS 2022) Piecewise-Linear-Embedding Tabular ResNet on RTX 4060 GPU / CPU."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_tr, d_in = X_ple_tr.shape
    y_mean = float(np.mean(y_tr))
    y_std = float(np.std(y_tr))
    if y_std < 1e-8:
        return np.full(len(X_ple_te), y_mean, dtype=np.float64)
    y_norm = ((y_tr - y_mean) / y_std).astype(np.float32)

    # Strictly train-internal 12% validation split for early stopping
    rng = np.random.default_rng(seed + 777)
    perm = rng.permutation(n_tr)
    n_val = max(24, int(0.12 * n_tr))
    if n_tr - n_val < 32:
        n_val = max(8, n_tr // 6)
    va_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    X_t = torch.from_numpy(X_ple_tr[tr_idx]).to(device)
    y_t = torch.from_numpy(y_norm[tr_idx]).to(device)
    X_v = torch.from_numpy(X_ple_tr[va_idx]).to(device)
    y_v = torch.from_numpy(y_norm[va_idx]).to(device)
    X_e = torch.from_numpy(X_ple_te).to(device)

    width = 192 if n_tr >= 1500 else 128

    class TabResBlock(nn.Module):
        def __init__(self, w: int, drop: float = 0.15):
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(w),
                nn.Linear(w, w),
                nn.SiLU(),
                nn.Dropout(drop),
                nn.Linear(w, w),
                nn.Dropout(drop * 0.5),
            )

        def forward(self, x):
            return x + self.net(x)

    class PLEResNet(nn.Module):
        def __init__(self, din: int, w: int):
            super().__init__()
            self.in_proj = nn.Linear(din, w)
            self.b1 = TabResBlock(w, 0.15)
            self.b2 = TabResBlock(w, 0.15)
            self.head = nn.Sequential(nn.LayerNorm(w), nn.SiLU(), nn.Linear(w, 1))

        def forward(self, x):
            h = self.in_proj(x)
            h = self.b1(h)
            h = self.b2(h)
            return self.head(h).squeeze(-1)

    model = PLEResNet(d_in, width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    loss_fn = nn.MSELoss()

    batch_size = min(256, max(32, len(tr_idx) // 10))
    best_val = float("inf")
    best_state = None
    patience = 10
    bad = 0

    for ep in range(epochs):
        model.train()
        order = torch.randperm(len(tr_idx), device=device)
        for start in range(0, len(tr_idx), batch_size):
            b_idx = order[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            pred = model(X_t[b_idx])
            loss = loss_fn(pred, y_t[b_idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            v_loss = float(loss_fn(model(X_v), y_v).item())
        if v_loss < best_val - 1e-5:
            best_val = v_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience and ep >= 15:
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        out = []
        for start in range(0, len(X_ple_te), 2048):
            out.append(model(X_e[start : start + 2048]).cpu().numpy())
    pred_norm = np.concatenate(out).astype(np.float64)
    del model, opt, sched, X_t, y_t, X_v, y_v, X_e
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pred_norm * y_std + y_mean


def fit_predict_reg_family(
    family: str,
    X_std_tr: np.ndarray,
    X_tree_tr: np.ndarray,
    X_ple_tr: Optional[np.ndarray],
    y_tr: np.ndarray,
    X_std_te: np.ndarray,
    X_tree_te: np.ndarray,
    X_ple_te: Optional[np.ndarray],
    seed: int = 42,
    n_jobs: int = 4,
    fast_inner: bool = False,
) -> np.ndarray:
    """Fit and predict one commercial-safe regression family strictly on train data."""
    if family == "Ridge":
        pred, _ = exact_loo_ridge_fit_predict(X_std_tr, y_tr, X_std_te)
        return pred

    if family == "BW_RFF_KRR":
        Z_tr, Z_te = build_multiscale_rff_nystrom(
            X_std_tr,
            X_std_te,
            seed=seed,
            n_rff_per_scale=48 if fast_inner else 64,
            max_nystrom=160 if fast_inner else 224,
        )
        pred, _ = exact_loo_ridge_fit_predict(Z_tr, y_tr, Z_te)
        return pred

    if family == "MLP_PLE":
        assert X_ple_tr is not None and X_ple_te is not None
        return fit_predict_mlp_ple_torch(
            X_ple_tr, y_tr, X_ple_te, seed=seed, epochs=32 if fast_inner else 48
        )

    if family == "ExtraTrees":
        m = ExtraTreesRegressor(
            n_estimators=120 if fast_inner else 220,
            min_samples_leaf=2,
            max_features=0.8,
            n_jobs=n_jobs,
            random_state=seed,
        )
        m.fit(X_tree_tr, y_tr)
        return m.predict(X_tree_te).astype(np.float64)

    if family == "XGBoost":
        from xgboost import XGBRegressor

        m = XGBRegressor(
            n_estimators=350 if fast_inner else 600,
            max_depth=6,
            learning_rate=0.05 if fast_inner else 0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            min_child_weight=3,
            tree_method="hist",
            n_jobs=n_jobs,
            random_state=seed,
            verbosity=0,
        )
        m.fit(X_tree_tr, y_tr)
        return m.predict(X_tree_te).astype(np.float64)

    if family == "LightGBM":
        from lightgbm import LGBMRegressor

        m = LGBMRegressor(
            n_estimators=350 if fast_inner else 600,
            num_leaves=31,
            learning_rate=0.05 if fast_inner else 0.04,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            min_child_samples=max(5, min(20, len(y_tr) // 40)),
            n_jobs=n_jobs,
            random_state=seed,
            verbosity=-1,
        )
        m.fit(X_tree_tr, y_tr)
        return m.predict(X_tree_te).astype(np.float64)

    if family == "CatBoost":
        from catboost import CatBoostRegressor

        m = CatBoostRegressor(
            iterations=450 if fast_inner else 750,
            depth=6,
            learning_rate=0.055 if fast_inner else 0.045,
            l2_leaf_reg=3.0,
            random_seed=seed,
            thread_count=n_jobs,
            verbose=0,
        )
        m.fit(X_tree_tr, y_tr)
        return m.predict(X_tree_te).astype(np.float64)

    raise ValueError(f"Unknown family: {family}")


def fit_predict_quantile_bounds(
    X_tree_tr: np.ndarray,
    y_tr: np.ndarray,
    X_tree_te: np.ndarray,
    alpha: float = 0.10,
    seed: int = 42,
    n_jobs: int = 4,
    fast_inner: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fold-local LightGBM pinball quantile regressors for CQR (alpha/2, 1-alpha/2)."""
    from lightgbm import LGBMRegressor

    params = dict(
        n_estimators=220 if fast_inner else 350,
        num_leaves=24,
        learning_rate=0.05,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        min_child_samples=max(8, min(25, len(y_tr) // 35)),
        n_jobs=n_jobs,
        random_state=seed,
        verbosity=-1,
    )
    q_lo_m = LGBMRegressor(objective="quantile", alpha=alpha / 2.0, **params)
    q_hi_m = LGBMRegressor(objective="quantile", alpha=1.0 - alpha / 2.0, **params)
    q_lo_m.fit(X_tree_tr, y_tr)
    q_hi_m.fit(X_tree_tr, y_tr)
    q_lo = q_lo_m.predict(X_tree_te).astype(np.float64)
    q_hi = q_hi_m.predict(X_tree_te).astype(np.float64)
    # Enforce non-crossing ordering
    lo = np.minimum(q_lo, q_hi)
    hi = np.maximum(q_lo, q_hi)
    return lo, hi


def select_target_transform_inner_cv(
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    seed: int = 42,
    n_jobs: int = 4,
    improve_margin: float = 0.01,
) -> str:
    """Strictly inside-fold target transform selector (Identity vs Signed-Log vs Yeo-Johnson).

    Evaluates fast 3-fold inner CV (average of Ridge + fast LightGBM) strictly on
    original target scale after inverse transform. Only adopts a nonlinear transform
    if it beats identity by >= improve_margin (1.0%) relative RMSE on inner OOF.
    """
    from lightgbm import LGBMRegressor

    kf = KFold(n_splits=3, shuffle=True, random_state=seed)
    splits = list(kf.split(df_tr))

    # Precompute fold-local features once for all 3 candidate transforms
    fold_feats = []
    for itr, iva in splits:
        prep = FoldRegPreprocessor().fit(df_tr.iloc[itr])
        fold_feats.append((
            itr,
            iva,
            prep.transform_std(df_tr.iloc[itr]),
            prep.transform_std(df_tr.iloc[iva]),
            prep.transform_tree(df_tr.iloc[itr]),
            prep.transform_tree(df_tr.iloc[iva]),
        ))

    rmses = {}
    for mode in ("identity", "signed_log", "yeo_johnson"):
        oof = np.zeros(len(y_tr), dtype=np.float64)
        ok = True
        for itr, iva, Xs_tr, Xs_va, Xt_tr, Xt_va in fold_feats:
            tt = TargetTransform(mode).fit(y_tr[itr])
            z_tr = tt.transform(y_tr[itr])
            try:
                p_ridge, _ = exact_loo_ridge_fit_predict(Xs_tr, z_tr, Xs_va)
                lgb = LGBMRegressor(
                    n_estimators=80,
                    num_leaves=15,
                    learning_rate=0.08,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    n_jobs=1,
                    random_state=seed,
                    verbosity=-1,
                )
                lgb.fit(Xt_tr, z_tr)
                p_lgb = lgb.predict(Xt_va).astype(np.float64)
                p_orig = 0.35 * tt.inverse_transform(p_ridge) + 0.65 * tt.inverse_transform(p_lgb)
                if not np.all(np.isfinite(p_orig)):
                    ok = False
                    break
                oof[iva] = p_orig
            except Exception:
                ok = False
                break
        rmses[mode] = float(np.sqrt(np.mean((y_tr - oof) ** 2))) if ok else float("inf")

    id_rmse = rmses["identity"]
    best_mode = "identity"
    best_rmse = id_rmse
    for mode in ("signed_log", "yeo_johnson"):
        if rmses[mode] < best_rmse and rmses[mode] <= id_rmse * (1.0 - improve_margin):
            best_rmse = rmses[mode]
            best_mode = mode
    return best_mode


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute canonical regression metrics: NRMSE (= RMSE / std(y)), RMSE, R^2, MAE, NMAE."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_std = float(np.std(y_true))
    if y_std < 1e-12:
        y_std = 1.0
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(np.abs(err)))
    nrmse = rmse / y_std
    nmae = mae / y_std
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / max(ss_tot, 1e-12))
    return {
        "nrmse": round(nrmse, 6),
        "rmse": round(rmse, 6),
        "r2": round(r2, 6),
        "mae": round(mae, 6),
        "nmae": round(nmae, 6),
    }


def compute_interval_metrics(
    y_true: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = 0.10
) -> Dict[str, float]:
    """Compute empirical coverage, normalized MPIW, and normalized Winkler interval score."""
    y_true = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    y_std = max(float(np.std(y_true)), 1e-12)
    cov = float(np.mean((y_true >= lo) & (y_true <= hi)))
    width = hi - lo
    nmpiw = float(np.mean(width) / y_std)
    winkler = width + (2.0 / alpha) * np.maximum(lo - y_true, 0.0) + (2.0 / alpha) * np.maximum(y_true - hi, 0.0)
    nwinkler = float(np.mean(winkler) / y_std)
    return {
        "coverage": round(cov, 6),
        "nmpiw": round(nmpiw, 6),
        "nwinkler": round(nwinkler, 6),
    }
