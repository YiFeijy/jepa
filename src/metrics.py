"""Dual-endpoint evaluation metrics and paired GRPV3_ cluster bootstrap."""
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr


def rowwise_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Per-row Pearson correlation across 978 genes [N, 978] -> [N]."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    yt_c = yt - yt.mean(axis=1, keepdims=True)
    yp_c = yp - yp.mean(axis=1, keepdims=True)
    num = np.sum(yt_c * yp_c, axis=1)
    den = np.sqrt(np.sum(yt_c ** 2, axis=1) * np.sum(yp_c ** 2, axis=1))
    out = np.zeros(len(yt), dtype=np.float64)
    valid = den > 1e-12
    out[valid] = num[valid] / den[valid]
    return out


def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray, const_tol: float = 1e-6) -> Optional[float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if not (np.isfinite(yt).all() and np.isfinite(yp).all()):
        raise ValueError("Non-finite values in safe_spearman")
    if len(yt) < 4 or np.ptp(yt) <= const_tol or np.std(yt) <= const_tol:
        return None
    if np.ptp(yp) <= const_tol or np.std(yp) <= const_tol:
        return 0.0
    rt = rankdata(yt, method="average")
    rp = rankdata(yp, method="average")
    rt -= rt.mean()
    rp -= rp.mean()
    den = np.sqrt(np.sum(rt * rt) * np.sum(rp * rp))
    if den <= 1e-12:
        return 0.0
    val = float(np.sum(rt * rp) / den)
    return val if np.isfinite(val) else 0.0


def evaluate_e24(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    b_common: np.ndarray,
    is_hiq: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, Optional[float]], Dict[str, np.ndarray]]:
    """
    Evaluate LINCS 24 h 978D perturbation predictions:
      - e24_pcc: mean row-wise Pearson correlation across 978 genes (higher is better)
      - e24_mse: mean squared error across 978 genes (lower is better)
      - e24_spec_pcc: mean row-wise Pearson correlation after subtracting training common prior `b_common`
                      from BOTH ground truth and prediction (measures true cell/drug specificity beyond common prior)
      - e24_hiq_pcc: row-wise PCC on `is_hiq == 1` subset
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    bc = np.asarray(b_common, dtype=np.float64)
    assert yt.shape == yp.shape == bc.shape and np.isfinite(yp).all()

    row_mse = np.mean((yp - yt) ** 2, axis=1)
    row_pcc = rowwise_pearson(yt, yp)
    row_spec_pcc = rowwise_pearson(yt - bc, yp - bc)

    hiq_pcc = None
    n_hiq = 0
    if is_hiq is not None:
        mask = np.asarray(is_hiq) == 1
        n_hiq = int(mask.sum())
        if n_hiq > 0:
            hiq_pcc = float(np.mean(row_pcc[mask]))

    summary = {
        "e24_pcc": float(np.mean(row_pcc)),
        "e24_mse": float(np.mean(row_mse)),
        "e24_spec_pcc": float(np.mean(row_spec_pcc)),
        "e24_hiq_pcc": hiq_pcc,
        "n_e24": int(len(yt)),
        "n_e24_hiq": n_hiq,
    }
    row_arrays = {
        "row_mse": row_mse.astype(np.float32),
        "row_pcc": row_pcc.astype(np.float32),
        "row_spec_pcc": row_spec_pcc.astype(np.float32),
    }
    return summary, row_arrays


def evaluate_ctrp(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cell_idx: np.ndarray,
    inchikey: np.ndarray,
    log_dose: np.ndarray,
) -> Tuple[Dict[str, Optional[float]], Dict[str, np.ndarray]]:
    """
    Evaluate CTRP 72 h ATP relative viability (`pv`):
      - ctrp_mae: overall MAE in native `pv` unit (lower is better)
      - ctrp_rmse: overall RMSE in native `pv` unit
      - ctrp_strong_mae: MAE on strong-inhibition observations (`true pv <= 0.5`)
      - ctrp_cell_spearman: median/mean Spearman across cells within fixed `(drug, dose_bin)` groups (>= 5 cells)
      - ctrp_drug_spearman: mean within-cell Spearman across drug curve means (>= 5 drugs per cell)
    """
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    assert yt.shape == yp.shape and np.isfinite(yp).all()

    abs_err = np.abs(yp - yt)
    sq_err = (yp - yt) ** 2
    strong_mask = yt <= 0.5
    n_strong = int(strong_mask.sum())
    strong_mae = float(np.mean(abs_err[strong_mask])) if n_strong > 0 else None

    # Fast exact flat numpy aggregation instead of thousands of nested pandas groupbys
    c_int = np.asarray(cell_idx, dtype=np.int64)
    _, d_int = np.unique(np.asarray(inchikey), return_inverse=True)
    d_int = d_int.astype(np.int64)
    _, b_int = np.unique(np.round(np.asarray(log_dose, dtype=np.float64), 2), return_inverse=True)
    b_int = b_int.astype(np.int64)

    n_b = int(b_int.max()) + 1 if len(b_int) else 1
    n_c = int(c_int.max()) + 1 if len(c_int) else 1

    # 1. Fixed (drug, dose_bin) cross-cell sensitivity ranking (>= 5 distinct cells)
    ddc_key = (d_int * n_b + b_int) * n_c + c_int
    u_ddc, inv_ddc = np.unique(ddc_key, return_inverse=True)
    cnt_ddc = np.bincount(inv_ddc, minlength=len(u_ddc)).astype(np.float64)
    yt_ddc = np.bincount(inv_ddc, weights=yt, minlength=len(u_ddc)) / cnt_ddc
    yp_ddc = np.bincount(inv_ddc, weights=yp, minlength=len(u_ddc)) / cnt_ddc

    dd_parent = u_ddc // n_c  # already sorted because u_ddc is sorted!
    _, dd_starts, dd_counts = np.unique(dd_parent, return_index=True, return_counts=True)
    cell_rhos = []
    for st, cnt in zip(dd_starts.tolist(), dd_counts.tolist()):
        if cnt >= 5:
            r = safe_spearman(yt_ddc[st : st + cnt], yp_ddc[st : st + cnt])
            if r is not None:
                cell_rhos.append(r)

    # 2. Within-cell across-drug ranking (>= 5 distinct drugs)
    n_d = int(d_int.max()) + 1 if len(d_int) else 1
    cd_key = c_int * n_d + d_int
    u_cd, inv_cd = np.unique(cd_key, return_inverse=True)
    cnt_cd = np.bincount(inv_cd, minlength=len(u_cd)).astype(np.float64)
    yt_cd = np.bincount(inv_cd, weights=yt, minlength=len(u_cd)) / cnt_cd
    yp_cd = np.bincount(inv_cd, weights=yp, minlength=len(u_cd)) / cnt_cd

    c_parent = u_cd // n_d  # already sorted!
    _, c_starts, c_counts = np.unique(c_parent, return_index=True, return_counts=True)
    drug_rhos = []
    for st, cnt in zip(c_starts.tolist(), c_counts.tolist()):
        if cnt >= 5:
            r = safe_spearman(yt_cd[st : st + cnt], yp_cd[st : st + cnt])
            if r is not None:
                drug_rhos.append(r)

    summary = {
        "ctrp_mae": float(np.mean(abs_err)),
        "ctrp_rmse": float(np.sqrt(np.mean(sq_err))),
        "ctrp_strong_mae": strong_mae,
        "ctrp_cell_spearman": float(np.mean(cell_rhos)) if cell_rhos else None,
        "ctrp_drug_spearman": float(np.mean(drug_rhos)) if drug_rhos else None,
        "n_ctrp": int(len(yt)),
        "n_ctrp_strong": n_strong,
        "n_ctrp_cell_rank_groups": int(len(cell_rhos)),
        "n_ctrp_drug_rank_cells": int(len(drug_rhos)),
    }
    row_arrays = {
        "abs_err": abs_err.astype(np.float32),
        "sq_err": sq_err.astype(np.float32),
    }
    return summary, row_arrays


def paired_group_bootstrap_diff(
    groups: np.ndarray,
    val_a: np.ndarray,
    val_b: np.ndarray,
    n_boot: int = 3000,
    seed: int = 20261216,
) -> Dict[str, Optional[float]]:
    """Paired cluster bootstrap of mean(val_a) - mean(val_b) resampling unique GRPV3_ chemical groups."""
    g = np.asarray(groups)
    a = np.asarray(val_a, dtype=np.float64).ravel()
    b = np.asarray(val_b, dtype=np.float64).ravel()
    assert len(g) == len(a) == len(b) and np.isfinite(a).all() and np.isfinite(b).all()

    uniq_g, inv = np.unique(g, return_inverse=True)
    n_g = len(uniq_g)
    if n_g < 3:
        return {"mean_diff": None, "ci95_lo": None, "ci95_hi": None, "n_groups": int(n_g)}

    cnt_g = np.bincount(inv, minlength=n_g).astype(np.float64)
    sa_g = np.bincount(inv, weights=a, minlength=n_g)
    sb_g = np.bincount(inv, weights=b, minlength=n_g)

    point_diff = float(np.sum(sa_g) / np.sum(cnt_g) - np.sum(sb_g) / np.sum(cnt_g))
    rng = np.random.default_rng(int(seed))
    diff_boot = np.empty(int(n_boot), dtype=np.float64)
    chunk = 500
    for start in range(0, int(n_boot), chunk):
        end = min(start + chunk, int(n_boot))
        idx = rng.integers(0, n_g, size=(end - start, n_g))
        c_sum = cnt_g[idx].sum(axis=1)
        diff_boot[start:end] = (sa_g[idx].sum(axis=1) - sb_g[idx].sum(axis=1)) / c_sum

    lo, hi = np.quantile(diff_boot, [0.025, 0.975])
    return {
        "mean_diff": point_diff,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "n_groups": int(n_g),
    }
