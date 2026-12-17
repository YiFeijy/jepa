"""Zero-leakage hierarchical empirical response priors, coverage metadata, and CCLE background alignment.

Strict Zero-Leakage Contract:
  1. Only `Train` rows of the fold enter the empirical prior bank (NEVER `Val` or any `Test` subset).
  2. For any query row `(cell c, drug d, group g, log_dose z)` (including when the query row itself is in `Train`):
     - Cross-cell drug priors (`dB_cond`, `dB_drug`) strictly exclude ALL rows of cell `c` (`c' != c`),
       so serial dilutions on the same `(c, d)` curve NEVER leak into `dB_cond` or `dB_drug`.
     - Same-cell historical prior (`dB_cell`) strictly excludes ALL rows of chemical group `g` (`g' != g`),
       so other doses/salts/stereoisomers of group `g` on cell `c` NEVER leak into `dB_cell`.
  3. Each distinct donor cell `c' != c` contributes at most ONE closest-dose observation to `dB_cond`
     within `PRIOR_MAX_DOSE_RATIO` (2.2x), weighted by Gaussian log-dose proximity kernel (`sigma = log10(1.5)`).
  4. Dynamic CCLE alignment features (`ccle_cos_cond`, `ccle_cos_drug`, `ccle_dist_global`) are computed
     from the active cell representation table (`true CCLE`, `zeros`, `random978`, or `permuted CCLE`),
     preventing any hidden CCLE leakage during counterfactual cell-feature ablations.
"""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .config import OUT_DIR, PRIOR_KERNEL_SIGMA_RATIO, PRIOR_MAX_DOSE_RATIO
from .data_splits import EndpointTable

MAX_LOG_DZ = float(np.log10(PRIOR_MAX_DOSE_RATIO))
KERNEL_SIGMA = float(np.log10(PRIOR_KERNEL_SIGMA_RATIO))
META_DIM = 12


@dataclass
class EndpointPriors:
    """Precomputed zero-leakage priors and donor weights for all N rows of one endpoint in one fold."""
    mu0: np.ndarray               # [D] float32 global training mean
    scale: float                  # scalar training RMS target scale sqrt(mean_d Var(y_train[:, d]))
    dB_cond: np.ndarray           # [N, D] float32 (B_cond - mu0), 0 where n_cond == 0
    dB_drug: np.ndarray           # [N, D] float32 (B_drug - mu0), 0 where n_drug == 0
    dB_cell: np.ndarray           # [N, D] float32 (B_cell - mu0), 0 where n_cell == 0
    B_raw: np.ndarray             # [N, D] float32 hierarchical fallback prior (M2a & M3 baseline)
    B_eb: np.ndarray              # [N, D] float32 Empirical-Bayes shrunk prior fitted strictly on Train LOO (M2b)
    eb_params: Dict[str, float]   # Fitted Train-LOO shrinkage hyperparameters for audit transparency
    base_meta: np.ndarray         # [N, 12] float32 metadata (slots 5, 8, 11 filled dynamically from active cell table)
    cond_donor_weights: np.ndarray  # [N, N_cells] float32 normalized donor cell weights for cond prior (row sum 1 or 0)
    drug_donor_weights: np.ndarray  # [N, N_cells] float32 normalized donor cell weights for drug prior (row sum 1 or 0)


def build_endpoint_priors(
    tb: EndpointTable,
    train_idx: np.ndarray,
    n_total_cells: int,
) -> EndpointPriors:
    """Build strictly leak-free hierarchical priors for all N rows of `tb` using `train_idx` only."""
    n_rows, dim = tb.y.shape
    tr_y = tb.y[train_idx].astype(np.float64)
    mu0_f64 = tr_y.mean(axis=0)
    mu0 = mu0_f64.astype(np.float32)
    scale = float(np.sqrt(np.mean(np.var(tr_y, axis=0))))
    assert scale > 1e-6 and np.isfinite(scale)

    tr_c = tb.cell_idx[train_idx]
    tr_d = tb.drug_idx[train_idx]
    tr_g = tb.group_idx[train_idx]
    tr_z = tb.log_dose[train_idx].astype(np.float64)
    tr_dy = tr_y - mu0_f64[None, :]  # [N_tr, D] centered deviations

    dB_cond = np.zeros((n_rows, dim), dtype=np.float32)
    dB_drug = np.zeros((n_rows, dim), dtype=np.float32)
    dB_cell = np.zeros((n_rows, dim), dtype=np.float32)

    n_cond_eff = np.zeros(n_rows, dtype=np.float32)
    n_cond_cnt = np.zeros(n_rows, dtype=np.int32)
    mean_dz_cond = np.zeros(n_rows, dtype=np.float32)
    disp_cond = np.zeros(n_rows, dtype=np.float32)
    n_drug_cnt = np.zeros(n_rows, dtype=np.int32)
    n_cell_cnt = np.zeros(n_rows, dtype=np.int32)

    cond_donor_w = np.zeros((n_rows, n_total_cells), dtype=np.float32)
    drug_donor_w = np.zeros((n_rows, n_total_cells), dtype=np.float32)

    # ------------------------------------------------------------------
    # 1. Same-cell pan-drug historical prior `dB_cell` (strictly g' != g)
    # ------------------------------------------------------------------
    # First average within each distinct (cell, group) in Train so multi-dose curves don't over-weight one drug
    n_groups_max = int(tb.group_idx.max()) + 1
    cg_keys = tr_c.astype(np.int64) * n_groups_max + tr_g.astype(np.int64)
    uniq_cg, inv_cg = np.unique(cg_keys, return_inverse=True)
    cg_cnts = np.bincount(inv_cg, minlength=len(uniq_cg)).astype(np.float64)
    cg_sums = np.zeros((len(uniq_cg), dim), dtype=np.float64)
    np.add.at(cg_sums, inv_cg, tr_dy)
    cg_means = cg_sums / cg_cnts[:, None]  # [N_cg, D], one vector per distinct (train_cell, train_group)

    cg_c = (uniq_cg // n_groups_max).astype(np.int64)
    cell_grp_cnt = np.bincount(cg_c, minlength=n_total_cells).astype(np.int32)
    cell_grp_sum = np.zeros((n_total_cells, dim), dtype=np.float64)
    np.add.at(cell_grp_sum, cg_c, cg_means)

    # Map (cell, group) -> index in uniq_cg for fast O(1) group-exclusion lookup
    cg_lookup = dict(zip(uniq_cg.tolist(), range(len(uniq_cg))))

    all_c = tb.cell_idx
    all_g = tb.group_idx
    all_cg = all_c.astype(np.int64) * n_groups_max + all_g.astype(np.int64)
    for c in range(n_total_cells):
        tot_n = int(cell_grp_cnt[c])
        if tot_n == 0:
            continue
        rows_c = np.flatnonzero(all_c == c)
        if len(rows_c) == 0:
            continue
        tot_s = cell_grp_sum[c]  # [D]
        # Check which rows of cell `c` belong to a group `g` present in Train for cell `c`
        cgs = all_cg[rows_c]
        hit_idx = np.array([cg_lookup.get(int(k), -1) for k in cgs], dtype=np.int64)
        no_hit = hit_idx < 0
        if np.any(no_hit):
            r_nh = rows_c[no_hit]
            n_cell_cnt[r_nh] = tot_n
            dB_cell[r_nh] = (tot_s / tot_n).astype(np.float32)
        has_hit = ~no_hit
        if np.any(has_hit) and tot_n > 1:
            r_h = rows_c[has_hit]
            h_i = hit_idx[has_hit]
            n_cell_cnt[r_h] = tot_n - 1
            dB_cell[r_h] = ((tot_s[None, :] - cg_means[h_i]) / float(tot_n - 1)).astype(np.float32)

    # ------------------------------------------------------------------
    # 2. Cross-cell drug priors `dB_cond` & `dB_drug` (strictly c' != c)
    # ------------------------------------------------------------------
    # Group training rows by drug_idx
    tr_order = np.argsort(tr_d, kind="mergesort")
    tr_d_sorted = tr_d[tr_order]
    uniq_tr_drugs, tr_starts, tr_counts = np.unique(tr_d_sorted, return_index=True, return_counts=True)
    tr_drug_slices = dict(zip(uniq_tr_drugs.tolist(), zip(tr_starts.tolist(), tr_counts.tolist())))

    # Group all query rows by drug_idx
    q_order = np.argsort(tb.drug_idx, kind="mergesort")
    q_d_sorted = tb.drug_idx[q_order]
    uniq_q_drugs, q_starts, q_counts = np.unique(q_d_sorted, return_index=True, return_counts=True)

    inv_two_sigma2 = 1.0 / (2.0 * (KERNEL_SIGMA ** 2))

    for d_id, q_st, q_cnt in zip(uniq_q_drugs.tolist(), q_starts.tolist(), q_counts.tolist()):
        if d_id not in tr_drug_slices:
            continue
        t_st, t_cnt = tr_drug_slices[d_id]
        t_pos = tr_order[t_st : t_st + t_cnt]
        q_rows = q_order[q_st : q_st + q_cnt]

        dc = tr_c[t_pos]         # [M]
        dz_tr = tr_z[t_pos]      # [M]
        dy_tr = tr_dy[t_pos]     # [M, D]

        uniq_donors = np.unique(dc)
        n_donors = len(uniq_donors)
        if n_donors == 0:
            continue

        # Organize per distinct donor cell for this drug
        donor_z_list = []
        donor_y_list = []
        donor_mean_y = np.empty((n_donors, dim), dtype=np.float64)
        for j, cid in enumerate(uniq_donors):
            m = dc == cid
            z_sub = dz_tr[m]
            y_sub = dy_tr[m]
            # Collapse exact duplicate doses on same donor cell if any
            if len(z_sub) > 1:
                uz, uinv = np.unique(np.round(z_sub, 5), return_inverse=True)
                if len(uz) < len(z_sub):
                    ucnt = np.bincount(uinv).astype(np.float64)
                    usum = np.zeros((len(uz), dim), dtype=np.float64)
                    np.add.at(usum, uinv, y_sub)
                    z_sub = uz
                    y_sub = usum / ucnt[:, None]
            donor_z_list.append(z_sub)
            donor_y_list.append(y_sub)
            donor_mean_y[j] = y_sub.mean(axis=0)

        # Query coordinates: [Q]
        qc = tb.cell_idx[q_rows]
        qz = tb.log_dose[q_rows].astype(np.float64)
        n_q = len(q_rows)

        # Build [Q, n_donors] closest-dose distance, kernel weight, and [Q, n_donors, D] matched response
        w_mat = np.zeros((n_q, n_donors), dtype=np.float64)
        dz_mat = np.zeros((n_q, n_donors), dtype=np.float64)
        valid_donor_mat = np.zeros((n_q, n_donors), dtype=np.float64)
        y_matched = np.zeros((n_q, n_donors, dim), dtype=np.float64)

        for j, cid in enumerate(uniq_donors):
            not_self = qc != cid
            if not np.any(not_self):
                continue
            valid_donor_mat[not_self, j] = 1.0
            z_sub = donor_z_list[j]   # [K_j]
            y_sub = donor_y_list[j]   # [K_j, D]
            if len(z_sub) == 1:
                diff = np.abs(qz[not_self] - z_sub[0])
                best_y = np.broadcast_to(y_sub[0], (int(not_self.sum()), dim))
            else:
                diffs = np.abs(qz[not_self, None] - z_sub[None, :])  # [Q_ns, K_j]
                best_k = np.argmin(diffs, axis=1)
                diff = diffs[np.arange(len(best_k)), best_k]
                best_y = y_sub[best_k]

            in_win = diff <= MAX_LOG_DZ + 1e-9
            if np.any(in_win):
                ns_idx = np.flatnonzero(not_self)[in_win]
                d_win = diff[in_win]
                w_mat[ns_idx, j] = np.exp(-(d_win ** 2) * inv_two_sigma2)
                dz_mat[ns_idx, j] = d_win
                y_matched[ns_idx, j, :] = best_y[in_win]

        # Pan-dose cross-cell drug prior (c' != c)
        drug_cnt_q = valid_donor_mat.sum(axis=1)  # [Q]
        has_d = drug_cnt_q > 0
        if np.any(has_d):
            r_hd = q_rows[has_d]
            vd = valid_donor_mat[has_d]  # [Q_hd, n_donors]
            cnt_hd = drug_cnt_q[has_d]
            n_drug_cnt[r_hd] = cnt_hd.astype(np.int32)
            dB_drug[r_hd] = ((vd @ donor_mean_y) / cnt_hd[:, None]).astype(np.float32)
            w_norm_d = (vd / cnt_hd[:, None]).astype(np.float32)
            drug_donor_w[np.ix_(r_hd, uniq_donors)] = w_norm_d

        # Dose-matched cross-cell condition prior (c' != c)
        w_sum = w_mat.sum(axis=1)  # [Q]
        has_c = w_sum > 1e-8
        if np.any(has_c):
            r_hc = q_rows[has_c]
            wm = w_mat[has_c]                       # [Q_hc, n_donors]
            ws = w_sum[has_c]                       # [Q_hc]
            w_norm = wm / ws[:, None]               # [Q_hc, n_donors]
            ym = y_matched[has_c]                   # [Q_hc, n_donors, D]
            mean_c = np.einsum("qd,qdg->qg", w_norm, ym)

            n_cond_eff[r_hc] = ws.astype(np.float32)
            cnt_c = (wm > 0).sum(axis=1)
            n_cond_cnt[r_hc] = cnt_c.astype(np.int32)
            mean_dz_cond[r_hc] = np.sum(w_norm * dz_mat[has_c], axis=1).astype(np.float32)
            dB_cond[r_hc] = mean_c.astype(np.float32)
            cond_donor_w[np.ix_(r_hc, uniq_donors)] = w_norm.astype(np.float32)

            # Inter-donor normalized dispersion when >= 2 donors matched
            multi = cnt_c >= 2
            if np.any(multi):
                diff_sq = np.mean((ym[multi] - mean_c[multi, None, :]) ** 2, axis=2)  # [Q_m, n_donors]
                var_c = np.sum(w_norm[multi] * diff_sq, axis=1)
                disp_cond[r_hc[multi]] = (np.sqrt(np.maximum(var_c, 0.0)) / scale).astype(np.float32)

    # ------------------------------------------------------------------
    # 3. Construct M2a Raw Hierarchical Fallback Prior `B_raw`
    # ------------------------------------------------------------------
    has_cond_b = n_cond_cnt > 0
    has_drug_b = n_drug_cnt > 0
    has_cell_b = n_cell_cnt > 0

    dB_raw = np.zeros((n_rows, dim), dtype=np.float32)
    m_cell_only = (~has_cond_b) & (~has_drug_b) & has_cell_b
    m_drug_only = (~has_cond_b) & has_drug_b
    dB_raw[m_cell_only] = dB_cell[m_cell_only]
    dB_raw[m_drug_only] = dB_drug[m_drug_only]
    dB_raw[has_cond_b] = dB_cond[has_cond_b]
    B_raw = mu0[None, :] + dB_raw

    # ------------------------------------------------------------------
    # 4. Fit M2b Empirical-Bayes Coverage-Shrunk Prior strictly on Train LOO
    # ------------------------------------------------------------------
    B_eb, eb_params = _fit_empirical_bayes_prior_on_train(
        y_train=tr_dy,
        train_idx=train_idx,
        mu0=mu0,
        dB_cond=dB_cond,
        dB_drug=dB_drug,
        dB_cell=dB_cell,
        n_cond_eff=n_cond_eff,
        n_drug_cnt=n_drug_cnt,
        n_cell_cnt=n_cell_cnt,
    )

    # ------------------------------------------------------------------
    # 5. Assemble base 12D coverage/alignment metadata (slots 5, 8, 11 dynamic)
    # ------------------------------------------------------------------
    base_meta = np.zeros((n_rows, META_DIM), dtype=np.float32)
    base_meta[:, 0] = np.log1p(n_cond_eff)
    base_meta[:, 1] = has_cond_b.astype(np.float32)
    base_meta[:, 2] = mean_dz_cond / max(MAX_LOG_DZ, 1e-6)
    base_meta[:, 3] = np.clip(disp_cond, 0.0, 5.0)
    base_meta[:, 4] = (n_cond_cnt >= 2).astype(np.float32)
    # slot 5: ccle_cos_cond (filled per active cell table)
    base_meta[:, 6] = np.log1p(n_drug_cnt.astype(np.float32))
    base_meta[:, 7] = has_drug_b.astype(np.float32)
    # slot 8: ccle_cos_drug (filled per active cell table)
    base_meta[:, 9] = np.log1p(n_cell_cnt.astype(np.float32))
    base_meta[:, 10] = has_cell_b.astype(np.float32)
    # slot 11: ccle_dist_global (filled per active cell table)
    assert np.isfinite(base_meta).all() and np.isfinite(B_raw).all() and np.isfinite(B_eb).all()

    return EndpointPriors(
        mu0=mu0,
        scale=scale,
        dB_cond=dB_cond,
        dB_drug=dB_drug,
        dB_cell=dB_cell,
        B_raw=B_raw,
        B_eb=B_eb,
        eb_params=eb_params,
        base_meta=base_meta,
        cond_donor_weights=cond_donor_w,
        drug_donor_weights=drug_donor_w,
    )


def _fit_empirical_bayes_prior_on_train(
    y_train: np.ndarray,
    train_idx: np.ndarray,
    mu0: np.ndarray,
    dB_cond: np.ndarray,
    dB_drug: np.ndarray,
    dB_cell: np.ndarray,
    n_cond_eff: np.ndarray,
    n_drug_cnt: np.ndarray,
    n_cell_cnt: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Fit hierarchical Empirical-Bayes shrinkage strictly on `Train` LOO residuals (ZERO Val/Test access):
      1. Cell shrinkage:   dB_cell_eb = gamma_cell * [n_cell / (n_cell + k_cell)] * dB_cell
      2. Drug shrinkage:   dB_drug_eb = dB_cell_eb + gamma_drug * [n_drug / (n_drug + k_drug)] * (dB_drug - dB_cell_eb_0)
         (clean additive decomposition: cell baseline + drug effect + dose-specific condition effect!)
    """
    tr = train_idx
    nc_tr = n_cell_cnt[tr].astype(np.float64)
    nd_tr = n_drug_cnt[tr].astype(np.float64)
    nk_tr = n_cond_eff[tr].astype(np.float64)

    bc_tr = dB_cell[tr].astype(np.float64)
    bd_tr = dB_drug[tr].astype(np.float64)
    bk_tr = dB_cond[tr].astype(np.float64)

    def _best_k_gamma(y_res: np.ndarray, b_vec: np.ndarray, n_vec: np.ndarray, k_grid: Sequence[float]) -> Tuple[float, float]:
        best_obj = float("inf")
        best_k, best_g = 1.0, 0.0
        valid = n_vec > 0
        if not np.any(valid):
            return 1.0, 0.0
        yv = y_res[valid]
        bv = b_vec[valid]
        nv = n_vec[valid]
        dot_yb = np.sum(yv * bv, axis=1)
        norm_b2 = np.sum(bv * bv, axis=1)
        for k in k_grid:
            w = nv / (nv + k)
            num = float(np.sum(w * dot_yb))
            denom = float(np.sum((w * w) * norm_b2))
            gamma = float(np.clip(num / denom, 0.0, 1.0)) if denom > 1e-12 else 0.0
            # Equivalent to minimizing ||yv - gamma * w * bv||^2
            obj = (gamma * gamma) * denom - 2.0 * gamma * num
            if obj < best_obj:
                best_obj = obj
                best_k = float(k)
                best_g = gamma
        return best_k, best_g

    grid = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)

    # Stage 1: cell baseline effect (fitted on Train rows to predict y - mu0)
    k_cell, g_cell = _best_k_gamma(y_train, bc_tr, nc_tr, grid)
    est_cell_all = (g_cell * (n_cell_cnt.astype(np.float64) / np.maximum(n_cell_cnt + k_cell, 1e-8)))[:, None] * dB_cell.astype(np.float64)

    # Stage 2: pan-dose drug effect on top of cell baseline
    res1_tr = y_train - est_cell_all[tr]
    diff_drug_all = np.where((n_drug_cnt > 0)[:, None], dB_drug.astype(np.float64) - est_cell_all, 0.0)
    k_drug, g_drug = _best_k_gamma(res1_tr, diff_drug_all[tr], nd_tr, grid)
    est_drug_all = est_cell_all + (g_drug * (n_drug_cnt.astype(np.float64) / np.maximum(n_drug_cnt + k_drug, 1e-8)))[:, None] * diff_drug_all

    # Stage 3: dose-matched condition effect on top of cell + drug baseline
    res2_tr = y_train - est_drug_all[tr]
    diff_cond_all = np.where((n_cond_eff > 0)[:, None], dB_cond.astype(np.float64) - est_drug_all, 0.0)
    k_cond, g_cond = _best_k_gamma(res2_tr, diff_cond_all[tr], nk_tr, grid)
    est_cond_all = est_drug_all + (g_cond * (n_cond_eff.astype(np.float64) / np.maximum(n_cond_eff + k_cond, 1e-8)))[:, None] * diff_cond_all

    B_eb = (mu0.astype(np.float64)[None, :] + est_cond_all).astype(np.float32)
    params = {
        "k_cell": k_cell, "gamma_cell": g_cell,
        "k_drug": k_drug, "gamma_drug": g_drug,
        "k_cond": k_cond, "gamma_cond": g_cond,
    }
    return B_eb, params


def attach_cell_similarity_meta(
    priors: EndpointPriors,
    row_cell_idx: np.ndarray,
    cell_norm_table: np.ndarray,
    train_cells: np.ndarray,
    use_cell_similarity: bool = True,
) -> np.ndarray:
    """
    Return a copy of `[N, 12]` metadata with slots 5 (`ccle_cos_cond`), 8 (`ccle_cos_drug`),
    and 11 (`ccle_dist_global`) computed from `cell_norm_table`.
    When `use_cell_similarity=False` (e.g., `no_cell` or `count_only_gate` ablations),
    slots 5, 8, 11 remain strictly 0.0.
    """
    meta = priors.base_meta.copy()
    if not use_cell_similarity:
        return meta

    x = np.asarray(cell_norm_table, dtype=np.float32)  # [N_cells, 978]
    if np.allclose(x, 0.0):
        return meta

    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x_unit = (x / np.where(norms > 1e-8, norms, 1.0)).astype(np.float64)
    gram = x_unit @ x_unit.T  # [84, 84] pairwise cell cosine Gram matrix

    # Slot 11: normalized L2 distance of each cell from training cell centroid
    centroid = x[train_cells].mean(axis=0, keepdims=True)
    cell_dist = (np.linalg.norm(x - centroid, axis=1) / np.sqrt(float(x.shape[1]))).astype(np.float32)
    meta[:, 11] = cell_dist[row_cell_idx]

    # Exact Gram-matrix evaluation of cosine(x_unit[target], W @ x_unit) without expanding [N, 978]
    def _gram_cosine(w_sub: np.ndarray, target_cells: np.ndarray) -> np.ndarray:
        w64 = w_sub.astype(np.float64)
        ws = w64 @ gram  # [M, 84]
        norm2 = np.sum(ws * w64, axis=1)
        num = ws[np.arange(len(target_cells)), target_cells]
        den = np.sqrt(np.maximum(norm2, 0.0))
        out = np.zeros(len(target_cells), dtype=np.float32)
        ok = den > 1e-8
        out[ok] = (num[ok] / den[ok]).astype(np.float32)
        return out

    # Slot 5: cosine similarity between target cell and weighted centroid of `cond` donor cells
    has_cond = priors.base_meta[:, 1] > 0.5
    if np.any(has_cond):
        meta[has_cond, 5] = _gram_cosine(priors.cond_donor_weights[has_cond], row_cell_idx[has_cond])

    # Slot 8: cosine similarity between target cell and mean `drug` donor cells
    has_drug = priors.base_meta[:, 7] > 0.5
    if np.any(has_drug):
        meta[has_drug, 8] = _gram_cosine(priors.drug_donor_weights[has_drug], row_cell_idx[has_drug])

    return meta


def load_or_build_endpoint_priors(
    tb: EndpointTable,
    train_idx: np.ndarray,
    n_total_cells: int,
    fold: int,
    cache_dir: Optional[Path] = None,
) -> EndpointPriors:
    """Cache fold priors to disk so Step 2 and Step 3 reuse identical precomputed priors in <1s."""
    cdir = cache_dir if cache_dir is not None else (OUT_DIR / "splits" / "prior_cache")
    cdir.mkdir(parents=True, exist_ok=True)
    p_npz = cdir / f"priors_f{fold}_{tb.name}.npz"
    p_json = cdir / f"priors_f{fold}_{tb.name}.json"

    if p_npz.exists() and p_json.exists():
        meta_info = json.loads(p_json.read_text(encoding="utf-8"))
        with np.load(p_npz) as z:
            return EndpointPriors(
                mu0=z["mu0"],
                scale=float(meta_info["scale"]),
                dB_cond=z["dB_cond"],
                dB_drug=z["dB_drug"],
                dB_cell=z["dB_cell"],
                B_raw=z["B_raw"],
                B_eb=z["B_eb"],
                eb_params=meta_info["eb_params"],
                base_meta=z["base_meta"],
                cond_donor_weights=z["cond_donor_weights"],
                drug_donor_weights=z["drug_donor_weights"],
            )

    pr = build_endpoint_priors(tb, train_idx, n_total_cells)
    np.savez(
        p_npz,
        mu0=pr.mu0,
        dB_cond=pr.dB_cond,
        dB_drug=pr.dB_drug,
        dB_cell=pr.dB_cell,
        B_raw=pr.B_raw,
        B_eb=pr.B_eb,
        base_meta=pr.base_meta,
        cond_donor_weights=pr.cond_donor_weights,
        drug_donor_weights=pr.drug_donor_weights,
    )
    p_json.write_text(
        json.dumps({"scale": pr.scale, "eb_params": pr.eb_params}, indent=2),
        encoding="utf-8",
    )
    return pr

