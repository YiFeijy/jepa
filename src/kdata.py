"""Zero-leakage data loading, 5-fold 4-quadrant split generation, and K-dimensional functional vector construction."""
from dataclasses import dataclass
import csv
import hashlib
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd

from .kconfig import (
    CORE_4_MIDS,
    CTRP_CURVE_WEIGHT_CAP,
    EXPECTED_EXACT_COUNTS,
    EXPECTED_SHA256,
    K_FUNC,
    LINCS_CELL_WEIGHT_CAP,
    MVP_DIR,
    N_FOLDS,
    P_ARRAYS_GENE,
    P_BAL4_CTRP,
    P_BAL4_LINCS,
    P_CCLE_RAW,
    P_CHEM_RAW,
    P_CTRP,
    P_DRUG_CAT,
    P_HMS,
    P_LINCS_E,
    P_PRISM19,
    P_SIG,
    QUADRANTS,
    TRAIN_CFG,
)

OLD_SPLITS_DIR = MVP_DIR / "工作四_双终点自适应残差对比实验_20261216/outputs/splits"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _det_hash(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _row_l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    out = (x / safe).astype(np.float32)
    assert np.isfinite(out).all()
    return out


def _load_ccle_streaming(
    ccle_csv_path: Path,
    arrays_gene_path: Path,
    mids: Sequence[str],
) -> Tuple[np.ndarray, Tuple[str, ...]]:
    with np.load(arrays_gene_path, allow_pickle=False) as arr:
        gene_ids = tuple(str(g) for g in arr["gene_id"])
    assert len(gene_ids) == EXPECTED_EXACT_COUNTS["n_genes"]

    target_mids = set(mids)
    target_genes = set(gene_ids)
    found: Dict[str, np.ndarray] = {}
    with open(ccle_csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        entrez_to_col: Dict[str, int] = {}
        for idx, col in enumerate(header):
            if "(" in col and col.endswith(")"):
                entrez = col.split("(")[-1][:-1].strip()
                if entrez in target_genes:
                    if entrez in entrez_to_col:
                        raise ValueError(f"Duplicate Entrez ID {entrez}")
                    entrez_to_col[entrez] = idx
        col_idxs = [entrez_to_col[g] for g in gene_ids]
        assert len(col_idxs) == 978 and len(set(col_idxs)) == 978

        for row in reader:
            if not row:
                continue
            mid = row[0].strip()
            if mid in target_mids:
                if mid in found:
                    raise ValueError(f"Duplicate ModelID {mid} in CCLE CSV")
                found[mid] = np.array([float(row[i]) for i in col_idxs], dtype=np.float32)

    missing = [m for m in mids if m not in found]
    assert not missing, f"Missing ModelIDs in CCLE CSV: {missing}"
    mat = np.stack([found[m] for m in mids], axis=0).astype(np.float32)
    assert mat.shape == (len(mids), 978) and np.isfinite(mat).all()
    return mat, gene_ids


@dataclass
class EndpointTable:
    name: str                    # 'e24' or 'func' (or sub-assay slice)
    source_row: np.ndarray       # [N] int64 row index in upstream parquet/dedup table
    cell_idx: np.ndarray         # [N] int64 in 0..83
    drug_idx: np.ndarray         # [N] int64 in 0..N_drugs-1
    group_idx: np.ndarray        # [N] int64 in 0..N_groups-1
    dose_uM: np.ndarray          # [N] float32 raw uM
    log_dose: np.ndarray         # [N] float32 log10(clip(dose_uM, 1e-6, 1e3))
    y: np.ndarray                # [N, 978] for e24; [N, K_FUNC] for func
    mask: np.ndarray             # [N, D] float32 observation mask (1.0 observed, 0.0 missing)
    assay: np.ndarray            # [N] int8: -1 for e24; 0=CTRP, 1=PRISM, 2=HMS for func
    model_id: np.ndarray         # [N] str
    inchikey: np.ndarray         # [N] str
    split_group_id: np.ndarray   # [N] str (GRPV3_...)
    is_bal4: np.ndarray          # [N] bool
    is_hiq: np.ndarray           # [N] int8


@dataclass
class KFuncDataset:
    e24: EndpointTable
    func: EndpointTable               # K=4 comprehensive functional vector endpoint
    cell_mids: Tuple[str, ...]        # length 84 (identical ordering to v1)
    cell_names: Tuple[str, ...]       # length 84
    cell_in_both: np.ndarray          # [84] bool (47 True)
    cell_fold_id: np.ndarray          # [84] int64: 0..4 for 47 intersection cells, -1 otherwise
    cell_raw_ccle: np.ndarray         # [84, 978] float32
    gene_ids: Tuple[str, ...]         # length 978
    union_inchikeys: np.ndarray       # [18724] str
    union_groups: np.ndarray          # [6020] str
    drug_to_group: np.ndarray         # [18724] int64
    group_fold_id: np.ndarray         # [6020] int64 in 0..4 (inherits 100% of v1 5,795 group folds)
    chem_r2_l2: np.ndarray            # [18724, 2048] float32
    chem_r4_l2: np.ndarray            # [18724, 1024] float32
    chem_dense_raw: np.ndarray        # [18724, 212] float32


@dataclass
class KFuncFoldSplit:
    fold: int
    train_cells: np.ndarray
    heldout_cells: np.ndarray
    train_groups: np.ndarray
    heldout_groups: np.ndarray
    idx_e24: Dict[str, np.ndarray]    # exact match to v1
    idx_func: Dict[str, np.ndarray]   # CTRP slice exact match to v1; PRISM & HMS pair-synchronized
    weights_e24: np.ndarray           # [len(train_e24)] float32
    weights_func: np.ndarray          # [len(train_func)] float32 (per-assay curve-capped mean=1.0)


def _compute_capped_cell_weights(cell_idx: np.ndarray, cap: float = LINCS_CELL_WEIGHT_CAP) -> np.ndarray:
    _, inv, counts = np.unique(cell_idx, return_inverse=True, return_counts=True)
    w_cell = counts.astype(np.float64) ** (-0.5)
    n_total = float(len(cell_idx))
    w_cell = w_cell * n_total / np.sum(w_cell * counts)
    for _ in range(50):
        w_cell = np.minimum(w_cell, cap)
        w_cell = w_cell * n_total / np.sum(w_cell * counts)
    row_w = w_cell[inv].astype(np.float32)
    assert np.isclose(float(row_w.mean()), 1.0, atol=1e-4)
    return row_w


def _compute_capped_curve_weights(
    cell_idx: np.ndarray,
    drug_idx: np.ndarray,
    cap: float = CTRP_CURVE_WEIGHT_CAP,
) -> np.ndarray:
    keys = cell_idx.astype(np.int64) * 1_000_000 + drug_idx.astype(np.int64)
    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    w_curve = 1.0 / counts.astype(np.float64)
    n_total = float(len(cell_idx))
    w_curve = w_curve * n_total / np.sum(w_curve * counts)
    for _ in range(50):
        w_curve = np.minimum(w_curve, cap)
        w_curve = w_curve * n_total / np.sum(w_curve * counts)
    row_w = w_curve[inv].astype(np.float32)
    assert np.isclose(float(row_w.mean()), 1.0, atol=1e-4)
    return row_w


def compute_per_assay_curve_weights(
    cell_idx: np.ndarray,
    drug_idx: np.ndarray,
    assay: np.ndarray,
) -> np.ndarray:
    out = np.empty(len(cell_idx), dtype=np.float32)
    for a in (0, 1, 2):
        m = assay == a
        if np.any(m):
            out[m] = _compute_capped_curve_weights(cell_idx[m], drug_idx[m])
    return out


def load_kfunc_dataset(verify_hashes: bool = True) -> KFuncDataset:
    """
    Load Endpoint 0 (LINCS 24h, 978D) + Endpoint 1 (K=4 Comprehensive Functional Vector:
    [CTRP 72h pv, PRISM 120h lfc, HMS 72h r72, HMS 72h g_rel]) across the 84 union cells.
    """
    if verify_hashes:
        paths = {
            "sig_df": P_SIG,
            "ctrp_df": P_CTRP,
            "prism19_df": P_PRISM19,
            "hms_df": P_HMS,
            "lincs_E_npy": P_LINCS_E,
            "drug_catalog": P_DRUG_CAT,
            "chem_raw_npy": P_CHEM_RAW,
            "arrays_gene": P_ARRAYS_GENE,
            "ccle_raw_csv": P_CCLE_RAW,
        }
        for k, p in paths.items():
            actual = sha256_file(p)
            if actual != EXPECTED_SHA256[k]:
                raise ValueError(f"SHA256 mismatch for {k} ({p}): {actual} != {EXPECTED_SHA256[k]}")

    sig_all = pd.read_parquet(
        P_SIG,
        columns=["ModelID", "cell_iname", "inchikey", "split_group_id", "time_h", "dose_uM", "sig_id", "is_hiq"],
    )
    e_mmap = np.load(P_LINCS_E, mmap_mode="r")
    assert e_mmap.shape == (len(sig_all), 978) and np.array_equal(sig_all.index.values, np.arange(len(sig_all)))

    sig24 = sig_all[sig_all["time_h"] == 24].copy()
    e24_src_rows = sig24.index.to_numpy(dtype=np.int64)
    sig24.reset_index(drop=True, inplace=True)

    ctrp = pd.read_parquet(
        P_CTRP,
        columns=["ModelID", "inchikey", "split_group_id", "dose_uM", "pv"],
    )
    ctrp_src_rows = np.arange(len(ctrp), dtype=np.int64)

    e24_cells = set(sig24["ModelID"].unique())
    ctrp_cells = set(ctrp["ModelID"].unique())
    inter_cells = e24_cells & ctrp_cells
    union_cells_set = e24_cells | ctrp_cells
    assert len(e24_cells) == EXPECTED_EXACT_COUNTS["lincs24_cells"]
    assert len(ctrp_cells) == EXPECTED_EXACT_COUNTS["ctrp72_cells"]
    assert len(inter_cells) == EXPECTED_EXACT_COUNTS["intersection_cells"]
    assert len(union_cells_set) == EXPECTED_EXACT_COUNTS["union_cells"]

    other_mids = tuple(sorted(union_cells_set - set(CORE_4_MIDS)))
    cell_mids = CORE_4_MIDS + other_mids
    mid_to_idx = {m: i for i, m in enumerate(cell_mids)}
    iname_map = dict(zip(sig_all["ModelID"], sig_all["cell_iname"]))
    cell_names = tuple(iname_map.get(m, m) for m in cell_mids)
    cell_in_both = np.array([m in inter_cells for m in cell_mids], dtype=bool)

    # Load and deduplicate PRISM 19Q4 (120h lfc) and HMS LINCS (72h r72 & g_rel) within the 84 union cells
    prism_raw = pd.read_parquet(
        P_PRISM19,
        columns=["ModelID", "inchikey", "split_group_id", "dose", "lfc"],
    )
    prism_sub = prism_raw[prism_raw["ModelID"].isin(union_cells_set)].copy()
    prism_sub["r5"] = prism_sub["dose"].round(5)
    prism = prism_sub.groupby(["ModelID", "inchikey", "split_group_id", "r5"], as_index=False).agg(
        dose_uM=("dose", "mean"),
        lfc=("lfc", "mean"),
    )
    prism_src_rows = np.arange(len(prism), dtype=np.int64)

    hms_raw = pd.read_parquet(
        P_HMS,
        columns=["ModelID", "inchikey", "split_group_id", "dose_uM", "relative_cell_count", "relative_net_growth"],
    )
    hms_sub = hms_raw[hms_raw["ModelID"].isin(union_cells_set)].copy()
    hms_sub["r5"] = hms_sub["dose_uM"].round(5)
    hms = hms_sub.groupby(["ModelID", "inchikey", "split_group_id", "r5"], as_index=False).agg(
        dose_uM=("dose_uM", "mean"),
        r72=("relative_cell_count", "mean"),
        g_rel=("relative_net_growth", "mean"),
    )
    hms_src_rows = np.arange(len(hms), dtype=np.int64)

    assert len(sig24) == EXPECTED_EXACT_COUNTS["lincs24_rows"]
    assert len(ctrp) == EXPECTED_EXACT_COUNTS["ctrp72_rows"]
    assert len(prism) == EXPECTED_EXACT_COUNTS["prism120_rows"]
    assert len(hms) == EXPECTED_EXACT_COUNTS["hms72_rows"]

    # Cross-source chemical identity verification across all 4 tables
    chem_pairs = pd.concat([
        sig24[["inchikey", "split_group_id"]].drop_duplicates(),
        ctrp[["inchikey", "split_group_id"]].drop_duplicates(),
        prism[["inchikey", "split_group_id"]].drop_duplicates(),
        hms[["inchikey", "split_group_id"]].drop_duplicates(),
    ]).drop_duplicates()
    if chem_pairs["inchikey"].duplicated().any():
        raise ValueError("Inconsistent inchikey -> split_group_id mapping across modalities!")
    if not chem_pairs["split_group_id"].str.startswith("GRPV3_").all():
        raise ValueError("Non-GRPV3 split_group_id detected!")
    if chem_pairs.groupby(chem_pairs["inchikey"].str[:14])["split_group_id"].nunique().max() != 1:
        raise ValueError("InChIKey14 maps to multiple split_group_ids!")

    union_inchikeys = np.array(sorted(chem_pairs["inchikey"].unique()), dtype=str)
    union_groups = np.array(sorted(chem_pairs["split_group_id"].unique()), dtype=str)
    ik_to_group_str = dict(zip(chem_pairs["inchikey"], chem_pairs["split_group_id"]))
    group_to_idx = {g: i for i, g in enumerate(union_groups)}
    drug_to_group = np.array([group_to_idx[ik_to_group_str[ik]] for ik in union_inchikeys], dtype=np.int64)

    # Recover exact cell_fold_id and group_fold_id for all 5,795 v1 groups from frozen reference splits
    cell_fold_id = np.full(len(cell_mids), -1, dtype=np.int64)
    group_fold_id = np.full(len(union_groups), -1, dtype=np.int64)
    for f in range(N_FOLDS):
        with np.load(OLD_SPLITS_DIR / f"fold{f}.npz") as zf:
            ho_cells = np.setdiff1d(np.arange(len(cell_mids)), zf["train_cells"])
            cell_fold_id[ho_cells] = f
            g_e = set(sig24["split_group_id"].iloc[np.concatenate([zf["e24_unseen_drug"], zf["e24_both_unseen"]])])
            g_c = set(ctrp["split_group_id"].iloc[np.concatenate([zf["ctrp_unseen_drug"], zf["ctrp_both_unseen"]])])
            for g in (g_e | g_c):
                gi = group_to_idx[g]
                assert group_fold_id[gi] in (-1, f)
                group_fold_id[gi] = f

    assert int((group_fold_id >= 0).sum()) == 5795
    assert int((cell_fold_id >= 0).sum()) == 47

    # Assign the 225 new PRISM/HMS-only GRPV3_ groups via deterministic serpentine stratification
    new_groups = [g for g in union_groups if group_fold_id[group_to_idx[g]] < 0]
    g_p = prism["split_group_id"].value_counts().to_dict()
    g_h = hms["split_group_id"].value_counts().to_dict()
    new_recs = []
    for g in new_groups:
        np_cnt = int(g_p.get(g, 0))
        nh_cnt = int(g_h.get(g, 0))
        bucket = (1 if np_cnt > 0 else 0) * 2 + (1 if nh_cnt > 0 else 0)
        new_recs.append((bucket, -(np_cnt + nh_cnt), _det_hash(f"kfunc_new_group:{g}"), g))
    new_recs.sort()
    for rank, (*_, g) in enumerate(new_recs):
        block, pos = divmod(rank, N_FOLDS)
        f = pos if (block % 2 == 0) else (N_FOLDS - 1 - pos)
        group_fold_id[group_to_idx[g]] = int(f)
    assert (group_fold_id >= 0).all()

    # Load 3-view CleanChem features for all 18,724 drugs
    cat = pd.read_parquet(P_DRUG_CAT, columns=["inchikey"])
    cat_idx = pd.Index(cat["inchikey"]).get_indexer(union_inchikeys)
    if cat_idx.min() < 0:
        raise ValueError("Missing drug in drug_catalog.parquet!")
    chem_raw = np.load(P_CHEM_RAW, mmap_mode="r")[cat_idx].astype(np.float32)
    assert chem_raw.shape == (len(union_inchikeys), 3284) and np.isfinite(chem_raw).all()

    ccle_mat, gene_ids = _load_ccle_streaming(P_CCLE_RAW, P_ARRAYS_GENE, cell_mids)

    bal4_e24_mask = np.zeros(len(sig24), dtype=bool)
    bal4_ctrp_mask = np.zeros(len(ctrp), dtype=bool)
    if P_BAL4_LINCS.exists() and P_BAL4_CTRP.exists():
        b_e = pd.read_csv(P_BAL4_LINCS, usecols=["source_row"])
        b_c = pd.read_csv(P_BAL4_CTRP, usecols=["source_row"])
        e24_pos = pd.Index(e24_src_rows).get_indexer(b_e["source_row"].to_numpy(dtype=np.int64))
        assert e24_pos.min() >= 0
        bal4_e24_mask[e24_pos] = True
        bal4_ctrp_mask[b_c["source_row"].to_numpy(dtype=np.int64)] = True

    d_min = float(TRAIN_CFG["dose_clip_min"])
    d_max = float(TRAIN_CFG["dose_clip_max"])
    drug_index = pd.Index(union_inchikeys)

    # Endpoint 0: LINCS 24h (978D)
    e_c_idx = sig24["ModelID"].map(mid_to_idx).to_numpy(dtype=np.int64)
    e_d_idx = drug_index.get_indexer(sig24["inchikey"]).astype(np.int64)
    e_g_idx = drug_to_group[e_d_idx]
    e_dose = sig24["dose_uM"].to_numpy(dtype=np.float32)
    e_ld = np.log10(np.clip(e_dose, d_min, d_max)).astype(np.float32)
    y_e24 = e_mmap[e24_src_rows].astype(np.float32)
    tb_e24 = EndpointTable(
        name="e24",
        source_row=e24_src_rows,
        cell_idx=e_c_idx,
        drug_idx=e_d_idx,
        group_idx=e_g_idx,
        dose_uM=e_dose,
        log_dose=e_ld,
        y=y_e24,
        mask=np.ones_like(y_e24, dtype=np.float32),
        assay=np.full(len(sig24), -1, dtype=np.int8),
        model_id=sig24["ModelID"].to_numpy(dtype=str),
        inchikey=sig24["inchikey"].to_numpy(dtype=str),
        split_group_id=sig24["split_group_id"].to_numpy(dtype=str),
        is_bal4=bal4_e24_mask,
        is_hiq=sig24["is_hiq"].to_numpy(dtype=np.int8),
    )

    # Endpoint 1: K=4 Comprehensive Functional Vector [ctrp_pv72, prism_lfc120, hms_r72, hms_g_rel]
    n_c, n_p, n_h = len(ctrp), len(prism), len(hms)
    n_f = n_c + n_p + n_h
    assert n_f == EXPECTED_EXACT_COUNTS["func_total_rows"]

    f_df = pd.concat([
        ctrp[["ModelID", "inchikey", "split_group_id", "dose_uM"]],
        prism[["ModelID", "inchikey", "split_group_id", "dose_uM"]],
        hms[["ModelID", "inchikey", "split_group_id", "dose_uM"]],
    ], ignore_index=True)

    f_src_rows = np.concatenate([ctrp_src_rows, prism_src_rows, hms_src_rows])
    f_assay = np.concatenate([
        np.zeros(n_c, dtype=np.int8),
        np.ones(n_p, dtype=np.int8),
        np.full(n_h, 2, dtype=np.int8),
    ])
    y_func = np.zeros((n_f, K_FUNC), dtype=np.float32)
    m_func = np.zeros((n_f, K_FUNC), dtype=np.float32)

    y_func[:n_c, 0] = ctrp["pv"].to_numpy(dtype=np.float32)
    m_func[:n_c, 0] = 1.0

    y_func[n_c : n_c + n_p, 1] = prism["lfc"].to_numpy(dtype=np.float32)
    m_func[n_c : n_c + n_p, 1] = 1.0

    y_func[n_c + n_p :, 2] = hms["r72"].to_numpy(dtype=np.float32)
    y_func[n_c + n_p :, 3] = hms["g_rel"].to_numpy(dtype=np.float32)
    m_func[n_c + n_p :, 2:4] = 1.0

    assert np.isfinite(y_func).all() and np.isfinite(m_func).all()

    f_c_idx = f_df["ModelID"].map(mid_to_idx).to_numpy(dtype=np.int64)
    f_d_idx = drug_index.get_indexer(f_df["inchikey"]).astype(np.int64)
    f_g_idx = drug_to_group[f_d_idx]
    f_dose = f_df["dose_uM"].to_numpy(dtype=np.float32)
    assert (f_dose > 0).all() and f_c_idx.min() >= 0 and f_d_idx.min() >= 0
    f_ld = np.log10(np.clip(f_dose, d_min, d_max)).astype(np.float32)

    bal4_func_mask = np.zeros(n_f, dtype=bool)
    bal4_func_mask[:n_c] = bal4_ctrp_mask

    tb_func = EndpointTable(
        name="func",
        source_row=f_src_rows,
        cell_idx=f_c_idx,
        drug_idx=f_d_idx,
        group_idx=f_g_idx,
        dose_uM=f_dose,
        log_dose=f_ld,
        y=y_func,
        mask=m_func,
        assay=f_assay,
        model_id=f_df["ModelID"].to_numpy(dtype=str),
        inchikey=f_df["inchikey"].to_numpy(dtype=str),
        split_group_id=f_df["split_group_id"].to_numpy(dtype=str),
        is_bal4=bal4_func_mask,
        is_hiq=np.ones(n_f, dtype=np.int8),
    )

    return KFuncDataset(
        e24=tb_e24,
        func=tb_func,
        cell_mids=cell_mids,
        cell_names=cell_names,
        cell_in_both=cell_in_both,
        cell_fold_id=cell_fold_id,
        cell_raw_ccle=ccle_mat,
        gene_ids=gene_ids,
        union_inchikeys=union_inchikeys,
        union_groups=union_groups,
        drug_to_group=drug_to_group,
        group_fold_id=group_fold_id,
        chem_r2_l2=_row_l2_normalize(chem_raw[:, :2048]),
        chem_r4_l2=_row_l2_normalize(chem_raw[:, 2048:3072]),
        chem_dense_raw=chem_raw[:, 3072:].copy(),
    )


def build_kfunc_fold_split(ds: KFuncDataset, fold: int) -> KFuncFoldSplit:
    """
    Build synchronized 6-way fold partition across Endpoint 0 (`e24`) and Endpoint 1 (`func`, K=4):
      1. Preserves 100% identical row splits on `e24` and `ctrp` (`func.assay == 0`) vs frozen `OLD_SPLITS_DIR/fold{f}.npz`.
      2. Synchronizes `(cell_idx, group_idx)` pairs across all 4 tables (`e24`, `ctrp`, `prism`, `hms`) so NO pair
         in `Train` of any endpoint/sub-assay ever leaks into `Val` or `Test_UnseenPair` of another.
    """
    assert 0 <= fold < N_FOLDS
    held_c_mask = ds.cell_fold_id == fold
    held_g_mask = ds.group_fold_id == fold

    heldout_cells = np.flatnonzero(held_c_mask)
    train_cells = np.flatnonzero(~held_c_mask)
    heldout_groups = np.flatnonzero(held_g_mask)
    train_groups = np.flatnonzero(~held_g_mask)

    n_groups = len(ds.union_groups)
    e_pk = ds.e24.cell_idx * n_groups + ds.e24.group_idx
    f_pk = ds.func.cell_idx * n_groups + ds.func.group_idx
    n_c = EXPECTED_EXACT_COUNTS["ctrp72_rows"]

    with np.load(OLD_SPLITS_DIR / f"fold{fold}.npz") as zf:
        assert np.array_equal(train_cells, zf["train_cells"])
        val_pk = set(e_pk[zf["e24_val"]].tolist()) | set(f_pk[zf["ctrp_val"]].tolist())
        up_pk = set(e_pk[zf["e24_unseen_pair"]].tolist()) | set(f_pk[zf["ctrp_unseen_pair"]].tolist())
        tr_pk = set(e_pk[zf["e24_train"]].tolist()) | set(f_pk[zf["ctrp_train"]].tolist())
        assert val_pk.isdisjoint(up_pk) and val_pk.isdisjoint(tr_pk) and up_pk.isdisjoint(tr_pk)

        f_pool = (~held_c_mask[ds.func.cell_idx]) & (~held_g_mask[ds.func.group_idx])
        existing_pk = val_pk | up_pk | tr_pk
        extra_pk = sorted(set(f_pk[f_pool].tolist()) - existing_pk)

        for pk in extra_pk:
            c_i, g_i = divmod(int(pk), n_groups)
            h_int = int(_det_hash(f"pair_split_f{fold}:{ds.cell_mids[c_i]}:{ds.union_groups[g_i]}")[:12], 16)
            b20 = h_int % 20
            if b20 in (0, 1):
                val_pk.add(pk)
            elif b20 in (2, 3):
                up_pk.add(pk)
            else:
                tr_pk.add(pk)

        assert val_pk.isdisjoint(up_pk) and val_pk.isdisjoint(tr_pk) and up_pk.isdisjoint(tr_pk)
        val_arr = np.array(sorted(val_pk), dtype=np.int64)
        up_arr = np.array(sorted(up_pk), dtype=np.int64)

        def _partition(tb: EndpointTable, pk_arr: np.ndarray) -> Dict[str, np.ndarray]:
            hc = held_c_mask[tb.cell_idx]
            hg = held_g_mask[tb.group_idx]
            in_pool = (~hc) & (~hg)
            is_val = in_pool & np.isin(pk_arr, val_arr)
            is_up = in_pool & np.isin(pk_arr, up_arr)
            is_tr = in_pool & (~is_val) & (~is_up)
            return {
                "train": np.flatnonzero(is_tr),
                "val": np.flatnonzero(is_val),
                "unseen_pair": np.flatnonzero(is_up),
                "unseen_cell": np.flatnonzero(hc & (~hg)),
                "unseen_drug": np.flatnonzero((~hc) & hg),
                "both_unseen": np.flatnonzero(hc & hg),
            }

        idx_e24 = _partition(ds.e24, e_pk)
        idx_func = _partition(ds.func, f_pk)

        for k in ("train", "val") + QUADRANTS:
            assert np.array_equal(idx_e24[k], zf[f"e24_{k}"]), f"e24 {k} mismatch on fold {fold}"
            ctrp_sub = idx_func[k][idx_func[k] < n_c]
            assert np.array_equal(ctrp_sub, zf[f"ctrp_{k}"]), f"ctrp {k} mismatch on fold {fold}"

        w_e24 = _compute_capped_cell_weights(ds.e24.cell_idx[idx_e24["train"]])
        np.testing.assert_allclose(w_e24, zf["weights_e24"])

    tr_f = idx_func["train"]
    w_func = compute_per_assay_curve_weights(
        ds.func.cell_idx[tr_f],
        ds.func.drug_idx[tr_f],
        ds.func.assay[tr_f],
    )

    sp = KFuncFoldSplit(
        fold=fold,
        train_cells=train_cells,
        heldout_cells=heldout_cells,
        train_groups=train_groups,
        heldout_groups=heldout_groups,
        idx_e24=idx_e24,
        idx_func=idx_func,
        weights_e24=w_e24,
        weights_func=w_func,
    )
    verify_kfunc_fold_contracts(ds, sp)
    return sp


def verify_kfunc_fold_contracts(ds: KFuncDataset, sp: KFuncFoldSplit) -> Dict[str, int]:
    all_parts = ("train", "val") + QUADRANTS
    n_groups = len(ds.union_groups)
    stats = {}
    train_pairs_union = set()
    hold_pairs_union = set()

    for name, tb, idx_map in [("e24", ds.e24, sp.idx_e24), ("func", ds.func, sp.idx_func)]:
        concat = np.concatenate([idx_map[k] for k in all_parts])
        assert len(concat) == len(tb.cell_idx)
        assert len(np.unique(concat)) == len(tb.cell_idx)
        for k in all_parts:
            assert len(idx_map[k]) > 0
            stats[f"{name}_{k}_rows"] = int(len(idx_map[k]))

        tr, va, up, uc, ud, bu = [idx_map[k] for k in all_parts]
        tr_cells = set(tb.cell_idx[tr].tolist())
        tr_groups = set(tb.group_idx[tr].tolist())

        for tag, sub in [("unseen_cell", uc), ("both_unseen", bu)]:
            sub_cells = set(tb.cell_idx[sub].tolist())
            assert sub_cells.isdisjoint(tr_cells)
            assert sub_cells.isdisjoint(set(tb.cell_idx[va].tolist()))
            assert sub_cells.issubset(set(sp.heldout_cells.tolist()))

        for tag, sub in [("unseen_drug", ud), ("both_unseen", bu)]:
            sub_groups = set(tb.group_idx[sub].tolist())
            assert sub_groups.isdisjoint(tr_groups)
            assert sub_groups.isdisjoint(set(tb.group_idx[va].tolist()))
            assert sub_groups.issubset(set(sp.heldout_groups.tolist()))

        tr_pk = set((tb.cell_idx[tr] * n_groups + tb.group_idx[tr]).tolist())
        va_pk = set((tb.cell_idx[va] * n_groups + tb.group_idx[va]).tolist())
        up_pk = set((tb.cell_idx[up] * n_groups + tb.group_idx[up]).tolist())
        assert tr_pk.isdisjoint(va_pk) and tr_pk.isdisjoint(up_pk) and va_pk.isdisjoint(up_pk)
        train_pairs_union |= tr_pk
        hold_pairs_union |= (va_pk | up_pk)

    assert train_pairs_union.isdisjoint(hold_pairs_union), "Cross-endpoint (cell, group) pair leakage detected!"
    return stats
