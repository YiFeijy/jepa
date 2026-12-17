"""Zero-leakage data loading, 5-fold 4-quadrant split generation, and anti-monopoly weights."""
from dataclasses import dataclass
import csv
import hashlib
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import (
    CORE_4_MIDS,
    CTRP_CURVE_WEIGHT_CAP,
    EXPECTED_EXACT_COUNTS,
    EXPECTED_SHA256,
    LINCS_CELL_WEIGHT_CAP,
    N_FOLDS,
    P_ARRAYS_GENE,
    P_BAL4_CTRP,
    P_BAL4_LINCS,
    P_CCLE_RAW,
    P_CHEM_RAW,
    P_CTRP,
    P_DRUG_CAT,
    P_LINCS_E,
    P_SIG,
    QUADRANTS,
    TRAIN_CFG,
)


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
    name: str                    # 'e24' or 'ctrp'
    source_row: np.ndarray       # [N] int64 row index in upstream parquet/npy
    cell_idx: np.ndarray         # [N] int64 in 0..83
    drug_idx: np.ndarray         # [N] int64 in 0..N_drugs-1
    group_idx: np.ndarray        # [N] int64 in 0..N_groups-1
    dose_uM: np.ndarray          # [N] float32 raw uM
    log_dose: np.ndarray         # [N] float32 log10(clip(dose_uM, 1e-6, 1e3))
    y: np.ndarray                # [N, 978] float32 for e24; [N, 1] float32 for ctrp
    model_id: np.ndarray         # [N] str
    inchikey: np.ndarray         # [N] str
    split_group_id: np.ndarray   # [N] str (GRPV3_...)
    is_bal4: np.ndarray          # [N] bool: belongs to the frozen 4-cell balanced check slice
    is_hiq: np.ndarray           # [N] int8: LINCS is_hiq (1/0) or 1 for CTRP


@dataclass
class DualEndpointDataset:
    e24: EndpointTable
    ctrp: EndpointTable
    cell_mids: Tuple[str, ...]        # length 84
    cell_names: Tuple[str, ...]       # length 84
    cell_in_both: np.ndarray          # [84] bool (47 True)
    cell_fold_id: np.ndarray          # [84] int64: 0..4 for 47 intersection cells, -1 for single-modality cells
    cell_raw_ccle: np.ndarray         # [84, 978] float32
    gene_ids: Tuple[str, ...]         # length 978
    union_inchikeys: np.ndarray       # [N_drugs] str
    union_groups: np.ndarray          # [N_groups] str
    drug_to_group: np.ndarray         # [N_drugs] int64
    group_fold_id: np.ndarray         # [N_groups] int64 in 0..4
    chem_r2_l2: np.ndarray            # [N_drugs, 2048] float32
    chem_r4_l2: np.ndarray            # [N_drugs, 1024] float32
    chem_dense_raw: np.ndarray        # [N_drugs, 212] float32 (scaled per fold on train drugs ONLY!)

    def table(self, name: str) -> EndpointTable:
        if name == "e24":
            return self.e24
        if name == "ctrp":
            return self.ctrp
        raise ValueError(f"Unknown endpoint table: {name}")


@dataclass
class FoldSplit:
    fold: int
    train_cells: np.ndarray           # int64 cell indices allowed in Train/Val/UnseenPair/UnseenDrug
    heldout_cells: np.ndarray         # int64 intersection cell indices held out for UnseenCell/BothUnseen
    train_groups: np.ndarray          # int64 group indices allowed in Train/Val/UnseenPair/UnseenCell
    heldout_groups: np.ndarray        # int64 group indices held out for UnseenDrug/BothUnseen
    idx_e24: Dict[str, np.ndarray]    # keys: 'train', 'val', 'unseen_pair', 'unseen_cell', 'unseen_drug', 'both_unseen'
    idx_ctrp: Dict[str, np.ndarray]   # same keys
    weights_e24: np.ndarray           # [len(train_e24)] float32 anti-monopoly weights, mean=1.0
    weights_ctrp: np.ndarray          # [len(train_ctrp)] float32 anti-monopoly weights, mean=1.0


def load_dual_endpoint_dataset(verify_hashes: bool = True) -> DualEndpointDataset:
    """Load full LINCS 24h (57 cells, 200,607 rows) + CTRP 72h (74 cells, 464,256 rows)."""
    if verify_hashes:
        paths = {
            "sig_df": P_SIG,
            "ctrp_df": P_CTRP,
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
        columns=["ModelID", "inchikey", "split_group_id", "dose_uM", "pv", "cpd_name"],
    )
    ctrp_src_rows = np.arange(len(ctrp), dtype=np.int64)

    assert len(sig24) == EXPECTED_EXACT_COUNTS["lincs24_rows"]
    assert len(ctrp) == EXPECTED_EXACT_COUNTS["ctrp72_rows"]

    e24_cells = set(sig24["ModelID"].unique())
    ctrp_cells = set(ctrp["ModelID"].unique())
    inter_cells = e24_cells & ctrp_cells
    union_cells_set = e24_cells | ctrp_cells
    assert len(e24_cells) == EXPECTED_EXACT_COUNTS["lincs24_cells"]
    assert len(ctrp_cells) == EXPECTED_EXACT_COUNTS["ctrp72_cells"]
    assert len(inter_cells) == EXPECTED_EXACT_COUNTS["intersection_cells"]
    assert len(union_cells_set) == EXPECTED_EXACT_COUNTS["union_cells"]

    # Deterministic cell ordering: Core 4 first, then remaining sorted ModelIDs
    other_mids = tuple(sorted(union_cells_set - set(CORE_4_MIDS)))
    cell_mids = CORE_4_MIDS + other_mids
    mid_to_idx = {m: i for i, m in enumerate(cell_mids)}

    iname_map = dict(zip(sig_all["ModelID"], sig_all["cell_iname"]))
    cell_names = tuple(iname_map.get(m, m) for m in cell_mids)
    cell_in_both = np.array([m in inter_cells for m in cell_mids], dtype=bool)

    # Label-free stratified 5-fold assignment of the 47 intersection cells
    # Ensure Core 4 cells fall in distinct folds (folds 0,1,2,3) by sorting Core 4 first or by coverage
    e24_cnt = sig24["ModelID"].value_counts().to_dict()
    ctrp_cnt = ctrp["ModelID"].value_counts().to_dict()
    inter_records = []
    for mid in sorted(inter_cells):
        is_core = 1 if mid in CORE_4_MIDS else 0
        # Sort by (-is_core, -e24_rows, -ctrp_rows, hash) so Core 4 occupy distinct folds 0..3
        # and remaining 43 intersection cells are evenly serpentine-stratified by coverage!
        inter_records.append((
            -is_core,
            -int(e24_cnt[mid]),
            -int(ctrp_cnt[mid]),
            _det_hash(f"dual_cell_fold:{mid}"),
            mid,
        ))
    inter_records.sort()
    cell_fold_id = np.full(len(cell_mids), -1, dtype=np.int64)
    for rank, (*_, mid) in enumerate(inter_records):
        block = rank // N_FOLDS
        pos = rank % N_FOLDS
        f = pos if (block % 2 == 0) else (N_FOLDS - 1 - pos)
        cell_fold_id[mid_to_idx[mid]] = int(f)
    # Verify Core 4 are in 4 distinct folds and all 5 folds have 9 or 10 intersection cells
    assert len(set(cell_fold_id[:4])) == 4
    fold_cell_counts = np.bincount(cell_fold_id[cell_in_both], minlength=N_FOLDS)
    assert fold_cell_counts.min() >= 9 and fold_cell_counts.max() <= 10

    # Verify cross-source chemical identity & GRPV3_ consistency
    chem_pairs = pd.concat([
        sig24[["inchikey", "split_group_id"]].drop_duplicates(),
        ctrp[["inchikey", "split_group_id"]].drop_duplicates(),
    ]).drop_duplicates()
    if chem_pairs["inchikey"].duplicated().any():
        raise ValueError("Inconsistent inchikey -> split_group_id mapping across LINCS24 and CTRP72!")
    if not chem_pairs["split_group_id"].str.startswith("GRPV3_").all():
        raise ValueError("Non-GRPV3 split_group_id detected!")
    if chem_pairs.groupby(chem_pairs["inchikey"].str[:14])["split_group_id"].nunique().max() != 1:
        raise ValueError("InChIKey14 maps to multiple split_group_ids!")

    union_inchikeys = np.array(sorted(chem_pairs["inchikey"].unique()), dtype=str)
    union_groups = np.array(sorted(chem_pairs["split_group_id"].unique()), dtype=str)
    ik_to_group_str = dict(zip(chem_pairs["inchikey"], chem_pairs["split_group_id"]))
    group_to_idx = {g: i for i, g in enumerate(union_groups)}
    drug_to_group = np.array([group_to_idx[ik_to_group_str[ik]] for ik in union_inchikeys], dtype=np.int64)

    # Label-free modality-stratified 5-fold assignment of all GRPV3_ groups
    g_e24 = sig24["split_group_id"].value_counts().to_dict()
    g_ctrp = ctrp["split_group_id"].value_counts().to_dict()
    g_records = []
    for g in union_groups:
        ne = int(g_e24.get(g, 0))
        nc = int(g_ctrp.get(g, 0))
        bucket = (1 if ne > 0 else 0) * 2 + (1 if nc > 0 else 0)
        g_records.append((bucket, -(ne + nc), _det_hash(f"dual_group_fold:{g}"), g))
    g_records.sort()
    group_fold_id = np.empty(len(union_groups), dtype=np.int64)
    for rank, (*_, g) in enumerate(g_records):
        block = rank // N_FOLDS
        pos = rank % N_FOLDS
        f = pos if (block % 2 == 0) else (N_FOLDS - 1 - pos)
        group_fold_id[group_to_idx[g]] = int(f)

    # Load 3-view CleanChem features
    cat = pd.read_parquet(P_DRUG_CAT, columns=["inchikey"])
    cat_idx = pd.Index(cat["inchikey"]).get_indexer(union_inchikeys)
    if cat_idx.min() < 0:
        raise ValueError("Missing drug in drug_catalog.parquet!")
    chem_raw = np.load(P_CHEM_RAW, mmap_mode="r")[cat_idx].astype(np.float32)
    assert chem_raw.shape == (len(union_inchikeys), 3284) and np.isfinite(chem_raw).all()

    # Load CCLE 978D baseline for all 84 union cells
    ccle_mat, gene_ids = _load_ccle_streaming(P_CCLE_RAW, P_ARRAYS_GENE, cell_mids)

    # Mark balanced 4-cell slice membership if reference CSVs exist
    bal4_e24_mask = np.zeros(len(sig24), dtype=bool)
    bal4_ctrp_mask = np.zeros(len(ctrp), dtype=bool)
    if P_BAL4_LINCS.exists() and P_BAL4_CTRP.exists():
        b_e = pd.read_csv(P_BAL4_LINCS, usecols=["source_row"])
        b_c = pd.read_csv(P_BAL4_CTRP, usecols=["source_row"])
        e24_pos = pd.Index(e24_src_rows).get_indexer(b_e["source_row"].to_numpy(dtype=np.int64))
        assert e24_pos.min() >= 0
        bal4_e24_mask[e24_pos] = True
        bal4_ctrp_mask[b_c["source_row"].to_numpy(dtype=np.int64)] = True
        assert int(bal4_e24_mask.sum()) == 3540 and int(bal4_ctrp_mask.sum()) == 10564

    d_min = float(TRAIN_CFG["dose_clip_min"])
    d_max = float(TRAIN_CFG["dose_clip_max"])
    drug_index = pd.Index(union_inchikeys)

    def _build_table(name: str, df: pd.DataFrame, src_rows: np.ndarray, y: np.ndarray, bal_mask: np.ndarray, hiq: np.ndarray) -> EndpointTable:
        c_idx = df["ModelID"].map(mid_to_idx).to_numpy(dtype=np.int64)
        d_idx = drug_index.get_indexer(df["inchikey"]).astype(np.int64)
        g_idx = drug_to_group[d_idx]
        dose = df["dose_uM"].to_numpy(dtype=np.float32)
        assert (dose > 0).all() and c_idx.min() >= 0 and d_idx.min() >= 0
        log_d = np.log10(np.clip(dose, d_min, d_max)).astype(np.float32)
        y_arr = np.asarray(y, dtype=np.float32)
        if y_arr.ndim == 1:
            y_arr = y_arr[:, None]
        assert np.isfinite(y_arr).all()
        return EndpointTable(
            name=name,
            source_row=src_rows,
            cell_idx=c_idx,
            drug_idx=d_idx,
            group_idx=g_idx,
            dose_uM=dose,
            log_dose=log_d,
            y=y_arr,
            model_id=df["ModelID"].to_numpy(dtype=str),
            inchikey=df["inchikey"].to_numpy(dtype=str),
            split_group_id=df["split_group_id"].to_numpy(dtype=str),
            is_bal4=bal_mask,
            is_hiq=hiq.astype(np.int8),
        )

    y_e24 = e_mmap[e24_src_rows].astype(np.float32)
    y_ctrp = ctrp["pv"].to_numpy(dtype=np.float32)[:, None]
    tb_e24 = _build_table("e24", sig24, e24_src_rows, y_e24, bal4_e24_mask, sig24["is_hiq"].to_numpy())
    tb_ctrp = _build_table("ctrp", ctrp, ctrp_src_rows, y_ctrp, bal4_ctrp_mask, np.ones(len(ctrp), dtype=np.int8))

    return DualEndpointDataset(
        e24=tb_e24,
        ctrp=tb_ctrp,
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


def _compute_capped_cell_weights(cell_idx: np.ndarray, cap: float = LINCS_CELL_WEIGHT_CAP) -> np.ndarray:
    """w_c = min(cap, a / sqrt(n_c)) normalized so row-mean weight == 1.0."""
    uniq, inv, counts = np.unique(cell_idx, return_inverse=True, return_counts=True)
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
    """Equalize multi-dose curves per (cell, drug) with cap so single-point curves don't dominate."""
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


def build_fold_split(ds: DualEndpointDataset, fold: int) -> FoldSplit:
    """
    Construct fold `fold` (0..4) 6-way exact partition synchronized across BOTH endpoints:
      - heldout_cells: intersection cells with cell_fold_id == fold
      - heldout_groups: GRPV3_ chemical groups with group_fold_id == fold
      - Inside (train_cells x train_groups):
          Partition (cell_idx, group_idx) pairs jointly across e24 & ctrp into:
            * Train (~80%)
            * Val (~10%)
            * Test_UnseenPair (~10%)
          with strict donor protection: a (cell, group) pair is placed in Val or Test_UnseenPair
          ONLY IF both `cell` and `group` retain >= 1 remaining pair in Train in every endpoint
          where that pair appears. Thus 100% of Val and Test_UnseenPair rows are strictly
          (seen cell in Train) AND (seen group in Train), with zero cross-endpoint pair leakage!
    """
    assert 0 <= fold < N_FOLDS
    held_c_mask = ds.cell_fold_id == fold
    held_g_mask = ds.group_fold_id == fold

    heldout_cells = np.flatnonzero(held_c_mask)
    train_cells = np.flatnonzero(~held_c_mask)
    heldout_groups = np.flatnonzero(held_g_mask)
    train_groups = np.flatnonzero(~held_g_mask)

    n_groups = len(ds.union_groups)

    # Collect all (cell, group) pairs inside (train_cells x train_groups) across both endpoints
    in_pool_e = (~held_c_mask[ds.e24.cell_idx]) & (~held_g_mask[ds.e24.group_idx])
    in_pool_v = (~held_c_mask[ds.ctrp.cell_idx]) & (~held_g_mask[ds.ctrp.group_idx])

    pair_key_e = ds.e24.cell_idx[in_pool_e] * n_groups + ds.e24.group_idx[in_pool_e]
    pair_key_v = ds.ctrp.cell_idx[in_pool_v] * n_groups + ds.ctrp.group_idx[in_pool_v]

    uniq_e = np.unique(pair_key_e)
    uniq_v = np.unique(pair_key_v)
    all_pool_pairs = np.union1d(uniq_e, uniq_v)
    has_e_set = set(uniq_e.tolist())
    has_v_set = set(uniq_v.tolist())

    # Track remaining pair counts in Train per cell and per group for each endpoint
    rem_cell_e = np.bincount(uniq_e // n_groups, minlength=len(ds.cell_mids)).copy()
    rem_grp_e = np.bincount(uniq_e % n_groups, minlength=n_groups).copy()
    rem_cell_v = np.bincount(uniq_v // n_groups, minlength=len(ds.cell_mids)).copy()
    rem_grp_v = np.bincount(uniq_v % n_groups, minlength=n_groups).copy()

    # Deterministic label-free hash ordering of candidate pairs
    scored_pairs = []
    for pk in all_pool_pairs:
        c_i = int(pk // n_groups)
        g_i = int(pk % n_groups)
        h_int = int(_det_hash(f"pair_split_f{fold}:{ds.cell_mids[c_i]}:{ds.union_groups[g_i]}")[:12], 16)
        bucket_20 = h_int % 20  # 0,1 -> Val (10%); 2,3 -> UnseenPair (10%); 4..19 -> Train (80%)
        if bucket_20 < 4:
            scored_pairs.append((h_int, bucket_20, int(pk), c_i, g_i))
    scored_pairs.sort()

    val_pairs = set()
    unseen_pairs = set()
    for _, bucket_20, pk, c_i, g_i in scored_pairs:
        in_e = pk in has_e_set
        in_v = pk in has_v_set
        # Check strict donor protection in every endpoint where this (cell, group) exists
        if in_e and (rem_cell_e[c_i] <= 1 or rem_grp_e[g_i] <= 1):
            continue
        if in_v and (rem_cell_v[c_i] <= 1 or rem_grp_v[g_i] <= 1):
            continue
        # Safe to hold out from Train!
        if in_e:
            rem_cell_e[c_i] -= 1
            rem_grp_e[g_i] -= 1
        if in_v:
            rem_cell_v[c_i] -= 1
            rem_grp_v[g_i] -= 1
        if bucket_20 in (0, 1):
            val_pairs.add(pk)
        else:
            unseen_pairs.add(pk)

    val_arr = np.array(sorted(val_pairs), dtype=np.int64)
    up_arr = np.array(sorted(unseen_pairs), dtype=np.int64)

    def _partition_table(tb: EndpointTable) -> Dict[str, np.ndarray]:
        hc = held_c_mask[tb.cell_idx]
        hg = held_g_mask[tb.group_idx]
        pk = tb.cell_idx * n_groups + tb.group_idx
        in_pool = (~hc) & (~hg)
        is_val = in_pool & np.isin(pk, val_arr)
        is_up = in_pool & np.isin(pk, up_arr)
        is_tr = in_pool & (~is_val) & (~is_up)
        return {
            "train": np.flatnonzero(is_tr),
            "val": np.flatnonzero(is_val),
            "unseen_pair": np.flatnonzero(is_up),
            "unseen_cell": np.flatnonzero(hc & (~hg)),
            "unseen_drug": np.flatnonzero((~hc) & hg),
            "both_unseen": np.flatnonzero(hc & hg),
        }

    idx_e24 = _partition_table(ds.e24)
    idx_ctrp = _partition_table(ds.ctrp)

    w_e24 = _compute_capped_cell_weights(ds.e24.cell_idx[idx_e24["train"]])
    w_ctrp = _compute_capped_curve_weights(
        ds.ctrp.cell_idx[idx_ctrp["train"]],
        ds.ctrp.drug_idx[idx_ctrp["train"]],
    )

    sp = FoldSplit(
        fold=fold,
        train_cells=train_cells,
        heldout_cells=heldout_cells,
        train_groups=train_groups,
        heldout_groups=heldout_groups,
        idx_e24=idx_e24,
        idx_ctrp=idx_ctrp,
        weights_e24=w_e24,
        weights_ctrp=w_ctrp,
    )
    verify_fold_contracts(ds, sp)
    return sp


def verify_fold_contracts(ds: DualEndpointDataset, sp: FoldSplit) -> Dict[str, int]:
    """Fail-closed zero-leakage verification across all 6 subsets and across both endpoints."""
    all_parts = ("train", "val") + QUADRANTS
    n_groups = len(ds.union_groups)

    stats = {}
    train_pairs_union = set()
    hold_pairs_union = set()

    for name, tb, idx_map in [("e24", ds.e24, sp.idx_e24), ("ctrp", ds.ctrp, sp.idx_ctrp)]:
        # 1. Exact disjoint partition covering 100% of rows
        concat = np.concatenate([idx_map[k] for k in all_parts])
        assert len(concat) == len(tb.cell_idx), f"{name} total rows mismatch"
        assert len(np.unique(concat)) == len(tb.cell_idx), f"{name} duplicate rows across splits"
        for k in all_parts:
            assert len(idx_map[k]) > 0, f"Empty split {k} in {name}"
            stats[f"{name}_{k}_rows"] = int(len(idx_map[k]))

        tr = idx_map["train"]
        va = idx_map["val"]
        up = idx_map["unseen_pair"]
        uc = idx_map["unseen_cell"]
        ud = idx_map["unseen_drug"]
        bu = idx_map["both_unseen"]

        tr_cells = set(tb.cell_idx[tr].tolist())
        tr_groups = set(tb.group_idx[tr].tolist())

        # 2. UnseenCell & BothUnseen cells strictly disjoint from Train & Val cells
        for tag, sub in [("unseen_cell", uc), ("both_unseen", bu)]:
            sub_cells = set(tb.cell_idx[sub].tolist())
            assert sub_cells.isdisjoint(tr_cells), f"Cell leakage in {name} {tag}"
            assert sub_cells.isdisjoint(set(tb.cell_idx[va].tolist())), f"Val cell leakage in {name} {tag}"
            assert sub_cells.issubset(set(sp.heldout_cells.tolist()))

        # 3. UnseenDrug & BothUnseen chemical groups strictly disjoint from Train & Val groups
        for tag, sub in [("unseen_drug", ud), ("both_unseen", bu)]:
            sub_groups = set(tb.group_idx[sub].tolist())
            assert sub_groups.isdisjoint(tr_groups), f"Group leakage in {name} {tag}"
            assert sub_groups.isdisjoint(set(tb.group_idx[va].tolist())), f"Val group leakage in {name} {tag}"
            assert sub_groups.issubset(set(sp.heldout_groups.tolist()))

        # 4. Val & UnseenPair strictly have BOTH cell AND chemical group present in Train!
        for tag, sub in [("val", va), ("unseen_pair", up)]:
            assert set(tb.cell_idx[sub].tolist()).issubset(tr_cells), f"Cold cell inside {name} {tag}"
            assert set(tb.group_idx[sub].tolist()).issubset(tr_groups), f"Cold group inside {name} {tag}"

        # 5. Track (cell, group) pairs for cross-endpoint pair isolation check
        tr_pk = set((tb.cell_idx[tr] * n_groups + tb.group_idx[tr]).tolist())
        va_pk = set((tb.cell_idx[va] * n_groups + tb.group_idx[va]).tolist())
        up_pk = set((tb.cell_idx[up] * n_groups + tb.group_idx[up]).tolist())
        assert tr_pk.isdisjoint(va_pk) and tr_pk.isdisjoint(up_pk) and va_pk.isdisjoint(up_pk)
        train_pairs_union |= tr_pk
        hold_pairs_union |= (va_pk | up_pk)

    # 6. Cross-endpoint (LINCS24 <-> CTRP72) pair isolation: no Val/UnseenPair (cell, group) appears in Train of the OTHER endpoint!
    assert train_pairs_union.isdisjoint(hold_pairs_union), "Cross-endpoint (cell, group) pair leakage detected!"
    return stats
