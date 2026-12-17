"""Build compact cross-assay K=4 prior & multi-assay overlap cache in cache_kopt/, reusing cache_kfunc/ read-only."""
import os
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
from pathlib import Path
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import time
import numpy as np

from prepare import links
from src.kconfig import FUNC_DIM_TO_ASSAY, K_FUNC, KFUNC_ASSAYS, KFUNC_NAMES, QUADRANTS
from src.priors import attach_cell_similarity_meta, build_endpoint_priors

ROOT = Path(__file__).resolve().parent
BASE_C = ROOT / "cache_kfunc"
C = ROOT / "cache_kopt_checked"
OUT = ROOT / "out_kopt"


def version() -> str:
    h = hashlib.sha256()
    for file in ("kopt_prepare.py", "src/kconfig.py", "src/kdata.py", "src/priors.py"):
        h.update((ROOT / file).read_bytes())
    return h.hexdigest()


def build_fold(f: int):
    t0 = time.time()
    common = np.load(BASE_C / "common.npz")
    r0 = dict(np.load(BASE_C / "rows0.npz"))
    r1 = dict(np.load(BASE_C / "rows1.npz"))
    y1 = np.load(BASE_C / "y1.npy", mmap_mode="r")
    zf = dict(np.load(BASE_C / f"f{f}.npz"))

    n_cells = len(common["cc"])
    n_f = len(r1["row"])
    tr_e = zf["0_train"]
    tr_f = zf["1_train"]

    if f < 5:
        ho_cells = np.unique(np.concatenate([r["cell"][zf[f"{j}_{q}"]] for j,r in enumerate((r0,r1)) for q in ("unseen_cell","both_unseen")]))
        train_cells = np.setdiff1d(np.arange(n_cells), ho_cells)
    else:
        train_cells = np.arange(n_cells, dtype=np.int64)

    cc_norm = np.clip((common["cc"] - zf["cc_mean"]) / zf["cc_sd"], -5.0, 5.0)

    # 1. Cross-Assay K=4 historical priors queried for ALL 804,327 functional rows strictly from Train
    meta3 = np.zeros((n_f, 3, 12), dtype=np.float16)
    banks = [np.zeros((n_f, K_FUNC), dtype=np.float16) for _ in range(3)]
    sd_f = zf["1_sd"].astype(np.float64)

    for k in range(K_FUNC):
        a_id = FUNC_DIM_TO_ASSAY[k]
        tr_k = tr_f[r1["assay"][tr_f] == a_id]
        assert len(tr_k) > 0
        sub = SimpleNamespace(
            cell_idx=r1["cell"],
            drug_idx=r1["drug"],
            group_idx=r1["group"],
            log_dose=r1["ld"],
            y=np.asarray(y1[:, k : k + 1], dtype=np.float32),
            name=f"func_{KFUNC_NAMES[k]}",
        )
        p = build_endpoint_priors(sub, tr_k, n_cells)
        non_tr = np.setdiff1d(np.arange(n_cells), np.unique(r1["cell"][tr_k]))
        for donors in (p.cond_donor_weights, p.drug_donor_weights):
            assert not donors[np.arange(n_f), r1["cell"]].any(), f"Self-cell leak in fold {f} dim {k}"
            assert not donors[:, non_tr].any(), f"Non-train cell leak in fold {f} dim {k}"
        np.testing.assert_allclose(p.mu0[0], zf["1_mu"][k], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(p.scale, sd_f[k], rtol=1e-5, atol=1e-6)

        if k == 2:
            # Both HMS channels use one donor grid. The frozen metadata measures
            # RMS dispersion jointly, although the response bank scales each column.
            sub.y = np.asarray(y1[:, 2:4], dtype=np.float32)
            joint = build_endpoint_priors(sub, tr_k, n_cells)
            p.base_meta[:, 3] = joint.base_meta[:, 3]
            del joint
        if k in (0, 1, 2):
            m_a = attach_cell_similarity_meta(p, r1["cell"], cc_norm, train_cells, True)
            assert np.isfinite(m_a).all()
            meta3[:, a_id, :] = m_a.astype(np.float16)

        for b_i, arr in enumerate((p.dB_cond, p.dB_drug, p.dB_cell)):
            scaled = (arr[:, 0] / sd_f[k]).astype(np.float16)
            assert np.isfinite(scaled).all()
            banks[b_i][:, k] = scaled
        del p

    # 2. Multi-assay functional brackets on func_train queries (for f2f cross-assay JEPA & frev multi-assay targets)
    t_ns = SimpleNamespace(cell_idx=r1["cell"], drug_idx=r1["drug"], dose_uM=r1["dose"])
    grid_f = np.zeros((n_f, 3, 2), dtype=np.int64)
    pos_f = np.zeros((n_f, 3, 3), dtype=np.float32)
    ok_f = np.zeros((n_f, 3), dtype=np.float32)
    for a_id in range(3):
        sub_a = tr_f[r1["assay"][tr_f] == a_id]
        ix_a, p_a = links(t_ns, t_ns, tr_f, sub_a, False)
        grid_f[ix_a[:, 0], a_id] = ix_a[:, 1:]
        pos_f[ix_a[:, 0], a_id] = p_a
        ok_f[ix_a[:, 0], a_id] = 1.0
        # Safe valid train padding for masked-out slots
        pad_pair = np.array([sub_a[0], sub_a[0]], dtype=np.int64)
        grid_f[ok_f[:, a_id] == 0, a_id] = pad_pair

    f2f_rows = tr_f[ok_f[tr_f].sum(axis=1) >= 1.5]
    frev_rows = zf["frev"][:, 0]

    for b_i in range(3):
        np.save(C / f"f{f}_1_{b_i}.npy", banks[b_i])

    np.savez(
        C / f"f{f}_ext.npz",
        meta3=meta3,
        f2f_rows=f2f_rows,
        f2f_knots=grid_f[f2f_rows],
        f2f_pos=pos_f[f2f_rows],
        f2f_avail=ok_f[f2f_rows],
        frev_knots=grid_f[frev_rows],
        frev_pos=pos_f[frev_rows],
        frev_avail=ok_f[frev_rows],
    )

    # Audit cross-assay prior enrichment on test sets
    cross_prior_stats = {}
    if f < 5:
        for q in QUADRANTS:
            ix = zf[f"1_{q}"]
            own_a = r1["assay"][ix]
            has_any_assay = ((meta3[ix, :, 1] > 0.5) | (meta3[ix, :, 7] > 0.5) | (meta3[ix, :, 10] > 0.5))
            has_own = has_any_assay[np.arange(len(ix)), own_a]
            has_other = np.array([has_any_assay[i, np.arange(3) != own_a[i]].any() for i in range(len(ix))])
            cross_prior_stats[q] = {
                "n": int(len(ix)),
                "has_own_prior": int(has_own.sum()),
                "has_cross_assay_prior": int(has_other.sum()),
            }

    info = {
        "fold": f,
        "elapsed_s": round(time.time() - t0, 2),
        "f2f_multi_assay_rows": int(len(f2f_rows)),
        "frev_multi_assay_rows": int((ok_f[frev_rows].sum(axis=1) >= 1.5).sum()),
        "cross_prior_stats": cross_prior_stats,
    }
    print("Prepared K4-Opt fold", f, info, flush=True)
    return info


if __name__ == "__main__":
    assert (BASE_C / "ready.json").exists(), "cache_kfunc must exist"
    C.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    tok = version()
    with ProcessPoolExecutor(3, mp_context=mp.get_context("fork")) as pool:
        stats = list(pool.map(build_fold, range(6)))
    stats = sorted(stats, key=lambda x: x["fold"])
    (OUT / "prep_audit.json").write_text(json.dumps({"version": tok, "folds": stats}, indent=2))
    (C / "ready.json").write_text(json.dumps({"version": tok}))
