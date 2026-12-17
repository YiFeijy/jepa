"""Audit K4-Opt cross-assay prior isolation, cold-start clearing, and multi-assay bracket geometry."""
import json
import numpy as np
from kopt_prepare import BASE_C, C, OUT, version
from src.kconfig import FUNC_DIM_TO_ASSAY, K_FUNC, QUADRANTS

assert json.loads((C / "ready.json").read_text())["version"] == version()
r0 = dict(np.load(BASE_C / "rows0.npz"))
r1 = dict(np.load(BASE_C / "rows1.npz"))
n_f = len(r1["row"])

report = []
for f in range(6):
    zf = dict(np.load(BASE_C / f"f{f}.npz"))
    ext = dict(np.load(C / f"f{f}_ext.npz"))
    meta3 = ext["meta3"]
    assert meta3.shape == (n_f, 3, 12) and np.isfinite(meta3).all()

    tr_f = np.zeros(n_f, dtype=bool)
    tr_f[zf["1_train"]] = True

    if f < 5:
        for q in ("unseen_cell", "both_unseen"):
            assert not meta3[zf[f"1_{q}"], :, 10].any(), f"Cell prior leak in fold {f} {q}"
        for q in ("unseen_drug", "both_unseen"):
            assert not meta3[zf[f"1_{q}"]][:, :, [1, 7]].any(), f"Drug prior leak in fold {f} {q}"

    for b_i, col in enumerate((1, 7, 10)):
        bank = np.load(C / f"f{f}_1_{b_i}.npy", mmap_mode="r")
        assert bank.shape == (n_f, K_FUNC)
        for k in range(K_FUNC):
            a_id = FUNC_DIM_TO_ASSAY[k]
            for start in range(0, n_f, 32768):
                sl = slice(start, start + 32768)
                assert np.isfinite(bank[sl, k]).all()
                assert not bank[sl, k][meta3[sl, a_id, col] == 0].any()

    # Check own-assay metadata matches base 1_meta on every row
    own_a = r1["assay"]
    own_meta = meta3[np.arange(n_f), own_a, :].astype(np.float32)
    np.testing.assert_allclose(own_meta, zf["1_meta"], atol=2e-3, rtol=2e-3)

    # Audit f2f multi-assay brackets
    f2f_r = ext["f2f_rows"]
    f2f_k = ext["f2f_knots"]
    f2f_p = ext["f2f_pos"]
    f2f_a = ext["f2f_avail"]
    assert tr_f[f2f_r].all() and (f2f_a.sum(axis=1) >= 1.5).all()
    for a_id in range(3):
        av = f2f_a[:, a_id] > 0.5
        if not np.any(av):
            continue
        q_i = f2f_r[av]
        l_i, h_i = f2f_k[av, a_id, 0], f2f_k[av, a_id, 1]
        assert tr_f[l_i].all() and tr_f[h_i].all()
        assert (r1["assay"][l_i] == a_id).all() and (r1["assay"][h_i] == a_id).all()
        for feat in ("cell", "drug", "group"):
            assert np.array_equal(r1[feat][q_i], r1[feat][l_i])
            assert np.array_equal(r1[feat][q_i], r1[feat][h_i])
        d, lo, hi = r1["dose"][q_i], r1["dose"][l_i], r1["dose"][h_i]
        assert ((lo <= d) & (d <= hi)).all()
        u = f2f_p[av, a_id, 0]
        np.testing.assert_allclose(
            np.log10(d.astype(float)),
            (1 - u) * np.log10(lo.astype(float)) + u * np.log10(hi.astype(float)),
            atol=2e-6,
        )

    report.append({
        "fold": f,
        "f2f_rows": int(len(f2f_r)),
        "f2f_drugs": int(len(np.unique(r1["drug"][f2f_r]))),
        "f2f_cells": int(len(np.unique(r1["cell"][f2f_r]))),
    })
    print("AUDIT PASS fold", f, report[-1], flush=True)

(OUT / "audit_kopt.json").write_text(json.dumps(report, indent=2))
