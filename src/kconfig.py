"""Central frozen configuration for the Dual-Endpoint & K-Dimensional Functional Vector Fusion Study.

Scope:
  - Endpoint 0 (Expression): LINCS L1000 24 h perturbation response (57 cells, 200,607 rows, 978 landmark MODZ)
  - Endpoint 1 (Comprehensive Functional Vector, K=4):
      * dim 0 (`ctrp_pv72`):   CTRPv2 72 h relative ATP viability `pv` (74 cells, 464,256 rows, 496 drugs)
      * dim 1 (`prism_lfc120`): PRISM 19Q4 120 h barcode relative abundance `lfc` (45 cells in 84-cell union, 336,938 rows, 987 drugs)
      * dim 2 (`hms_r72`):     HMS LINCS 72 h imaging relative nuclei count `r72` (5 cells, 3,133 unique conditions, 106 drugs)
      * dim 3 (`hms_g_rel`):   HMS LINCS 72 h net growth rate `g_rel` (<0 denotes net cytotoxic cell killing)
  - Strictly read-only access to upstream frozen artifacts verified via SHA-256.
"""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
MVP_DIR = PROJECT_DIR.parent
WORK4_PREV_DIR = MVP_DIR / "工作四_初始状态必要性与噪声预实验_20261216"
OUT_DIR = PROJECT_DIR / "out_kfunc"

# Frozen upstream read-only data paths
P_SIG = MVP_DIR / "工作三_87细胞v3解耦引擎与DRP基准_20261212/outputs/evidence/B1_split1_full87_sig_df.parquet"
P_CTRP = MVP_DIR / "工作三_87细胞v3解耦引擎与DRP基准_20261212/outputs/evidence/B1_split1_full87_ctrp_df.parquet"
P_PRISM19 = MVP_DIR / "工作三_87细胞v3解耦引擎与DRP基准_20261212/outputs/evidence/PRISM19_raw_reconstructed.parquet"
P_HMS = MVP_DIR / "工作三_87细胞v3解耦引擎与DRP基准_20261212/outputs/evidence/B1_split1_full87_hms_df.parquet"
P_LINCS_E = MVP_DIR / "工作一_v3_全量引擎_20261125/cache/stage_b/lincs_E_full_b7d323494266.npy"
P_DRUG_CAT = MVP_DIR / "工作三_87细胞v3解耦引擎与DRP基准_20261212/outputs/cache/drug_catalog.parquet"
P_CHEM_RAW = MVP_DIR / "工作三_87细胞v3解耦引擎与DRP基准_20261212/outputs/cache/chem_raw_3284.npy"
P_ARRAYS_GENE = MVP_DIR / "第一部分_初步实验_20261107/data/arrays.npz"
P_CCLE_RAW = MVP_DIR / "data/raw/CCLE_DepMap_24Q4/OmicsExpressionProteinCodingGenesTPMLogp1.csv"

P_BAL4_LINCS = WORK4_PREV_DIR / "outputs/v3/scale/balanced_4_LINCS24.csv"
P_BAL4_CTRP = WORK4_PREV_DIR / "outputs/v3/scale/balanced_4_CTRP72.csv"

EXPECTED_SHA256 = {
    "sig_df": "7b1746a87a4ceac4a09f4636eb6c5a766293024c753a68a10d8a6792a30f7de0",
    "ctrp_df": "bce082c232457fc7a79d2a418d7f04cb1388f068ec601d32ba6ee6800ca4ef96",
    "prism19_df": "4d4df8a06dacf9e5e9814ae172045756565597e4c329854228023ef8af9069c3",
    "hms_df": "0883c90b3a04fef5ad92cb1f8532742050dbf1cba96bc5fc09dd0d29bda0a5e1",
    "drug_catalog": "47ebebf1506f74859cd388f00f90970ebc2450076856012786307e39211216a0",
    "arrays_gene": "3aceb368359d859b7ecca0ffb350473802230210836ef0b11422cbf236e09a02",
    "lincs_E_npy": "cab1ad7248cb38ef0bef4696d8a059af28f0603027a9c208084ddf2b630a79e5",
    "chem_raw_npy": "499ee85ea23a48684badbb11887d2c3caaa542c838d1b23782b79bf893282ad1",
    "ccle_raw_csv": "2a71dc94110efcc0221eae821bb93a9f03b54bea16f005818911a09d33383d56",
}

EXPECTED_EXACT_COUNTS = {
    "lincs24_rows": 200607,
    "lincs24_cells": 57,
    "ctrp72_rows": 464256,
    "ctrp72_cells": 74,
    "prism120_rows": 336938,
    "prism120_cells": 45,
    "hms72_rows": 3133,
    "hms72_cells": 5,
    "func_total_rows": 804327,
    "intersection_cells": 47,
    "union_cells": 84,
    "n_genes": 978,
}

K_FUNC = 4
KFUNC_NAMES = ("ctrp_pv72", "prism_lfc120", "hms_r72", "hms_g_rel")
KFUNC_ASSAYS = ("ctrp", "prism", "hms")
# Mapping from 3 assay curve grids -> 4 functional vector columns
GRID_TO_FUNC_DIMS = ((0,), (1,), (2, 3))
FUNC_DIM_TO_ASSAY = (0, 1, 2, 2)

CORE_4_CELL_SPECS = (
    ("MCF7", "ACH-000019", "Breast"),
    ("PC3", "ACH-000090", "Prostate"),
    ("A375", "ACH-000219", "Skin"),
    ("A549", "ACH-000681", "Lung"),
)
CORE_4_MIDS = tuple(x[1] for x in CORE_4_CELL_SPECS)
CORE_4_NAMES = {x[1]: x[0] for x in CORE_4_CELL_SPECS}

N_FOLDS = 5
SEEDS = (42, 101, 202)
QUADRANTS = ("unseen_pair", "unseen_cell", "unseen_drug", "both_unseen")
QUADRANT_LABELS_ZH = {
    "unseen_pair": "未见组合",
    "unseen_cell": "未见细胞",
    "unseen_drug": "未见药物",
    "both_unseen": "双冷启动",
}

PRIOR_MAX_DOSE_RATIO = 2.2
PRIOR_KERNEL_SIGMA_RATIO = 1.5

LINCS_CELL_WEIGHT_CAP = 5.0
CTRP_CURVE_WEIGHT_CAP = 3.0

TRAIN_CFG = {
    "batch_e24": 1024,
    "batch_func_sub": (1152, 768, 128),  # CTRP + PRISM + HMS = 2048 per step
    "eval_batch_size": 8192,
    "max_epochs": 40,
    "lr": 1.8e-3,
    "weight_decay": 1e-3,
    "grad_clip": 5.0,
    "norm_clip": 5.0,
    "dose_clip_min": 1e-6,
    "dose_clip_max": 1e3,
    "func_dim_weights": (0.52, 0.34, 0.07, 0.07),
    "prior_dropout_probs": (0.60, 0.15, 0.15, 0.10),
}

BOOTSTRAP_B = 3000
BOOTSTRAP_SEED = 20261217
RANDOM978_SEED_OFFSET = 77000
