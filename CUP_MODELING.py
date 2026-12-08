#!/usr/bin/env python3
"""
GENOMICS-DRIVEN CLUSTERING OF CANCER OF UNKNOWN PRIMARY
FINAL MANUSCRIPT MODELING AND CHARACTERIZATION PIPELINE
========================================================

Starts from the finalized analysis-ready REF and CUP matrices.
It does NOT reconstruct the raw AACR GENIE cohort.

Reproduces:
  1. REF 80/20 discovery-validation split
  2. k-modes model selection (k=2..8)
  3. final REF-derived k-modes model
  4. held-out internal validation
  5. independent validation refit (ARI/NMI/mode similarity)
  6. CUP assignment to fixed REF-derived modes by Hamming distance
  7. clinical/demographic cluster characteristics
  8. genomic characterization and top-20 discriminating features
  9. cancer-type characterization and top-20 cancer types
 10. Kaplan-Meier / log-rank survival analyses
 11. penalized multivariable Cox models
 12. TP53/CDKN2A/CDKN2B sensitivity analyses
 13. optional PCA/t-SNE visualization coordinates

All outputs are written to a new manuscript output directory.
Existing source data and historical analysis outputs are never overwritten.
"""

from pathlib import Path
import itertools
import inspect
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib

from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness

from kmodes.kmodes import KModes

from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test


# ============================================================
# SETTINGS
# ============================================================

SEED = 42
REF_TEST_SIZE = 0.20

K_VALUES = list(range(2, 9))
N_INIT = 20
MAX_ITER = 100
MIN_CLUSTER_PROP = 0.02
SILHOUETTE_SAMPLE_N = 5000

COX_PENALIZER = 0.01

TOP_GENOMIC_FEATURES = 20
TOP_CANCER_TYPES = 20

# t-SNE is the slowest section. Set False when only statistical outputs are needed.
RUN_TSNE = True
PCA_CANDIDATES = [10, 20, 30, 50, 75, 100, 150]
TSNE_PERPLEXITY = 100
TSNE_LEARNING_RATE = 200
TSNE_EARLY_EXAGGERATION = 12
TSNE_MAX_ITER = 3000
TRUST_K = 15

EXPECTED_REF_N = 46802
EXPECTED_CUP_N = 1433
EXPECTED_FEATURE_N = 1200


# ============================================================
# PATHS
# ============================================================

BASE = Path("/home/OSUMC.EDU/abua04/network/X/Labs/Hasanov/bayan/CUP")
SENS = BASE / "analysis_cohorts" / "preprocessing_sensitivity_tests"

# Existing finalized analysis-ready matrices.
FINAL_INPUT = SENS / "TEST5_keepALL_Wd_NL_keepInvariant"

REF_MATRIX_FILE = FINAL_INPUT / "REF_70pct_complete_case.csv"
CUP_MATRIX_FILE = FINAL_INPUT / "CUP_70pct_complete_case.csv"
FEATURE_FILE = FINAL_INPUT / "final_feature_list.csv"
CLINICAL_FILE = SENS / "clinical_selected_post_OS_filter.csv"

# New reviewer/manuscript output directory.
OUT = BASE / "manuscript_modeling_outputs"
MODEL_DIR = OUT / "01_kmodes_modeling"
VALIDATION_DIR = OUT / "02_internal_validation"
CHAR_DIR = OUT / "03_cluster_characterization"
SURV_DIR = OUT / "04_survival"
COX_DIR = OUT / "05_cox_models"
SENS_DIR = OUT / "06_three_gene_sensitivity"
TSNE_DIR = OUT / "07_tsne_visualization"

for d in [
    OUT, MODEL_DIR, VALIDATION_DIR, CHAR_DIR,
    SURV_DIR, COX_DIR, SENS_DIR, TSNE_DIR,
]:
    d.mkdir(parents=True, exist_ok=True)


# ============================================================
# GENERAL HELPERS
# ============================================================

def detect_id_col(columns):
    for c in [
        "MERGE_ID", "SAMPLE_ID", "Sample_ID", "sample_id",
        "PATIENT_ID", "Patient_ID", "patient_id",
    ]:
        if c in columns:
            return c
    return None


def find_col(columns, candidates):
    for c in candidates:
        if c in columns:
            return c
    lower_map = {str(c).lower(): c for c in columns}
    for c in candidates:
        if str(c).lower() in lower_map:
            return lower_map[str(c).lower()]
    return None


def load_feature_list(path):
    z = pd.read_csv(path)
    if "Feature" in z.columns:
        return z["Feature"].astype(str).tolist()
    return z.iloc[:, 0].astype(str).tolist()


def clean_category(series):
    bad = {
        "", "na", "n/a", "nan", "none", "unknown",
        "not collected", "not reported", "not available",
        "not released", "missing", "unspecified",
    }

    def f(x):
        if pd.isna(x):
            return np.nan
        s = str(x).strip()
        return np.nan if s.lower() in bad else s

    return series.map(f)


def state_of(feature):
    s = str(feature).lower()
    if s.endswith("-mt"):
        return "Mt"
    if s.endswith("-ad"):
        return "Ad"
    if s.endswith("-dd"):
        return "Dd"
    if s.endswith("-nl"):
        return "NL"
    if s.endswith("-wd"):
        return "Wd"
    return None


def cluster_prop(labels, k):
    counts = np.bincount(labels, minlength=k).astype(float)
    return counts / counts.sum()


def bh_fdr(pvalues):
    p = np.asarray(pvalues, dtype=float)
    out = np.full(len(p), np.nan)
    valid = np.isfinite(p)
    if not valid.any():
        return out
    x = p[valid]
    order = np.argsort(x)
    ranked = x[order]
    n = len(ranked)
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    back = np.empty(n)
    back[order] = np.clip(q, 0, 1)
    out[valid] = back
    return out


def holm_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    adjusted_sorted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted_sorted[rank] = min(running, 1.0)
    adjusted = np.empty(m, dtype=float)
    for rank, idx in enumerate(order):
        adjusted[idx] = adjusted_sorted[rank]
    return adjusted


# ============================================================
# CLUSTERING HELPERS
# ============================================================

def sampled_silhouette_stratified(X, labels, n, seed):
    """Model-selection silhouette: cluster-proportional sample."""
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return np.nan

    rng = np.random.default_rng(seed)

    if len(X) <= n:
        idx = np.arange(len(X))
    else:
        pieces = []
        for cl in np.unique(labels):
            q = np.where(labels == cl)[0]
            m = max(2, int(round(n * len(q) / len(X))))
            pieces.append(
                rng.choice(q, size=min(m, len(q)), replace=False)
            )
        idx = np.concatenate(pieces)
        if len(idx) > n:
            idx = rng.choice(idx, size=n, replace=False)

    return float(
        silhouette_score(X[idx], labels[idx], metric="hamming")
    )


def sampled_silhouette_simple(X, labels, n, seed):
    """Internal-validation silhouette: simple random sample."""
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return np.nan, 0

    rng = np.random.default_rng(seed)
    if len(X) <= n:
        idx = np.arange(len(X))
    else:
        idx = rng.choice(len(X), size=n, replace=False)

    return (
        float(silhouette_score(X[idx], labels[idx], metric="hamming")),
        len(idx),
    )


def hamming_distance_to_modes(X, modes):
    d = np.empty((X.shape[0], modes.shape[0]), dtype=np.int32)
    for j in range(modes.shape[0]):
        d[:, j] = np.sum(X != modes[j], axis=1)
    return d


def assignment_metrics(X, modes):
    d = hamming_distance_to_modes(X, modes)
    order = np.argsort(d, axis=1)
    nearest_idx = order[:, 0]
    nearest = d[np.arange(len(X)), nearest_idx]
    second = d[np.arange(len(X)), order[:, 1]]
    margin = second - nearest

    return {
        "labels": nearest_idx,
        "nearest_distance": nearest,
        "margin": margin,
        "tie": margin == 0,
        "median_distance": float(np.median(nearest)),
        "median_normalized_distance": float(np.median(nearest / X.shape[1])),
        "median_margin": float(np.median(margin)),
        "median_normalized_margin": float(np.median(margin / X.shape[1])),
        "tie_rate": float((margin == 0).mean()),
    }


# ============================================================
# SURVIVAL HELPERS
# ============================================================

def clean_survival(df):
    z = df.copy()
    z["OS_months"] = pd.to_numeric(z["OS_months"], errors="coerce")
    z["OS_event"] = pd.to_numeric(z["OS_event"], errors="coerce")
    return z[
        z["OS_months"].notna()
        & z["OS_event"].isin([0, 1])
        & z["OS_months"].gt(0)
    ].copy()


def median_survival_ci(df):
    z = clean_survival(df)
    if len(z) == 0:
        return np.nan, np.nan, np.nan

    km = KaplanMeierFitter()
    km.fit(z["OS_months"], event_observed=z["OS_event"])
    med = float(km.median_survival_time_)

    ci = km.confidence_interval_survival_function_
    lower_band = ci.iloc[:, 0]
    upper_band = ci.iloc[:, 1]

    lower_cross = upper_band <= 0.5
    upper_cross = lower_band <= 0.5

    lo = float(ci.index[np.argmax(lower_cross.values)]) if lower_cross.any() else np.nan
    hi = float(ci.index[np.argmax(upper_cross.values)]) if upper_cross.any() else np.nan

    finite = [x for x in [lo, hi] if np.isfinite(x)]
    if len(finite) == 2:
        lo, hi = min(finite), max(finite)

    return med, lo, hi


def survival_summary(df, label):
    z = clean_survival(df)
    med, lo, hi = median_survival_ci(z)
    return {
        "Group": label,
        "N": len(z),
        "Deaths": int(z["OS_event"].sum()),
        "Censored": int((z["OS_event"] == 0).sum()),
        "Median_OS_months": med,
        "Median_OS_95CI_low": lo,
        "Median_OS_95CI_high": hi,
    }


def pairwise_logrank(groups, family):
    rows = []
    labels = list(groups.keys())

    for a, b in itertools.combinations(labels, 2):
        da = clean_survival(groups[a])
        db = clean_survival(groups[b])
        test = logrank_test(
            da["OS_months"],
            db["OS_months"],
            event_observed_A=da["OS_event"],
            event_observed_B=db["OS_event"],
        )
        rows.append({
            "Family": family,
            "Group_1": a,
            "Group_2": b,
            "Group_1_N": len(da),
            "Group_2_N": len(db),
            "P_value": float(test.p_value),
        })

    out = pd.DataFrame(rows)
    if len(out):
        out["P_Holm"] = holm_adjust(out["P_value"].values)
    return out


# ============================================================
# COX HELPERS
# ============================================================

def prepare_cox_dataframe(df, covariates, categorical):
    z = df[["OS_months", "OS_event", "Cluster"] + covariates].copy()

    z["OS_months"] = pd.to_numeric(z["OS_months"], errors="coerce")
    z["OS_event"] = pd.to_numeric(z["OS_event"], errors="coerce")

    for c in covariates:
        if c not in categorical:
            z[c] = pd.to_numeric(z[c], errors="coerce")

    z = z[
        z["OS_months"].notna()
        & z["OS_event"].isin([0, 1])
        & z["OS_months"].gt(0)
    ].copy()

    for c in categorical:
        z[c] = clean_category(z[c])

    z = z.dropna(subset=["Cluster"] + covariates).copy()

    # C1 reference.
    z["Cluster"] = pd.Categorical(
        z["Cluster"], categories=["C1", "C2", "C3"], ordered=False
    )

    z = pd.get_dummies(
        z,
        columns=["Cluster"] + categorical,
        drop_first=True,
        dtype=float,
    )

    return z


def fit_penalized_cox(df, covariates, categorical, name):
    z = prepare_cox_dataframe(df, covariates, categorical)

    cph = CoxPHFitter(penalizer=COX_PENALIZER)
    cph.fit(
        z,
        duration_col="OS_months",
        event_col="OS_event",
        show_progress=False,
    )

    result = cph.summary.reset_index()
    if "covariate" in result.columns:
        result = result.rename(columns={"covariate": "Variable"})

    result.to_csv(COX_DIR / f"{name}_cox_results.csv", index=False)

    pd.DataFrame([{
        "Analysis": name,
        "N": len(z),
        "Deaths": int(z["OS_event"].sum()),
        "Concordance_index": float(cph.concordance_index_),
        "Penalizer": COX_PENALIZER,
    }]).to_csv(
        COX_DIR / f"{name}_cox_model_summary.csv",
        index=False,
    )

    return cph, z


# ============================================================
# LOAD FINAL ANALYSIS-READY DATA
# ============================================================

for p in [REF_MATRIX_FILE, CUP_MATRIX_FILE, FEATURE_FILE, CLINICAL_FILE]:
    if not p.exists():
        raise FileNotFoundError(p)

features = load_feature_list(FEATURE_FILE)
ref_matrix = pd.read_csv(REF_MATRIX_FILE, low_memory=False)
cup_matrix = pd.read_csv(CUP_MATRIX_FILE, low_memory=False)

ref_id = detect_id_col(ref_matrix.columns)
cup_id = detect_id_col(cup_matrix.columns)
if ref_id is None or cup_id is None:
    raise ValueError("Could not detect REF/CUP ID columns.")

ref_matrix = ref_matrix.rename(columns={ref_id: "MERGE_ID"})
cup_matrix = cup_matrix.rename(columns={cup_id: "MERGE_ID"})
ref_matrix["MERGE_ID"] = ref_matrix["MERGE_ID"].astype(str)
cup_matrix["MERGE_ID"] = cup_matrix["MERGE_ID"].astype(str)

if len(ref_matrix) != EXPECTED_REF_N:
    print(f"WARNING: REF N={len(ref_matrix):,}; expected {EXPECTED_REF_N:,}")
if len(cup_matrix) != EXPECTED_CUP_N:
    print(f"WARNING: CUP N={len(cup_matrix):,}; expected {EXPECTED_CUP_N:,}")
if len(features) != EXPECTED_FEATURE_N:
    print(f"WARNING: feature count={len(features):,}; expected {EXPECTED_FEATURE_N:,}")

missing_features = [
    f for f in features
    if f not in ref_matrix.columns or f not in cup_matrix.columns
]
if missing_features:
    raise ValueError(f"{len(missing_features)} selected genomic features are missing.")

X_ref = ref_matrix[features].astype(np.uint8).values
X_cup = cup_matrix[features].astype(np.uint8).values


# ============================================================
# STANDARDIZE CLINICAL VARIABLES
# ============================================================

clinical = pd.read_csv(CLINICAL_FILE, low_memory=False)
clinical_id = detect_id_col(clinical.columns)
if clinical_id is None:
    raise ValueError("Could not detect clinical ID column.")

clinical = clinical.rename(columns={clinical_id: "MERGE_ID"})
clinical["MERGE_ID"] = clinical["MERGE_ID"].astype(str)

age_col = find_col(clinical.columns, ["AGE_AT_SEQ_REPORT", "AGE_NUM", "AGE_AT_SEQUENCING", "AGE"])
sex_col = find_col(clinical.columns, ["SEX", "Sex", "sex"])
race_col = find_col(clinical.columns, ["PRIMARY_RACE", "RACE", "Race", "race"])
eth_col = find_col(clinical.columns, ["ETHNICITY", "Ethnicity", "ethnicity"])
sample_col = find_col(clinical.columns, ["SAMPLE_TYPE", "Sample_Type", "sample_type"])
cancer_col = find_col(clinical.columns, ["CANCER_TYPE", "Cancer_Type", "cancer_type"])
os_months_col = find_col(clinical.columns, ["OS_months", "OS_MONTHS"])
os_event_col = find_col(clinical.columns, ["OS_event", "OS_EVENT"])

required = {
    "Age": age_col,
    "Sex": sex_col,
    "Race": race_col,
    "Ethnicity": eth_col,
    "Sample_type": sample_col,
    "Cancer_type": cancer_col,
    "OS_months": os_months_col,
    "OS_event": os_event_col,
}
missing_clin = [k for k, v in required.items() if v is None]
if missing_clin:
    raise ValueError("Missing clinical variables: " + ", ".join(missing_clin))

clinical_std = clinical[[
    "MERGE_ID", age_col, sex_col, race_col, eth_col,
    sample_col, cancer_col, os_months_col, os_event_col,
]].copy()

clinical_std = clinical_std.rename(columns={
    age_col: "Age",
    sex_col: "Sex",
    race_col: "Race",
    eth_col: "Ethnicity",
    sample_col: "Sample_type",
    cancer_col: "Cancer_type",
    os_months_col: "OS_months",
    os_event_col: "OS_event",
}).drop_duplicates("MERGE_ID")


# ============================================================
# 1. REF 80/20 DISCOVERY-VALIDATION SPLIT
# ============================================================

all_idx = np.arange(len(ref_matrix))
disc_idx, val_idx = train_test_split(
    all_idx,
    test_size=REF_TEST_SIZE,
    random_state=SEED,
    shuffle=True,
)

Xd = X_ref[disc_idx]
Xv = X_ref[val_idx]
disc_ids = ref_matrix.loc[disc_idx, "MERGE_ID"].astype(str).values
val_ids = ref_matrix.loc[val_idx, "MERGE_ID"].astype(str).values

print(f"REF discovery N: {len(Xd):,}")
print(f"REF validation N: {len(Xv):,}")


# ============================================================
# 2. K-MODES MODEL SELECTION k=2..8
# ============================================================

selection_rows = []
models = {}

for k in K_VALUES:
    print(f"Fitting k={k}")

    model = KModes(
        n_clusters=k,
        init="Huang",
        n_init=N_INIT,
        max_iter=MAX_ITER,
        random_state=SEED,
        n_jobs=-1,
    )

    yd_k = model.fit_predict(Xd)
    yv_k = model.predict(Xv)
    modes_k = np.asarray(model.cluster_centroids_, dtype=np.uint8)

    pd_ = cluster_prop(yd_k, k)
    pv_ = cluster_prop(yv_k, k)
    md = assignment_metrics(Xd, modes_k)
    mv = assignment_metrics(Xv, modes_k)

    row = {
        "k": k,
        "Discovery_cost": float(model.cost_),
        "Discovery_silhouette_Hamming": sampled_silhouette_stratified(
            Xd, yd_k, SILHOUETTE_SAMPLE_N, SEED + k
        ),
        "Validation_silhouette_Hamming": sampled_silhouette_stratified(
            Xv, yv_k, SILHOUETTE_SAMPLE_N, SEED + 100 + k
        ),
        "Discovery_min_cluster_prop": float(pd_.min()),
        "Validation_min_cluster_prop": float(pv_.min()),
        "Discovery_Validation_JS_divergence": float(
            jensenshannon(pd_, pv_, base=2) ** 2
        ),
        "Discovery_median_margin": md["median_margin"],
        "Validation_median_margin": mv["median_margin"],
        "Discovery_tie_rate": md["tie_rate"],
        "Validation_tie_rate": mv["tie_rate"],
    }

    for j in range(k):
        row[f"Discovery_C{j+1}_N"] = int((yd_k == j).sum())
        row[f"Discovery_C{j+1}_pct"] = float(100 * (yd_k == j).mean())
        row[f"Validation_C{j+1}_N"] = int((yv_k == j).sum())
        row[f"Validation_C{j+1}_pct"] = float(100 * (yv_k == j).mean())

    selection_rows.append(row)
    models[k] = model

selection = pd.DataFrame(selection_rows)
selection.to_csv(MODEL_DIR / "k2_to_k8_model_selection_metrics.csv", index=False)

eligible = selection[
    (selection["Discovery_min_cluster_prop"] >= MIN_CLUSTER_PROP)
    & (selection["Validation_min_cluster_prop"] >= MIN_CLUSTER_PROP)
].copy()

if eligible.empty:
    raise RuntimeError("No k solution passed the minimum cluster-size criterion.")

eligible = eligible.sort_values(
    [
        "Validation_silhouette_Hamming",
        "Discovery_Validation_JS_divergence",
        "Discovery_silhouette_Hamming",
        "Validation_median_margin",
    ],
    ascending=[False, True, False, False],
)

best_k = int(eligible.iloc[0]["k"])
(MODEL_DIR / "selected_k.txt").write_text(str(best_k))
print("Selected k =", best_k)


# ============================================================
# 3. FINAL DISCOVERY-DERIVED MODEL AND CUP ASSIGNMENT
# ============================================================

final_model = models[best_k]
final_modes = np.asarray(final_model.cluster_centroids_, dtype=np.uint8)

yd = final_model.predict(Xd)
yv = final_model.predict(Xv)
yc = final_model.predict(X_cup)

joblib.dump(final_model, MODEL_DIR / "final_kmodes_model.joblib")
pd.DataFrame(final_modes, columns=features).to_csv(
    MODEL_DIR / "final_cluster_modes.csv", index=False
)

disc_assign = pd.DataFrame({
    "MERGE_ID": disc_ids,
    "Cluster": [f"C{x+1}" for x in yd],
    "Split": "Discovery",
})
val_assign = pd.DataFrame({
    "MERGE_ID": val_ids,
    "Cluster": [f"C{x+1}" for x in yv],
    "Split": "Validation",
})
cup_assign = pd.DataFrame({
    "MERGE_ID": cup_matrix["MERGE_ID"].astype(str).values,
    "Cluster": [f"C{x+1}" for x in yc],
    "Split": "CUP",
})

disc_assign.to_csv(MODEL_DIR / "REF_discovery_assignments.csv", index=False)
val_assign.to_csv(MODEL_DIR / "REF_validation_assignments.csv", index=False)
cup_assign.to_csv(MODEL_DIR / "CUP_assignments.csv", index=False)


# ============================================================
# 4. INTERNAL VALIDATION
# ============================================================

disc_sil, disc_sil_n = sampled_silhouette_simple(
    Xd, yd, SILHOUETTE_SAMPLE_N, SEED
)
val_sil, val_sil_n = sampled_silhouette_simple(
    Xv, yv, SILHOUETTE_SAMPLE_N, SEED
)

disc_metrics = assignment_metrics(Xd, final_modes)
val_metrics = assignment_metrics(Xv, final_modes)

disc_prop = cluster_prop(yd, best_k)
val_prop = cluster_prop(yv, best_k)

validation_refit = KModes(
    n_clusters=best_k,
    init="Huang",
    n_init=N_INIT,
    max_iter=MAX_ITER,
    random_state=SEED,
    n_jobs=-1,
)
refit_raw = validation_refit.fit_predict(Xv)
refit_modes = np.asarray(validation_refit.cluster_centroids_, dtype=np.uint8)

mode_distance = np.empty((best_k, best_k), dtype=float)
for i in range(best_k):
    for j in range(best_k):
        mode_distance[i, j] = np.mean(final_modes[i] != refit_modes[j])

row_idx, col_idx = linear_sum_assignment(mode_distance)
refit_to_discovery = {
    int(v): int(d)
    for d, v in zip(row_idx, col_idx)
}
refit_matched = np.array([refit_to_discovery[int(x)] for x in refit_raw])

refit_ari = adjusted_rand_score(yv, refit_matched)
refit_nmi = normalized_mutual_info_score(yv, refit_matched)

mode_match_rows = []
for d, v in zip(row_idx, col_idx):
    dist = float(mode_distance[d, v])
    mode_match_rows.append({
        "Discovery_cluster": f"C{d+1}",
        "Validation_refit_cluster": f"C{v+1}",
        "Hamming_mode_distance": dist,
        "Mode_similarity": 1.0 - dist,
    })

mode_matches = pd.DataFrame(mode_match_rows)
mode_matches.to_csv(
    VALIDATION_DIR / "validation_refit_mode_matching.csv",
    index=False,
)

pd.DataFrame([{
    "Selected_k": best_k,
    "Discovery_N": len(Xd),
    "Validation_N": len(Xv),
    "Discovery_Hamming_silhouette": disc_sil,
    "Validation_Hamming_silhouette": val_sil,
    "Discovery_silhouette_N": disc_sil_n,
    "Validation_silhouette_N": val_sil_n,
    "Discovery_validation_JS_divergence": float(
        jensenshannon(disc_prop, val_prop, base=2) ** 2
    ),
    "Discovery_median_normalized_centroid_distance": disc_metrics["median_normalized_distance"],
    "Validation_median_normalized_centroid_distance": val_metrics["median_normalized_distance"],
    "Discovery_median_normalized_margin": disc_metrics["median_normalized_margin"],
    "Validation_median_normalized_margin": val_metrics["median_normalized_margin"],
    "Discovery_tie_rate": disc_metrics["tie_rate"],
    "Validation_tie_rate": val_metrics["tie_rate"],
    "Independent_validation_refit_ARI": float(refit_ari),
    "Independent_validation_refit_NMI": float(refit_nmi),
    "Mean_matched_mode_similarity": float(mode_matches["Mode_similarity"].mean()),
    "Minimum_matched_mode_similarity": float(mode_matches["Mode_similarity"].min()),
}]).to_csv(
    VALIDATION_DIR / "internal_validation_summary.csv",
    index=False,
)


# ============================================================
# 5. MERGE FINAL CLUSTER ASSIGNMENTS WITH CLINICAL DATA
# ============================================================

ref_assign = pd.concat([disc_assign, val_assign], ignore_index=True)

ref_final = (
    ref_matrix[["MERGE_ID"] + features]
    .merge(
        ref_assign[["MERGE_ID", "Cluster"]],
        on="MERGE_ID",
        how="inner",
        validate="one_to_one",
        sort=False,
    )
    .merge(
        clinical_std,
        on="MERGE_ID",
        how="left",
        validate="one_to_one",
        sort=False,
    )
)

cup_final = (
    cup_matrix[["MERGE_ID"] + features]
    .merge(
        cup_assign[["MERGE_ID", "Cluster"]],
        on="MERGE_ID",
        how="inner",
        validate="one_to_one",
        sort=False,
    )
    .merge(
        clinical_std,
        on="MERGE_ID",
        how="left",
        validate="one_to_one",
        sort=False,
    )
)

cluster_order = [f"C{i+1}" for i in range(best_k)]


# ============================================================
# 6. CLINICAL / DEMOGRAPHIC CHARACTERISTICS
# ============================================================

def cluster_characteristics(df, cohort_name):
    rows = []
    for cl in cluster_order:
        q = df[df["Cluster"] == cl].copy()
        age = pd.to_numeric(q["Age"], errors="coerce")
        os_event = pd.to_numeric(q["OS_event"], errors="coerce")
        rows.append({
            "Cohort": cohort_name,
            "Cluster": cl,
            "N": len(q),
            "Age_median": float(age.median()),
            "Age_Q1": float(age.quantile(0.25)),
            "Age_Q3": float(age.quantile(0.75)),
            "Deaths": int(os_event.fillna(0).sum()),
        })
    return pd.DataFrame(rows)

pd.concat(
    [
        cluster_characteristics(ref_final, "REF"),
        cluster_characteristics(cup_final, "CUP"),
    ],
    ignore_index=True,
).to_csv(
    CHAR_DIR / "cluster_characteristics_summary.csv",
    index=False,
)

for cohort_name, df in [("REF", ref_final), ("CUP", cup_final)]:
    for variable in ["Sex", "Race", "Ethnicity", "Sample_type"]:
        pd.crosstab(
            df[variable], df["Cluster"], dropna=False
        ).to_csv(
            CHAR_DIR / f"{cohort_name}_{variable}_by_cluster_counts.csv"
        )


# ============================================================
# 7. GENOMIC CHARACTERIZATION
# ============================================================

alteration_features = [
    f for f in features
    if state_of(f) in {"Mt", "Ad", "Dd"}
]

genomic_rows = []

for feature in alteration_features:
    prev = {}
    diffs = []

    for cl in cluster_order:
        in_cl = ref_final[ref_final["Cluster"] == cl]
        rest = ref_final[ref_final["Cluster"] != cl]
        p_cl = float(in_cl[feature].mean())
        p_rest = float(rest[feature].mean())
        prev[cl] = p_cl
        diffs.append(abs(p_cl - p_rest))

    contingency = pd.crosstab(ref_final["Cluster"], ref_final[feature])
    if contingency.shape[1] >= 2:
        _, p, _, _ = chi2_contingency(contingency)
    else:
        p = np.nan

    genomic_rows.append({
        "Feature": feature,
        "State": state_of(feature),
        "C1_prevalence": prev.get("C1", np.nan),
        "C2_prevalence": prev.get("C2", np.nan),
        "C3_prevalence": prev.get("C3", np.nan),
        "Max_abs_cluster_vs_rest_difference": float(max(diffs)),
        "Chi_square_P": float(p) if np.isfinite(p) else np.nan,
    })

genomic = pd.DataFrame(genomic_rows)
genomic["BH_FDR"] = bh_fdr(genomic["Chi_square_P"].values)
genomic = genomic.sort_values(
    ["Max_abs_cluster_vs_rest_difference", "BH_FDR"],
    ascending=[False, True],
)
genomic.to_csv(
    CHAR_DIR / "genomic_feature_characterization_all.csv",
    index=False,
)

top_genomic = genomic.head(TOP_GENOMIC_FEATURES).copy()
top_genomic.to_csv(
    CHAR_DIR / "top20_genomic_features_REF.csv",
    index=False,
)

cup_top_rows = []
for feature in top_genomic["Feature"]:
    row = {"Feature": feature}
    for cl in cluster_order:
        q = cup_final[cup_final["Cluster"] == cl]
        row[f"{cl}_prevalence"] = float(q[feature].mean())
    cup_top_rows.append(row)

pd.DataFrame(cup_top_rows).to_csv(
    CHAR_DIR / "top20_genomic_features_CUP.csv",
    index=False,
)


# ============================================================
# 8. CANCER-TYPE CHARACTERIZATION
# ============================================================

ref_final["Cancer_type_clean"] = clean_category(ref_final["Cancer_type"])

top_cancer_types = (
    ref_final["Cancer_type_clean"]
    .value_counts(dropna=True)
    .head(TOP_CANCER_TYPES)
    .index
    .tolist()
)

cancer_rows = []
for cancer_type in top_cancer_types:
    indicator = (ref_final["Cancer_type_clean"] == cancer_type).astype(int)
    contingency = pd.crosstab(ref_final["Cluster"], indicator)
    if contingency.shape[1] >= 2:
        _, p, _, _ = chi2_contingency(contingency)
    else:
        p = np.nan

    row = {
        "Cancer_type": cancer_type,
        "Overall_REF_N": int((ref_final["Cancer_type_clean"] == cancer_type).sum()),
        "Overall_REF_prevalence": float((ref_final["Cancer_type_clean"] == cancer_type).mean()),
        "Chi_square_P": float(p) if np.isfinite(p) else np.nan,
    }

    for cl in cluster_order:
        q = ref_final[ref_final["Cluster"] == cl]
        row[f"{cl}_prevalence"] = float(
            (q["Cancer_type_clean"] == cancer_type).mean()
        )

    cancer_rows.append(row)

cancer_table = pd.DataFrame(cancer_rows)
cancer_table["BH_FDR"] = bh_fdr(cancer_table["Chi_square_P"].values)
cancer_table.to_csv(
    CHAR_DIR / "top20_cancer_type_characterization_REF.csv",
    index=False,
)


# ============================================================
# 9. SURVIVAL ANALYSES
# ============================================================

ref_final["Sample_type_clean"] = (
    ref_final["Sample_type"].astype("string").str.strip().str.lower()
)

ref_met = ref_final[
    ref_final["Sample_type_clean"].str.contains("metast", na=False)
].copy()

met_ref_summary = pd.DataFrame([
    survival_summary(ref_met[ref_met["Cluster"] == cl], cl)
    for cl in cluster_order
])

cup_summary = pd.DataFrame([
    survival_summary(cup_final[cup_final["Cluster"] == cl], cl)
    for cl in cluster_order
])

met_ref_summary.to_csv(
    SURV_DIR / "metastatic_REF_cluster_OS_summary.csv",
    index=False,
)
cup_summary.to_csv(
    SURV_DIR / "CUP_cluster_OS_summary.csv",
    index=False,
)

ref_surv = clean_survival(ref_met)
cup_surv = clean_survival(cup_final)

ref_global = multivariate_logrank_test(
    ref_surv["OS_months"],
    ref_surv["Cluster"],
    ref_surv["OS_event"],
)
cup_global = multivariate_logrank_test(
    cup_surv["OS_months"],
    cup_surv["Cluster"],
    cup_surv["OS_event"],
)

pd.DataFrame([
    {"Cohort": "Metastatic REF", "Global_logrank_P": float(ref_global.p_value)},
    {"Cohort": "CUP", "Global_logrank_P": float(cup_global.p_value)},
]).to_csv(
    SURV_DIR / "global_logrank_results.csv",
    index=False,
)

ref_pw = pairwise_logrank(
    {cl: ref_met[ref_met["Cluster"] == cl] for cl in cluster_order},
    "Metastatic REF clusters",
)
cup_pw = pairwise_logrank(
    {cl: cup_final[cup_final["Cluster"] == cl] for cl in cluster_order},
    "CUP clusters",
)

ref_pw.to_csv(SURV_DIR / "metastatic_REF_pairwise_logrank.csv", index=False)
cup_pw.to_csv(SURV_DIR / "CUP_pairwise_logrank.csv", index=False)

matched_rows = []
for cl in cluster_order:
    a = clean_survival(ref_met[ref_met["Cluster"] == cl])
    b = clean_survival(cup_final[cup_final["Cluster"] == cl])
    result = logrank_test(
        a["OS_months"], b["OS_months"],
        event_observed_A=a["OS_event"],
        event_observed_B=b["OS_event"],
    )
    matched_rows.append({
        "Cluster": cl,
        "REF_metastatic_N": len(a),
        "CUP_N": len(b),
        "P_value": float(result.p_value),
    })

matched = pd.DataFrame(matched_rows)
matched["P_Holm"] = holm_adjust(matched["P_value"].values)
matched.to_csv(
    SURV_DIR / "metastatic_REF_vs_CUP_within_cluster_logrank.csv",
    index=False,
)


# ============================================================
# 10. PENALIZED MULTIVARIABLE COX MODELS
# ============================================================

fit_penalized_cox(
    ref_met,
    covariates=["Age", "Sex", "Race", "Ethnicity", "Cancer_type"],
    categorical=["Sex", "Race", "Ethnicity", "Cancer_type"],
    name="metastatic_REF",
)

fit_penalized_cox(
    cup_final,
    covariates=["Age", "Sex", "Race", "Ethnicity"],
    categorical=["Sex", "Race", "Ethnicity"],
    name="CUP",
)


# ============================================================
# 11. THREE-GENE SENSITIVITY ANALYSIS
# ============================================================

three_gene_features = ["TP53-Mt", "CDKN2A-Dd", "CDKN2B-Dd"]
missing_three_gene = [f for f in three_gene_features if f not in features]
if missing_three_gene:
    raise ValueError(
        "Missing required three-gene features: " + ", ".join(missing_three_gene)
    )


def add_gene_groups(df):
    z = df.copy()
    tp53 = z["TP53-Mt"].astype(int).eq(1)
    deletion = (
        z["CDKN2A-Dd"].astype(int).eq(1)
        | z["CDKN2B-Dd"].astype(int).eq(1)
    )

    z["Gene_rule_cluster"] = np.select(
        [deletion, (~deletion & tp53)],
        ["C1", "C2"],
        default="C3",
    )

    z["Gene_group_4"] = np.select(
        [
            (tp53 & ~deletion),
            (~tp53 & deletion),
            (tp53 & deletion),
        ],
        [
            "G1_TP53_only",
            "G2_Deletion_only",
            "G3_Both",
        ],
        default="G4_Neither",
    )

    z["Gene_group_3"] = np.select(
        [
            (tp53 & ~deletion),
            deletion,
        ],
        [
            "G1_TP53_no_deletion",
            "G2_Deletion_regardless_TP53",
        ],
        default="G3_Neither",
    )

    return z


ref_gene = add_gene_groups(ref_final)
cup_gene = add_gene_groups(cup_final)

ref_agreement = float((ref_gene["Gene_rule_cluster"] == ref_gene["Cluster"]).mean())
cup_agreement = float((cup_gene["Gene_rule_cluster"] == cup_gene["Cluster"]).mean())
ref_ari = adjusted_rand_score(ref_gene["Cluster"], ref_gene["Gene_rule_cluster"])
cup_ari = adjusted_rand_score(cup_gene["Cluster"], cup_gene["Gene_rule_cluster"])

pd.DataFrame([
    {
        "Cohort": "REF",
        "N": len(ref_gene),
        "Agreement": ref_agreement,
        "ARI": float(ref_ari),
    },
    {
        "Cohort": "CUP",
        "N": len(cup_gene),
        "Agreement": cup_agreement,
        "ARI": float(cup_ari),
    },
]).to_csv(
    SENS_DIR / "three_gene_rule_agreement.csv",
    index=False,
)

ref_gene_met = ref_gene[
    ref_gene["Sample_type_clean"].str.contains("metast", na=False)
].copy()

for cohort_name, df in [("metastatic_REF", ref_gene_met), ("CUP", cup_gene)]:
    for group_var in ["Gene_group_4", "Gene_group_3"]:
        groups = df[group_var].dropna().unique().tolist()

        pd.DataFrame([
            survival_summary(df[df[group_var] == group], group)
            for group in groups
        ]).to_csv(
            SENS_DIR / f"{cohort_name}_{group_var}_survival_summary.csv",
            index=False,
        )

        surv = clean_survival(df)
        global_result = multivariate_logrank_test(
            surv["OS_months"],
            surv[group_var],
            surv["OS_event"],
        )

        pd.DataFrame([{
            "Cohort": cohort_name,
            "Grouping": group_var,
            "Global_logrank_P": float(global_result.p_value),
        }]).to_csv(
            SENS_DIR / f"{cohort_name}_{group_var}_global_logrank.csv",
            index=False,
        )

        pairwise_logrank(
            {group: df[df[group_var] == group] for group in groups},
            f"{cohort_name}_{group_var}",
        ).to_csv(
            SENS_DIR / f"{cohort_name}_{group_var}_pairwise_logrank.csv",
            index=False,
        )


# ============================================================
# 12. OPTIONAL PCA / t-SNE VISUALIZATION
# ============================================================

def tsne_kwargs():
    kwargs = {
        "n_components": 2,
        "perplexity": TSNE_PERPLEXITY,
        "learning_rate": TSNE_LEARNING_RATE,
        "early_exaggeration": TSNE_EARLY_EXAGGERATION,
        "init": "pca",
        "random_state": SEED,
        "metric": "euclidean",
    }

    if "max_iter" in inspect.signature(TSNE).parameters:
        kwargs["max_iter"] = TSNE_MAX_ITER
    else:
        kwargs["n_iter"] = TSNE_MAX_ITER

    return kwargs


def safe_tsne_silhouette(coords, labels):
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return np.nan

    rng = np.random.default_rng(SEED)
    if len(coords) > SILHOUETTE_SAMPLE_N:
        idx = rng.choice(
            len(coords), size=SILHOUETTE_SAMPLE_N, replace=False
        )
    else:
        idx = np.arange(len(coords))

    return float(
        silhouette_score(coords[idx], labels[idx], metric="euclidean")
    )


if RUN_TSNE:
    pca_rows = []
    max_pca = min(max(PCA_CANDIDATES), Xd.shape[1], len(Xd) - 1)
    candidates = [p for p in PCA_CANDIDATES if p <= max_pca]

    for n_pca in candidates:
        print(f"PCA/t-SNE selection: PCA{n_pca}")

        pca = PCA(n_components=n_pca, random_state=SEED)
        Z = pca.fit_transform(Xd.astype(np.float32))
        tsne = TSNE(**tsne_kwargs())
        Y = tsne.fit_transform(Z)

        pca_rows.append({
            "PCA_components": n_pca,
            "PCA_cumulative_variance": float(pca.explained_variance_ratio_.sum()),
            "TSNE_silhouette": safe_tsne_silhouette(Y, yd),
            "Trustworthiness_k15": float(
                trustworthiness(
                    Z, Y, n_neighbors=TRUST_K, metric="euclidean"
                )
            ),
            "KL_divergence": float(tsne.kl_divergence_),
        })

    pca_metrics = pd.DataFrame(pca_rows)
    pca_ranked = pca_metrics.sort_values(
        ["Trustworthiness_k15", "TSNE_silhouette", "KL_divergence"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    pca_ranked.insert(0, "Rank", np.arange(1, len(pca_ranked) + 1))
    pca_ranked.to_csv(
        TSNE_DIR / "PCA_dimension_selection.csv",
        index=False,
    )

    best_pca = int(pca_ranked.iloc[0]["PCA_components"])
    (TSNE_DIR / "selected_PCA_dimension.txt").write_text(str(best_pca))

    # Use ID maps to keep labels aligned exactly with matrix row order.
    ref_cluster_map = ref_assign.set_index("MERGE_ID")["Cluster"]
    cup_cluster_map = cup_assign.set_index("MERGE_ID")["Cluster"]

    ref_labels_full = ref_matrix["MERGE_ID"].map(ref_cluster_map).values
    cup_labels_full = cup_matrix["MERGE_ID"].map(cup_cluster_map).values

    # REF-only embedding.
    pca_ref = PCA(n_components=best_pca, random_state=SEED)
    Z_ref = pca_ref.fit_transform(X_ref.astype(np.float32))
    tsne_ref = TSNE(**tsne_kwargs())
    Y_ref = tsne_ref.fit_transform(Z_ref)

    pd.DataFrame({
        "MERGE_ID": ref_matrix["MERGE_ID"].values,
        "Cohort": "REF",
        "Cluster": ref_labels_full,
        "TSNE1": Y_ref[:, 0],
        "TSNE2": Y_ref[:, 1],
    }).to_csv(
        TSNE_DIR / "REF_tsne_coordinates.csv",
        index=False,
    )

    # CUP-only embedding.
    pca_cup = PCA(n_components=best_pca, random_state=SEED)
    Z_cup = pca_cup.fit_transform(X_cup.astype(np.float32))
    tsne_cup = TSNE(**tsne_kwargs())
    Y_cup = tsne_cup.fit_transform(Z_cup)

    pd.DataFrame({
        "MERGE_ID": cup_matrix["MERGE_ID"].values,
        "Cohort": "CUP",
        "Cluster": cup_labels_full,
        "TSNE1": Y_cup[:, 0],
        "TSNE2": Y_cup[:, 1],
    }).to_csv(
        TSNE_DIR / "CUP_tsne_coordinates.csv",
        index=False,
    )

    # Shared REF+CUP embedding.
    X_combined = np.vstack([X_ref, X_cup])
    pca_combined = PCA(n_components=best_pca, random_state=SEED)
    Z_combined = pca_combined.fit_transform(X_combined.astype(np.float32))
    tsne_combined = TSNE(**tsne_kwargs())
    Y_combined = tsne_combined.fit_transform(Z_combined)

    pd.DataFrame({
        "MERGE_ID": np.concatenate([
            ref_matrix["MERGE_ID"].values,
            cup_matrix["MERGE_ID"].values,
        ]),
        "Cohort": np.concatenate([
            np.repeat("REF", len(ref_matrix)),
            np.repeat("CUP", len(cup_matrix)),
        ]),
        "Cluster": np.concatenate([
            ref_labels_full,
            cup_labels_full,
        ]),
        "TSNE1": Y_combined[:, 0],
        "TSNE2": Y_combined[:, 1],
    }).to_csv(
        TSNE_DIR / "REF_CUP_combined_tsne_coordinates.csv",
        index=False,
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

summary = [
    "GENOMICS-DRIVEN CUP CLUSTERING — FINAL MANUSCRIPT ANALYSIS",
    "=" * 88,
    "",
    f"REF N: {len(ref_matrix):,}",
    f"CUP N: {len(cup_matrix):,}",
    f"Features: {len(features):,}",
    "",
    f"Discovery N: {len(Xd):,}",
    f"Validation N: {len(Xv):,}",
    f"Selected k: {best_k}",
    f"Discovery Hamming silhouette: {disc_sil:.4f}",
    f"Validation Hamming silhouette: {val_sil:.4f}",
    f"Validation refit ARI: {refit_ari:.4f}",
    f"Validation refit NMI: {refit_nmi:.4f}",
    f"Mean matched mode similarity: {mode_matches['Mode_similarity'].mean():.4f}",
    "",
    f"REF three-gene rule agreement: {100*ref_agreement:.2f}%",
    f"REF three-gene rule ARI: {ref_ari:.4f}",
    f"CUP three-gene rule agreement: {100*cup_agreement:.2f}%",
    f"CUP three-gene rule ARI: {cup_ari:.4f}",
    "",
    f"Output directory: {OUT}",
]

(OUT / "MANUSCRIPT_MODELING_SUMMARY.txt").write_text("\n".join(summary))
print("\n" + "\n".join(summary))
