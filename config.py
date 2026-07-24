"""
Benchmark configuration — CORRECTED version.

Supersedes the original config.py (preserved as config_legacy.py), which had
two live leakage bugs: TE_Data's `Deposit` column (73 deposits, each mapping
deterministically to one Label) was never excluded, and zircon_trace's `SiO2`
column (which several rock names are defined by) was never excluded either.
Both are fixed in the cleaned CSVs under geochem-benchmark-datasets/, which
this config is written to match. See geochem-benchmark-datasets/FIXES.md for
the full list of corrections applied to each dataset.

TARGET_COLUMNS
    Maps dataset -> target column name.

GROUP_COLUMNS
    Maps dataset -> group-key column name, for GroupKFold/StratifiedGroupKFold.
    Present only for datasets with a real, non-random group structure
    (shared experiment, reference/study, deposit, or eruption). Datasets
    without an entry here have no usable group key in the file; their scores
    should be treated as optimistic upper bounds (random-CV only).

EXCLUDE_COLUMNS
    Maps dataset -> list of FEATURE columns to drop before training. Group
    key columns are listed here too so they never leak into the model as a
    feature.

BENCHMARK_STATUS
    Maps dataset (or a family of datasets) -> a caution/exclusion note.
    Values starting with "EXCLUDE" cause the dataset to be skipped entirely
    by the benchmark. Other values are advisory and are carried into the
    big-table output.
"""

# ---------------------------------------------------------------------------
# Target column per dataset
# ---------------------------------------------------------------------------
TARGET_COLUMNS = {
    # Classification
    "1_TE_Data_classification": "Label",
    "2_Labelled_dataset_MajorI_classification": "TRUE_VALUE",
    "3_Labelled_dataset_Trace_classification": "TRUE_VALUE",
    "4_zircon_trace_classification": "Rock_Name",
    "6_Volcano_Rock_classification": "Rock Type",
    "11_Lubbers23_major_trace_volcano_classification": "volcano",
    "12_AutomaticRock_classification": "Rock_name",
    # Regression
    "5_water_prediction_regression": "H2O",
    "7_Zironc_database_Dataset_1_regression": "Age (Ma)",
    "8_Zironc_database_Dataset_2_regression": "Age (Ma)",
    "9_Zironc_database_Dataset_3_regression": "Age (Ma)",
    "10_Zironc_database_Dataset_4_regression": "Age (Ma)",
    "13_Jorgenson_Liq_regression": "P_kbar",
    "14_Jorgenson_Pressure_Cpx_regression": "P_kbar",
    "15_Jorgenson_Temp_Cpx_regression": "T_C",
    "16_Jorgenson_Temp_Liq_regression": "T_C",
    "17_Pressure_Liq_regression": "P_GPa",
    "18_Temp_Liq_regression": "T_K",
    "19_Pressure_Cpx_regression": "P_GPa",
    "20_Temp_Cpx_regression": "T_K",

    # Spectral track (Raman) — NOT part of the core compositional benchmark.
    # Run separately against geochem-benchmark-datasets-spectral/: raw
    # spectral channels are a different modality (borderline non-tabular per
    # TabArena criterion 3), and MLROD is BY-NC licensed. See Geochemreport.md.
    "21_rruff_mineral_raw_classification": "target",
    "22_rruff_mineral_preprocess_classification": "target",
    "23_mlrod_classification": "target",
}

# ---------------------------------------------------------------------------
# Group keys for leakage-free splits (GroupKFold / StratifiedGroupKFold).
# These columns are ALSO listed in EXCLUDE_COLUMNS below so they never enter
# the feature matrix; benchmark.py additionally enforces this defensively
# even if a future edit here forgets to mirror it in EXCLUDE_COLUMNS.
# ---------------------------------------------------------------------------
GROUP_COLUMNS = {
    "1_TE_Data_classification": "group_deposit",        # 73 deposits; deposit -> Label is deterministic
    "4_zircon_trace_classification": "group_ref",       # 77 source studies
    "7_Zironc_database_Dataset_1_regression": "group_ref",
    "8_Zironc_database_Dataset_2_regression": "group_ref",
    "9_Zironc_database_Dataset_3_regression": "group_ref",
    "10_Zironc_database_Dataset_4_regression": "group_ref",
    "11_Lubbers23_major_trace_volcano_classification": "group_eruption",  # 66 eruptions
    "13_Jorgenson_Liq_regression": "group_experiment",  # (P,T) pair = one experiment; 811 groups
    "14_Jorgenson_Pressure_Cpx_regression": "group_experiment",
    "15_Jorgenson_Temp_Cpx_regression": "group_experiment",
    "16_Jorgenson_Temp_Liq_regression": "group_experiment",
    "17_Pressure_Liq_regression": "group_experiment",   # 510 groups
    "18_Temp_Liq_regression": "group_experiment",
    "19_Pressure_Cpx_regression": "group_experiment",
    "20_Temp_Cpx_regression": "group_experiment",
    # 2, 3, 5, 6, 12: no group key available in the file -> random stratified
    # splits only; treat published scores as upper bounds.
}

# ---------------------------------------------------------------------------
# Feature columns to exclude per dataset ([] -> exclude nothing)
# ---------------------------------------------------------------------------
EXCLUDE_COLUMNS = {
    "1_TE_Data_classification": ["group_deposit"],
    "2_Labelled_dataset_MajorI_classification": [],
    "3_Labelled_dataset_Trace_classification": [],       # FIX: was ["TRUE_VALUE"] (the target!)
    "4_zircon_trace_classification": ["group_ref"],
    "6_Volcano_Rock_classification": [],                 # 'Ciatations' already removed from CSV
    "11_Lubbers23_major_trace_volcano_classification": ["group_eruption"],  # all *_std/Total removed
    "12_AutomaticRock_classification": [],               # derived Na2O+K2O cols removed from CSV
    "5_water_prediction_regression": [],
    "7_Zironc_database_Dataset_1_regression": ["group_ref"],
    "8_Zironc_database_Dataset_2_regression": ["group_ref"],
    "9_Zironc_database_Dataset_3_regression": ["group_ref"],
    "10_Zironc_database_Dataset_4_regression": ["group_ref"],
    "13_Jorgenson_Liq_regression": ["group_experiment"],  # Total_Liq removed from CSV
    "14_Jorgenson_Pressure_Cpx_regression": ["group_experiment"],
    "15_Jorgenson_Temp_Cpx_regression": ["group_experiment"],
    "16_Jorgenson_Temp_Liq_regression": ["group_experiment"],
    "17_Pressure_Liq_regression": ["group_experiment"],
    "18_Temp_Liq_regression": ["group_experiment"],
    "19_Pressure_Cpx_regression": ["group_experiment"],
    "20_Temp_Cpx_regression": ["group_experiment"],

    # Spectral track (Raman)
    "21_rruff_mineral_raw_classification": [],
    "22_rruff_mineral_preprocess_classification": [],
    "23_mlrod_classification": [],
}

# ---------------------------------------------------------------------------
# Benchmark eligibility flags (TabArena-style criteria).
# Values starting with "EXCLUDE" are skipped by benchmark.py entirely.
# ---------------------------------------------------------------------------
BENCHMARK_STATUS = {
    # "9_Zironc_database_Dataset_3_regression": "EXCLUDE: n=65 (<500 min sample size)",
    "12_AutomaticRock_classification": "CAUTION: TAS Rock_name is deterministically derived "
        "from SiO2 + Na2O + K2O (trivial/derived target). Keep only as a sanity check, "
        "or reframe target (e.g., immobile-element nomenclature).",
    "13-16": "Same 1782 experiments feed all four Jorgenson tasks; do not treat as "
        "four independent datasets when aggregating benchmark scores.",
    "17-20": "Same 850 rows feed all four tasks (Liq pair 17/18, Cpx pair 19/20).",

    # Spectral track (Raman) — advisory only, not excluded (run separately).
    "21_rruff_mineral_raw_classification": "CAUTION: 257 classes after rare-class "
        "filtering; TabPFN2.5/3.0 wrap with ManyClassClassifier at this cardinality, "
        "which is very slow (a prior full run stalled >23h on this dataset alone). "
        "Consider capping models for this track.",
    "22_rruff_mineral_preprocess_classification": "CAUTION: high class cardinality, "
        "same TabPFN many-class slowdown risk as dataset 21.",
    "23_mlrod_classification": "CAUTION: MLROD is CC BY-NC licensed — do not "
        "redistribute/publish results derived from it without checking license terms. "
        "Also large (130k spectra, 16 classes); check runtime budget.",
}
