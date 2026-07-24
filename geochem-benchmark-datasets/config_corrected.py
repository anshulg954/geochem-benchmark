# =============================================================================
# CORRECTED CONFIG — matches the cleaned CSVs in /corrected
# Leakage/ID/junk columns are already REMOVED from the CSVs, so EXCLUDE lists
# are now minimal. New: GROUP_COLUMNS for GroupKFold (never use as features).
# =============================================================================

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
}

# Group keys for leakage-free splits: sklearn.model_selection.GroupKFold.
# These columns MUST be dropped from the feature matrix (they are IDs).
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

# After the cleaning, only group keys remain to exclude from features.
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
}

# Benchmark eligibility flags (TabArena-style criteria)
BENCHMARK_STATUS = {
    "9_Zironc_database_Dataset_3_regression": "EXCLUDE: n=65 (<500 min sample size)",
    "12_AutomaticRock_classification": "CAUTION: TAS Rock_name is deterministically derived "
        "from SiO2 + Na2O + K2O (trivial/derived target). Keep only as a sanity check, "
        "or reframe target (e.g., immobile-element nomenclature).",
    "13-16": "Same 1782 experiments feed all four Jorgenson tasks; do not treat as "
        "four independent datasets when aggregating benchmark scores.",
    "17-20": "Same 850 rows feed all four tasks (Liq pair 17/18, Cpx pair 19/20).",
}
