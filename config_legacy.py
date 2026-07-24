"""
Benchmark configuration.

Keys are dataset names matched by the benchmark script as either the CSV file
*stem* (e.g. "5_water_prediction_regression") or the full file name
(e.g. "5_water_prediction_regression.csv"). The stems below match your files.

TARGET_COLUMNS
    Maps dataset -> target column name.
    * Fill in the target column for each dataset.
    * Leaving a value as None (or omitting the key) makes the script fall back
      to the LAST column of the CSV, which was the original default behaviour.

EXCLUDE_COLUMNS
    Maps dataset -> list of FEATURE columns to drop before training.
    * Use for IDs, coordinates, sample names, leakage-prone columns, etc.
    * An empty list means "exclude nothing".
    * A single column may be given as a plain string instead of a list.
    * Columns listed here but absent from a given CSV are skipped with a warning
      (they won't crash the run). The target column is never affected.
"""

# ---------------------------------------------------------------------------
# Target column per dataset  (None -> use last column)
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

    # Raman spectroscopy (extracted via scripts/extract_raman_data.py)
    "21_rruff_mineral_raw_classification": "target",
    "22_rruff_mineral_preprocess_classification": "target",
    "23_mlrod_classification": "target",
}

# ---------------------------------------------------------------------------
# Feature columns to exclude per dataset  ([] -> exclude nothing)
# ---------------------------------------------------------------------------
EXCLUDE_COLUMNS = {
    # Classification
    "1_TE_Data_classification": ["Deposit style"],
    "2_Labelled_dataset_MajorI_classification": [],
    "3_Labelled_dataset_Trace_classification": ["TRUE_VALUE"],
    "4_zircon_trace_classification": ["Ref", "Author", "Desritpion_paper", "Locality",  "Country", "Sample_id", "Methods", "Label1", "Label2", "Label3", "Volcanic_plutonic"],
    "6_Volcano_Rock_classification": ["Ciatations"],
    "11_Lubbers23_major_trace_volcano_classification": ["Si_std%", "7Li_std", "31P_std", "43Ca_std", "45Sc_std", "47Ti_std", "51V_std", "55Mn_std", "65Cu_std", "66Zn_std", "85Rb_std", "88Sr_std", "89Y_std", "90Zr_std", "93Nb_std", "133Cs_std", "137Ba_std", "139La_std", "140Ce_std", "141Pr_std", "146Nd_std", "147Sm_std", "153Eu_std", "157Gd_std", "163Dy_std", "166Er_std", "172Yb_std", "178Hf_std", "181Ta_std", "208Pb_std", "232Th_std", "238U_std", "Total", "SiO2_std", "TiO2_std", "Al2O3std", "FeOTTstd", "MnOOstd", "MgOOstd", "CaOOstd", "Na2OOstd", "K2OOstd", "P2O5std", "Clstd", "Totalstd"],
    "12_AutomaticRock_classification": [],

    # Regression
    "5_water_prediction_regression": [],
    "7_Zironc_database_Dataset_1_regression": ["References", "Detail", "Type"],
    "8_Zironc_database_Dataset_2_regression": ["References", "Sample name"],
    "9_Zironc_database_Dataset_3_regression": ["References", "Sample name"],
    "10_Zironc_database_Dataset_4_regression": ["Trace element reference", "Age reference", "Sample Name"],
    "13_Jorgenson_Liq_regression": ["Total_Liq"],
    "14_Jorgenson_Pressure_Cpx_regression": ["Total_Cpx"],
    "15_Jorgenson_Temp_Cpx_regression": ["Total_Cpx"],
    "16_Jorgenson_Temp_Liq_regression": ["Total_Liq"],
    "17_Pressure_Liq_regression": [],
    "18_Temp_Liq_regression": [],
    "19_Pressure_Cpx_regression": [],
    "20_Temp_Cpx_regression": [],

    # Raman spectroscopy (extracted via scripts/extract_raman_data.py)
    "21_rruff_mineral_raw_classification": [],
    "22_rruff_mineral_preprocess_classification": [],
    "23_mlrod_classification": [],

}
