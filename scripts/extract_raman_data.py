# Extract Raman spectroscopy datasets via the `raman_data` package and write
# them as CSVs into datasets/ so benchmark.py picks them up automatically.
from pathlib import Path
from raman_data import raman_data

CACHE_DIR = "/work/dlclarge1/guptaa-geochem/raman_cache"
DATASETS_DIR = Path(__file__).resolve().parent.parent / "datasets"

# raman_data dataset name -> output CSV stem. Stems keep the "_classification"
# suffix so benchmark.py's detect_task_type_from_filename() routes them
# correctly, and match the keys used in config.py's TARGET_COLUMNS/EXCLUDE_COLUMNS.
DATASETS_TO_EXTRACT = {
    "rruff_mineral_raw": "21_rruff_mineral_raw_classification",
    "rruff_mineral_preprocess": "22_rruff_mineral_preprocess_classification",
    "mlrod": "23_mlrod_classification",
}


def extract_dataset(dataset_name: str, out_stem: str) -> None:
    print(f"\n### Extracting '{dataset_name}' -> {out_stem}.csv ###")
    dataset = raman_data(dataset_name, cache_dir=CACHE_DIR)
    print(dataset.info.metadata)

    df = dataset.to_dataframe(target_idx=0)

    # Where the loader provides human-readable class names (e.g. MLROD), use
    # them instead of the numeric codes to_dataframe() writes by default.
    if dataset.target_names and isinstance(dataset.target_names[0], str):
        df["target"] = df["target"].astype(int).map(dict(enumerate(dataset.target_names)))

    out_path = DATASETS_DIR / f"{out_stem}.csv"
    df.to_csv(out_path, index=False)
    print(f"  Saved {df.shape[0]} rows x {df.shape[1]} cols -> {out_path}")


if __name__ == "__main__":
    for name, stem in DATASETS_TO_EXTRACT.items():
        extract_dataset(name, stem)
