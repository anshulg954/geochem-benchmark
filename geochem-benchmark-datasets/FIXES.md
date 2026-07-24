# Corrections Applied to geochem-benchmark Datasets

All cleaned files keep the same names as the originals. Leakage/ID/junk columns are
physically removed; group keys are appended as `group_*` columns (use for GroupKFold,
never as features).

| # | Dataset | Fixes applied | Rows: before → after |
|---|---|---|---|
| 1 | TE_Data | **Dropped `Deposit style`** (100% deterministic of `Label`). **`Deposit` was also leaky** (73 deposit names, each maps to exactly one Label) — your config missed it; renamed to `group_deposit` for grouped splits. | 3632 → 3632 |
| 2 | Labelled Major | No changes needed. | 2089 → 2089 |
| 3 | Labelled Trace | CSV unchanged. **Config bug fixed:** `EXCLUDE` listed `TRUE_VALUE`, which is the *target*. | 872 → 872 |
| 4 | Zircon trace | Stripped whitespace in headers (`' Mn'`). Coerced non-numeric junk to NaN (`>75`, `73.50–74.37`, `68-70` in SiO2; 17 cells in Y, Lu, etc.). **Dropped `SiO2`** — it is whole-rock SiO2, and rock names are *defined* by SiO2 (Granite≈71, Gabbro≈50 wt%): target leakage. Dropped 12 features with >90% missing (Be, Na, S, Cl, K, V, Cr, Mn, Ga, Mo, Sn, Ba). Dropped 3 duplicate rows, 1 more after column removal. Added `group_ref` (77 studies). | 7999 → 7995 |
| 5 | MORB water | No changes needed. | 1467 → 1467 |
| 6 | Volcano rock | Dropped 5 duplicate rows and the `Ciatations` column. Removed micro-classes Latite (n=5) and Foidite (n=3) — too few for stratified CV. | 8080 → 8067 |
| 7 | Zircon age DS1 | Renamed footnote-artifact columns `1Th→Th, 1U→U, 2Eu/Eu*→Eu/Eu*, 2Ce/Ce*→Ce/Ce*`. Dropped `References/Type/Detail`; 2 duplicate rows. Added `group_ref` (131 studies). Note: `Type` had inconsistent casing (S-TYPE/s-type). | 6032 → 6030 |
| 8 | Zircon age DS2 | Same renames; dropped `References/Sample name`; added `group_ref`. | 733 → 733 |
| 9 | Zircon age DS3 | Same cleaning, **but n=65 → flagged EXCLUDE from benchmark** (far below the 500-sample TabArena minimum). | 65 → 65 |
| 10 | Zircon age DS4 | Same renames; dropped the three reference/name columns; added `group_ref`. | 666 → 666 |
| 11 | Lubbers23 tephra | **Config typos fixed:** `Al2O3std, FeOTTstd, MnOOstd, MgOOstd, CaOOstd, Na2OOstd, K2OOstd, P2O5std, Clstd, Totalstd` don't exist — real names are `Al2O3_std, FeOT_std, …, Total_std`, so 12 uncertainty columns were silently kept as features. All 45 `_std`/`Si_std%`/`Total`/`Total_std` columns now removed. **`eruption` was not excluded** — near-ID for `volcano`; renamed to `group_eruption` (66 eruptions). | 1718 → 1718 |
| 12 | AutomaticRock (TAS) | Dropped derived columns `Na2O+K2O` and `Na2O+K2O/SiO2` (functions of other features) and 54 duplicate rows. **Warning:** the target itself is deterministic — TAS class = f(SiO2, Na2O+K2O) — so any decent model will approach 100%; not a genuine benchmark task (TabArena "trivial task" exclusion). | 67180 → 67126 |
| 13–16 | Jorgenson cpx/liq | Dropped `Total_Cpx`/`Total_Liq`. Removed exact duplicates (109/10/15/114 rows). **Added `group_experiment`:** rows in the P- and T-files are row-aligned, so each unique (P, T) pair = one experiment (811 groups for 1782 rows). Random k-fold leaks experiments across train/test; use GroupKFold. | 1782 → 1673–1772 |
| 17–20 | ML thermobarometry | Same treatment: duplicates removed (29/29/24/24), `group_experiment` from aligned (P_GPa, T_K) pairs — 510 groups per 850 rows. H2O retained as a feature in 17/18 (~15% missing kept as NaN). | 850 → 821–826 |

## Cross-cutting notes
- Datasets 13–16 are one experimental compilation posed as four tasks; 17–20 likewise (Liq pair 17/18, Cpx pair 19/20). Don't count them as 8 independent datasets in aggregate scores.
- Datasets 2, 3, 5, 6, 12 ship no usable group key; report their scores as optimistic upper bounds (analyses from the same sample/locality can still straddle splits).
- Report both random-CV and grouped-CV results — the gap between them is your leakage estimate.
