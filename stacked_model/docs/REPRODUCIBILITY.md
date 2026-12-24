# Reproducibility notes

This document records the current internal workflow and assumptions needed to reproduce the saved model-selection and deployed-stack validation outputs.

## Data input

The configured input file (`EXCEL_FILE` in `src/config.py`) is the shared dataset at the repository root:

```text
../data/cleaned_data.xlsx
```

The configured sheet is `0`. Column names are stripped before feature engineering.

Core columns used by the workflow include:

- `Applied V`
- `Von (ms)`
- `Voff (ms)`
- `Total Von (s)`
- `Total amount of deposition (ppm)`
- `Co selectivity`

Runs with deposition below `FEASIBILITY_THRESHOLD` (0.2942 ppm) are excluded, leaving 190 of the 285 runs. Rows with missing values in required model-specific columns are dropped inside the relevant training or validation function.

## Randomness

The central random seed is configured in `src/config.py` as `RANDOM_SEED`.

Repeated cross-validation uses:

- `CV_FOLDS`
- `CV_REPEATS`
- `RANDOM_SEED`

Candidate generation uses NumPy's `default_rng` initialized from `RANDOM_SEED`.

## Model-selection workflow

Run:

```bash
python scripts/01_validate_models.py
python scripts/02_select_best_gp.py
```

This selects:

- `BEST_MODEL_A_GP`
- `BEST_MODEL_B_GP`
- `BEST_DEPOSITION_GP`

The deposition model is selected from raw-deposition validation rows.

## Deployed-stack workflow

Run:

```bash
python scripts/03_evaluate_deployed_stack_config.py
python scripts/04_compare_validation_folds.py
```

The deployed stack uses:

- `BEST_DEPLOYED_DEPOSITION_GP`
- `BEST_DEPLOYED_SELECTIVITY_GP`

The deployed deposition GP uses raw deposition with the configured inverse method. The selectivity GP uses the Model B selected configuration.

## Recorded validation artifacts

Current key artifact hashes are:

```text
results/validation/validation_summary.xlsx
SHA256 F42ED5C39E9C1902C76BC7BCDAA2D98A29798BF8E1DB0A2003FC1846123C2D4E

results/validation/validation_all_fold_results.xlsx
SHA256 6F4D93BD6F3C6CD6667700A9518677B81E106C146D20DAC632AF48602D4BECF5

results/validation/deployed_stack_config/deployed_stack_summary.xlsx
SHA256 80E1D0A6014B4425907AB7E71518337DB1F2CFFF6AAD47B14F5D6FF49B8E798C

results/validation/validation_per_fold_comparison_summary.xlsx
SHA256 8C54E882C211E609FA933FCB62CF882CD92A3A3CCFE691AC4E2CAA57A6D00CC6
```

Refresh these hashes only after an intentional rerun that changes the saved validation artifacts.
They identify the committed files; because `.xlsx` files store the time they were written, a
rerun produces new hashes even when every value matches, so compare values to check a rerun.


