# Model 2: Deployed stacked mechanistic model (DSMM)

This directory contains Model 2 of [PulseBO](../README.md): a scientific Python workflow for modeling cobalt/nickel separation experiments using pulsed electrodeposition features, Gaussian-process regression, and Bayesian-optimization candidate scoring. A deposition GP predicts deposition from the pulse parameters, and that prediction is fed into the selectivity GP (the deployed stack).


## Directory layout

```text
src/          Shared Python modules for features, models, validation, plotting, and BO logic
scripts/      Command-line entry points for validation, configuration selection, plotting, and candidates
results/      Generated validation outputs, candidate tables, and figures
tests/        Characterization tests for current behavior
docs/         Reproducibility notes
```

The input data is the shared repository dataset, `../data/cleaned_data.xlsx` (see Data Configuration).

## Environment

Model 2 pins different library versions from Model 1 (`pulse_bo`), so give it its own environment. From this directory:

```bash
python -m venv .venv
source .venv/bin/activate          # Linux/Mac
# .\.venv\Scripts\Activate.ps1     # Windows PowerShell
python -m pip install -r requirements.txt
```

The workflow was developed on Windows with Excel files read through `openpyxl`; the commands below work on any OS.

## Data Configuration

All scripts read the shared repository dataset through `src/data.py`. The paths,
column names, and feasibility threshold are configured in `src/config.py`:

```text
workbook            ../data/cleaned_data.xlsx   (285 runs)
deposition column   Total amount of deposition (ppm)
target column       Co selectivity
threshold           0.2942 ppm  (equivalent to 5e-9 mol)
```

Models are trained on the 190 runs at or above the deposition threshold.
Feasibility is defined by that threshold rather than by a missing selectivity
value: the shared dataset reports a selectivity number for every run, including
sub-threshold runs where that number is not physically meaningful, so a
null-based filter would silently train on all 285 rows.

Deposition MAE and RMSE are therefore reported in ppm. R2 is unaffected by the
choice of deposition units.

Change these values only when intentionally starting a new scientific run.

## Main Workflow

Run the core reproducibility workflow in this order:

```bash
python scripts/01_validate_models.py
python scripts/02_select_best_gp.py
python scripts/03_evaluate_deployed_stack_config.py
python scripts/04_compare_validation_folds.py
```

The default validation run selects component models only:

- Model A: controls-only selectivity GP
- Model B: controls plus measured-deposition selectivity GP
- deposition GP trained and validated on raw deposition

The deployed stack is evaluated separately with:

- deposition GP configuration from `BEST_DEPOSITION_GP`
- raw deposition target transform
- selectivity GP configuration from `BEST_MODEL_B_GP`

Run the old stacked-kernel grid only as an explicit diagnostic:

```bash
python scripts/01_validate_models.py --include-stack-grid
```

## Routine Retraining

For routine BO updates after adding new completed experiments, keep the deployed
GP configurations in `src/validated_gp_config.py` fixed and refit the deployed
stack on the updated dataset. Do not rerun model selection unless the goal is
to intentionally revalidate kernels and hyperparameters.

Routine update:

```bash
python scripts/03_evaluate_deployed_stack_config.py
python scripts/04_compare_validation_folds.py
python scripts/05_run_bo_candidates.py
```

Architecture revalidation:

```bash
python scripts/01_validate_models.py
python scripts/02_select_best_gp.py
python scripts/03_evaluate_deployed_stack_config.py
python scripts/04_compare_validation_folds.py
python scripts/05_run_bo_candidates.py
```

`scripts/01_validate_models.py` and `scripts/02_select_best_gp.py` may change
the selected kernel, `alpha`, restart settings, and deployed-stack
configuration. Use them only when changing or revalidating the model-selection
basis, not for ordinary retraining after a new experimental batch.

## Analyses

```bash
python scripts/05_run_bo_candidates.py
python scripts/06_baseline_comparison.py
python scripts/07_ablation_tests.py
python scripts/08_monte_carlo_error_propagation.py
python scripts/09_bootstrap_error_propagation.py
python scripts/10_make_plots.py
python scripts/11_plot_deployed_stack_parity.py
python scripts/12_check_validation_outputs.py
```

Deposition-uncertainty propagation is reported from the Monte Carlo analysis
(`08`, results in `results/validation/monte_carlo_error_propagation/`); `09` is
the earlier nested-bootstrap variant.


## Tests

The tests are characterization tests. They are intended to protect current scientific behavior, not redefine it.

```bash
python -m unittest discover -s tests
```

For reviewer-facing checks that do not modify scientific outputs, run:

```bash
python -m compileall -q src scripts tests
python scripts/12_check_validation_outputs.py
```
