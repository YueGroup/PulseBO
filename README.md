# Dissolution-Driven Interfacial Memory Enables Selective Cobalt and Nickel Separation

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Code and computational data accompanying *Dissolution-Driven Interfacial Memory Enables Selective Cobalt and Nickel Separation* (Mondal, Jeon, Yang *et al.*, 2026). The paper recovers Co from Co/Ni mixtures with a programmed, repetitively pulsed deposition–dissolution waveform. This repository (PulseBO) contains the machine-learning workflows used to map and optimize that waveform, density functional theory (DFT) data on Co(II)/Ni(II) coordination with boric acid and borate, and molecular dynamics (MD) input files and analysis scripts for the hydration structure of Co(II) and Ni(II) under applied electric fields.

The repository includes three complementary components:

### 1. AI-Driven Experimental Design (PulseBO)

Two independently developed Gaussian-process (GP) workflows for **cobalt selectivity** (Figure 2F–H and Supplementary Note 1 of the paper). Both are trained on the same 285-run dataset with the same deposition-feasibility threshold, but they use deposition differently and are built on different engineered features (see [Method Overview](#-method-overview)):

1. **Model 1 — Constrained Bayesian optimization** (`pulse_bo/`): a selectivity GP and a deposition GP drive a batch-BO loop that recommends the next experiments, treating deposition as a feasibility *constraint*.
2. **Model 2 — Deployed stacked mechanistic model (DSMM)** (`stacked_model/`): a deposition GP's prediction is fed in as an *input* to the selectivity GP, giving a selectivity predictor that can be used before an experiment is run. Model 2 scores its own candidate experiments with this stacked model.

### 2. Density Functional Theory (DFT)

DFT calculation data are provided in the `dft_data/` directory. The dataset contains calculations of Ni(II) and Co(II) interactions with boric acid and borate species and is used to investigate the thermodynamics of metal–borate coordination (Figure 3C, Supplementary Note 3 and Supplementary Figure 15 of the paper), providing mechanistic insights into selective cobalt and nickel electrodeposition.

### 3. Molecular Dynamics (MD)

The `rdf_analysis/` directory contains MD simulation input files and analysis scripts for investigating the hydration structures of Ni(II) and Co(II) in SPC/E water under different E-field strengths. The analysis includes metal–water oxygen radial distribution functions (RDFs), first-shell coordination numbers (CNs), and changes in hydration-shell structure.

## 🎯 Key Features

**Model 1 — Constrained Bayesian optimization**

- **Dual-GP, feasibility-aware surrogate**: a selectivity GP trained on feasible runs only, and a deposition GP trained on every run to learn where deposition fails.
- **Constrained Expected Improvement**: candidates are ranked by `CEI = EI × P(feasible)`, coupling the two GPs so exploration is penalized where deposition is likely to fall short.
- **Two-phase candidate generation**: a Sobol quasi-random sweep followed by L-BFGS-B refinement over the continuous pulse parameters, per voltage on a discrete grid.
- **Diverse explore/exploit batches**: greedy selection with a minimum normalised-distance filter and a guard that reallocates explore slots when the pool is prior-dominated (no data nearby).
- **Model diagnostics**: repeated k-fold cross-validation with calibration metrics (90% coverage, NLPD), a length-scale audit that flags effectively-ignored features, and out-of-fold parity plots.

**Model 2 — Deployed stacked mechanistic model (DSMM)**

- **Stacked predictor**: a deposition GP's prediction is added as an input feature to the selectivity GP, so it stays usable *before* an experiment is run (unlike a model that needs measured deposition).
- **Benchmarked**: compared against a controls-only selectivity GP and a measured-deposition reference model to isolate how much deposition information helps.
- **Uncertainty propagation**: the deposition GP's posterior uncertainty is carried into the selectivity prediction by Monte Carlo sampling.
- **Composite candidate scoring**: candidates are ranked by predicted selectivity, an upper confidence bound and expected improvement, with a penalty on deposition uncertainty, then filtered for diversity.

## 📋 Requirements

### System Requirements

- **OS**: Linux / macOS / Windows (CPU only — no GPU required)
- **Memory**: 4 GB+ RAM
- **Runtime**: the Model 1 cross-validation grid fits many GPs and can take tens of minutes on a laptop; candidate generation adds a few minutes.

### Software Dependencies

- Python 3.10+
- NumPy, pandas, SciPy
- scikit-learn 1.3+ (Gaussian processes)
- openpyxl (Excel IO)
- matplotlib, seaborn (plotting)

The Model 1 pins need Python 3.11 or 3.12. Model 1 and Model 2 pin different library versions (Model 1 uses NumPy 1.26 and scikit-learn 1.9, Model 2 uses NumPy 2.2 and scikit-learn 1.7; see `requirements.txt` and `stacked_model/requirements.txt`), so install each in its own environment.

## 🛠️ Installation

### Model 1 — Quick Start with Poetry

```bash
# Clone the repository
git clone https://github.com/YueGroup/PulseBO.git
cd PulseBO

# Install Poetry if not already installed
curl -sSL https://install.python-poetry.org | python3 -

# Install dependencies (registers the pulse-bo-* console scripts)
poetry install

# Activate the virtual environment (Poetry 2.x; or prefix commands with `poetry run`)
eval $(poetry env activate)
```

### Model 1 — Alternative: pip + pinned requirements

```bash
python -m venv pulsebo_env             # Python 3.11 or 3.12
source pulsebo_env/bin/activate        # Linux/Mac
# pulsebo_env\Scripts\activate         # Windows PowerShell

pip install -r requirements.txt        # exact, pinned versions
pip install -e .                       # editable install of the pulse_bo package
```

### Model 2

From the repository root:

```bash
cd stacked_model
python -m venv .venv
source .venv/bin/activate              # Linux/Mac
# .\.venv\Scripts\Activate.ps1         # Windows PowerShell

pip install -r requirements.txt        # exact, pinned versions
```

### Reproducibility

Dependencies are pinned to exact versions so results don't drift between library
releases: for Model 1, Poetry users get this from the committed `poetry.lock` and
pip users from `requirements.txt`; Model 2 is pinned in
`stacked_model/requirements.txt`. To reproduce the **published** numbers exactly,
install from these pinned files rather than the version ranges in `pyproject.toml`,
and use Python 3.11 or 3.12 for Model 1 (on Python 3.10, Poetry falls back to
scikit-learn 1.7.2 instead of 1.9.0).
If you re-run the analysis in a different environment, regenerate the pins
(`poetry lock`, or `pip freeze > requirements.txt`) so they match the environment
that produced your results.

## 📂 Project Structure

```
PulseBO/
├── pulse_bo/                     # Model 1: constrained-BO package
│   ├── config.py                 # All constants: columns, bounds, thresholds, CV/BO settings
│   ├── data/                     # Data loading and feature engineering
│   │   ├── parse.py              # Raw workbook -> single clean sheet (column-alias handling)
│   │   └── features.py           # Pulse-shape features, dataset extraction, scaling
│   ├── models/                   # Gaussian-process models
│   │   ├── gp.py                 # Kernels, GP construction, final fitting
│   │   └── evaluation.py         # Repeated k-fold CV, calibration, length-scale audit
│   ├── optimization/             # Constrained Bayesian optimization
│   │   ├── acquisition.py        # EI, probability of feasibility, CEI, UCB
│   │   ├── candidates.py         # Two-phase Sobol + L-BFGS-B candidate generation
│   │   └── batch.py              # Explore/exploit batch selection with diversity filter
│   ├── plotting.py               # Out-of-fold selectivity parity plot
│   ├── pipeline.py               # End-to-end workflow (CV -> fit -> candidates -> batch)
│   └── cli.py                    # pulse-bo-parse / pulse-bo-run / pulse-bo-parity
├── stacked_model/                # Model 2: stacked deposition -> selectivity workflow
│   ├── src/                      # Features, GP models, validation, BO scoring
│   ├── scripts/                  # Numbered entry points (01-12)
│   ├── results/                  # Validation, Monte Carlo, baseline, ablation and candidate outputs
│   ├── tests/                    # Characterization tests
│   ├── docs/REPRODUCIBILITY.md   # Seeds, configurations and recorded artifact hashes
│   └── requirements.txt          # Pinned Model 2 dependencies
├── data/
│   ├── cleaned_data.xlsx         # Shared 285-run dataset consumed by both models
│   └── raw_example_v6.xlsx       # Example raw multi-sheet workbook for the parser
├── experiments/                  # Reproducible runs that accompany the paper
│   └── v6_batch/                 # Reruns the Model 1 workflow on data/cleaned_data.xlsx
├── results/                      # Committed Model 1 outputs (CV grids, length scales, batch, run log, parity plot)
├── dft_data/                     # ORCA DFT calculations of Co(II)/Ni(II)-boric acid/borate complexes
├── rdf_analysis/                 # LAMMPS MD inputs and RDF/coordination-number analysis scripts
├── pyproject.toml, poetry.lock   # Model 1 packaging (Poetry)
├── requirements.txt              # Pinned Model 1 dependencies
└── LICENSE
```

## 🔬 Method Overview

### Notation

The data files and code predate the paper's notation. Column names map to the paper's symbols as follows:

| Column                                        | Paper                       | Meaning                                                                          |
| --------------------------------------------- | --------------------------- | -------------------------------------------------------------------------------- |
| `Applied V`                                   | E<sub>deposition</sub>      | Deposition potential (V vs Ag/AgCl)                                              |
| `Von (ms)`                                    | t<sub>deposition</sub>      | Length of each cathodic deposition pulse                                         |
| `Voff (ms)`                                   | t<sub>dissolution</sub>     | Length of each anodic dissolution pulse, held at E<sub>dissolution</sub> = 0 V   |
| `Total Von (s)`, `Total Von (ms)`             | n × t<sub>deposition</sub>  | Total deposition time; n is the number of deposition–dissolution cycles          |
| `Co selectivity`                              | Co selectivity              | Co fraction of the deposited metal, Co/(Co + Ni), in %                           |
| `Total amount of deposition (ppm)`, `(moles)` | —                           | Total metal deposited                                                            |

The "off" period in the code is therefore the dissolution pulse, not an open-circuit rest. Raw sheets that use a non-zero dissolution potential (`V_stripping (V)` ≠ 0) are excluded by the parser, since neither model has a dissolution-potential feature.

A run is **feasible** if its total deposition is at least 0.2942 ppm (5.00 × 10⁻⁹ mol); 190 of the 285 runs in `data/cleaned_data.xlsx` meet this. The threshold is `DEP_BAD_THRESH` in `pulse_bo/config.py` and `FEASIBILITY_THRESHOLD` in `stacked_model/src/config.py`.

### Model comparison

Both models are GPs evaluated by five-fold cross-validation repeated ten times (50 folds). They differ in their engineered features and in how they use deposition:

|              | Model 1                                                                                                                                                  | Model 2                                                                                                             |
| ------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| Features     | E<sub>deposition</sub>, duty cycle t<sub>dep</sub>/(t<sub>dep</sub> + t<sub>dis</sub>), period t<sub>dep</sub> + t<sub>dis</sub>, total deposition time | E<sub>deposition</sub>, t<sub>dissolution</sub>, \|E<sub>deposition</sub>\| × t<sub>deposition</sub>, cycle count n |
| Deposition   | Feasibility constraint                                                                                                                                   | Predicted, then used as an input to the selectivity GP                                                              |
| Training set | Selectivity GP: feasible runs; deposition GP: all runs                                                                                                   | Feasible runs                                                                                                       |
| Acquisition  | Constrained Expected Improvement                                                                                                                         | Composite score (below)                                                                                             |

### Model 1 — Constrained Bayesian optimization

The selectivity GP is fit on feasible runs only, while the deposition GP is fit on all runs so it can predict the feasibility probability of untested conditions. Each candidate is scored by **Constrained Expected Improvement**:

```
CEI(x) = EI_selectivity(x) × P(deposition(x) ≥ threshold)
```

Candidates are generated per voltage (0.1 V grid from −1.5 to −0.9 V) by a Sobol sweep refined with L-BFGS-B, then a batch is assembled from the highest-CEI (exploit) and highest-uncertainty (explore) points under a diversity filter.

### Model 2 — Deployed stacked mechanistic model (DSMM)

Rather than using deposition as a constraint, this model uses it as information. A deposition GP predicts total deposition from the pulse parameters, and that prediction is added as an input to the selectivity GP (a stacked model). Because it relies on *predicted* rather than *measured* deposition, it can be applied prospectively. It is benchmarked against a controls-only selectivity GP and a measured-deposition reference model, and the deposition GP's posterior uncertainty is propagated into the selectivity prediction by Monte Carlo sampling (2,000 draws per held-out run).

Candidates are drawn globally and as local perturbations around the best observed run; physically invalid and already-tested settings are removed, and the rest are scored by

```
score(x) = 0.55·μ_sel(x) + 0.20·UCB(x) + 0.20·EI(x) − 0.05·σ_dep(x)    (each term min–max scaled over the candidate pool)
```

before a diversity filter picks the batch (`stacked_model/src/BO/acquisition.py`).

## 🚀 Usage

### Model 1

The workflow has three steps; paths default to `data/cleaned_data.xlsx` and `results/`, and can be overridden with flags.

```bash
# 1. (Optional) Clean a raw experiment workbook into a single sheet. The example is an
#    older 230-run workbook, so write it to a new file to keep the 285-run dataset.
pulse-bo-parse data/raw_example_v6.xlsx data/cleaned_example.xlsx

# 2. Run the full BO workflow (CV, fit, candidate generation, batch selection)
pulse-bo-run --data data/cleaned_data.xlsx --results results/

# 3. (Optional) Generate the out-of-fold selectivity parity plot
pulse-bo-parity --data data/cleaned_data.xlsx --out results/selectivity_gp_parity.pdf
```

`pulse-bo-run` writes `batch_recommendations.csv` (the next experiments to run) plus
`cv_selectivity_gp.csv`, `cv_deposition_gp.csv`, `length_scales_*.csv`, and the full scored
`candidates_full.csv` (pass `--no-candidates` to skip the large file).

**Data format.** The cleaned workbook (`data/cleaned_data.xlsx`) has one row per
experiment with columns: `Solution Label`, `Applied V`, `Von (ms)`, `Voff (ms)`,
`Total Von (s)`, `Total Von (ms)`, `Co selectivity`,
`Total amount of deposition (ppm)`, `Total amount of deposition (moles)` (see
[Notation](#notation)). Model 1 consumes four engineered features derived from these;
`pulse-bo-parse` produces this sheet from a raw workbook and drops any sheet that uses a
non-zero dissolution potential.

#### Updating the model with a new batch

1. Add the completed experiments as a new sheet in the next raw workbook (each row: ID, deposition potential (V), deposition-pulse time (ms), dissolution-pulse time (ms), total deposition time (s), Co selectivity (%), total deposition).
2. `pulse-bo-parse ED_QDPM_v7.xlsx data/cleaned_data.xlsx` — cleans the file, maps renamed columns, computes total deposition time in ms, and drops sheets that use a non-zero dissolution potential.
3. `pulse-bo-run` — re-tunes with cross-validation, refits on the full dataset, and writes the next recommended batch.
4. Review the outputs: `batch_recommendations.csv` for the next experiments, `cv_selectivity_gp.csv` to confirm accuracy hasn't dropped, and `length_scales_selectivity.csv` to see whether any input has become uninformative.

#### Library usage

```python
from pulse_bo import run_bo
batch, candidates = run_bo(data_file="data/cleaned_data.xlsx", results_dir="results")
```

### Model 2

From `stacked_model/`, with the Model 2 environment active:

```bash
python scripts/01_validate_models.py                  # repeated-CV model selection
python scripts/02_select_best_gp.py                   # writes src/validated_gp_config.py
python scripts/03_evaluate_deployed_stack_config.py   # cross-validates the deployed stack
python scripts/04_compare_validation_folds.py
python scripts/05_run_bo_candidates.py                # next-batch candidates -> results/candidates/
```

For routine retraining after a new batch, run only steps 03–05 so the validated GP configurations stay fixed. See [`stacked_model/README.md`](stacked_model/README.md) for the full workflow, the further analyses (baselines, ablations, Monte Carlo propagation, plots) and the tests.

## 📊 Reproducing Paper Results

Starting from `data/cleaned_data.xlsx`, the commands below regenerate the cross-validation results reported for both models (Supplementary Figures 8–9 and Supplementary Tables 2–3). Committed outputs are in `results/` (Model 1) and `stacked_model/results/` (Model 2).

**Model 1** (from the repository root)

```bash
cd experiments/v6_batch
python script.py            # equivalent to `pulse-bo-run`, writing into this folder
pulse-bo-parity --data ../../data/cleaned_data.xlsx --out selectivity_gp_parity.pdf
```

This writes, into the experiment folder:

| File                                                              | Description                                        |
| ----------------------------------------------------------------- | -------------------------------------------------- |
| `batch_recommendations.csv`                                       | Recommended next experiments (exploit + explore).  |
| `cv_selectivity_gp.csv` / `cv_deposition_gp.csv`                  | Cross-validation grids for each GP.                |
| `length_scales_selectivity.csv` / `length_scales_deposition.csv` | Per-feature length-scale audit.                    |
| `candidates_full.csv`                                             | Full scored candidate pool (large; git-ignored).   |
| `run.log`                                                         | Timestamped log of the run (metrics, kernels).     |
| `selectivity_gp_parity.pdf`                                       | Out-of-fold selectivity parity plot.               |

> The Model 1 cross-validation grid fits many GPs and can take tens of minutes on a laptop.

**Model 2** (from `stacked_model/`)

```bash
python scripts/01_validate_models.py
python scripts/02_select_best_gp.py
python scripts/03_evaluate_deployed_stack_config.py
python scripts/04_compare_validation_folds.py
python scripts/08_monte_carlo_error_propagation.py
python scripts/11_plot_deployed_stack_parity.py
```

Validation outputs go to `stacked_model/results/validation/` (Monte Carlo propagation in `monte_carlo_error_propagation/`) and plots to `stacked_model/results/plots/`. `stacked_model/docs/REPRODUCIBILITY.md` records the seeds and configurations.

The batches in `results/batch_recommendations.csv` and `stacked_model/results/candidates/` are forward-looking recommendations from the current dataset. The model-proposed conditions that were tested experimentally, and their measured Co selectivities, are reported in Figure 2G–H of the paper.

## ⭐ Acknowledgements

This work builds on several open-source projects:

- [scikit-learn](https://scikit-learn.org/) — Gaussian processes and cross-validation
- [SciPy](https://scipy.org/) — Sobol sampling and L-BFGS-B optimization
- [NumPy](https://numpy.org/) / [pandas](https://pandas.pydata.org/) — numerics and data handling
- [matplotlib](https://matplotlib.org/) / [seaborn](https://seaborn.pydata.org/) — figures

## 📝 Citation

If you use this code or data, please cite the paper. It is not yet published; the journal and DOI will be added here on publication.

```bibtex
@unpublished{mondal2026dissolution,
  title  = {Dissolution-Driven Interfacial Memory Enables Selective Cobalt and Nickel Separation},
  author = {Mondal, Priyam and Jeon, Sungsu and Yang, Chenlu and Rana, Ashutosh and Presz, Chase and Kim, Su Youn and Chen, James and Nguyen, James H. and Zhu, Cheng and Singh, Udayan and Kim, Jihye and Qiang, Zhe and Yue, Shuwen and Dick, Jeffrey E. and Dong, Qi},
  year   = {2026},
  note   = {Unpublished manuscript}
}
```

## 📫 Contact

For questions about the code, contact **Shuwen Yue** (shuwen.yue@cornell.edu) or open an issue. The paper's corresponding authors are Qi Dong (qidong@purdue.edu), Jeffrey E. Dick (jdick@purdue.edu) and Shuwen Yue.

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
