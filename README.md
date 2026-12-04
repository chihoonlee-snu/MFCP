# MFCP reproducibility code

This anonymous package reproduces the experiments for *Conformalized
Projection Intervals for Downstream Functionals of Partially Observed
Matrices*. It contains code and configurations only; the KuaiRec source data
are not redistributed.

Run every command below from this package root.

## Installation

Python 3.12 or later and a valid Gurobi license are required. The checked
environment used Python 3.14.2 and Gurobi 13.0.2.

```bash
python -m pip install -r requirements.txt
python src/validate_configs.py
```

`requirements.txt` records the exact package versions used for validation.
Gurobi license files must not be copied into this package. Configure the
license using Gurobi's standard machine-local mechanism.

Every projection uses Gurobi with `Threads`, `MIPFocus`, `NumericFocus`, and
`OBBT` supplied by its config (full paper configs use 8, 3, 2, and 2,
respectively); `NonConvex=2` is set by the projection runtime. A config's
`solve_time_limit` and `absolute_gap_tol` govern termination of each endpoint
optimization. Runtime and time-limited solver output can differ across Gurobi
versions and hardware.

## Quick smoke tests

These are installation checks, not paper reproductions.

```bash
python src/run_experiment.py configs/smoke_main_homogeneous.json
python src/run_experiment.py configs/smoke_grad_scores.json
python src/run_experiment.py configs/smoke_real_data.json
```

The first command exercises simulation, ALS, CMC, majority-vote projection,
and result writing on one small synthetic instance. The second exercises the
raw `grad` and normalized `grad-l2` paths for both MFCP-Full and MFCP-Maj.
The third additionally requires KuaiRec and checks the real-data path with one
mask and one ALS rank. Synthetic smoke output is written under
`results/smoke_main_homogeneous/` and `results/smoke_grad_scores/`; the
real-data smoke output is written under
`results/smoke_real_data/homogeneous_p0p995/`. All smoke outputs may be deleted after
checking the run.

## Full paper and supplementary reproduction

The following are the full configurations corresponding to the paper and
supplement. Each command creates an Excel workbook containing replicate-level
rows and summary rows, together with the associated PNG figures, under the
listed `results/` subdirectory. The built-in aggregation from replicate rows to
summary rows is performed whenever a workbook is written; no published number
is hard-coded.

| Paper result | Command | Main output | Notes |
| --- | --- | --- | --- |
| Table 1, `T_mean`, homogeneous | `python src/run_experiment.py configs/main_homogeneous.json` | `results/main_homogeneous/*.xlsx` | Certified `objbound` endpoints; ranks 20 and 40; `p=0.8,0.98`. |
| Table 1, `T_var`, homogeneous | `python src/run_experiment.py configs/variance_homogeneous.json` | `results/variance_homogeneous/*.xlsx` | Certified `objbound` endpoints. |
| Table 2, `T_mean`, heterogeneous | `python src/run_experiment.py configs/main_heterogeneous.json` | `results/main_heterogeneous/*.xlsx` | Certified `objbound` endpoints; `tau=2,4`. |
| Table 2, `T_var`, heterogeneous | `python src/run_experiment.py configs/variance_heterogeneous.json` | `results/variance_heterogeneous/*.xlsx` | Certified `objbound` endpoints; `tau=2,4`. |
| Figure 1, KuaiRec | `python src/run_experiment.py configs/real_data.json` | `results/real_data/homogeneous_p0p98/results.xlsx` | Ranks 1 through 15 and 500 masks. |
| Tables S3 and S5, matrix-size scalability | `python src/run_experiment.py configs/scalability_small_matrix_size.json` and `python src/run_experiment.py configs/scalability_moderate_matrix_size.json` | `results/scalability_*_matrix_size/*.xlsx` | Small `p=.98`: Full and Maj; moderate `p=.8`: Maj. |
| Tables S4 and S6, target-size scalability | `python src/run_experiment.py configs/scalability_small_target_size.json` and `python src/run_experiment.py configs/scalability_moderate_target_size.json` | `results/scalability_*_target_size/*.xlsx` | `|J|=5,10,15,20`. |
| Figures S1--S3, `r`/`n_sub` sensitivity | `python src/run_experiment.py configs/sensitivity_r_fraction.json` and `python src/run_experiment.py configs/sensitivity_n_sub.json` | `results/sensitivity_*/*.xlsx` | Midpoint endpoints, 20 joint generations. |
| Figure S4, grad-l2 `t` sensitivity | `python src/run_experiment.py configs/sensitivity_grad_l2_t_moderate.json` and `python src/run_experiment.py configs/sensitivity_grad_l2_t_small.json` | `results/sensitivity_grad_l2_t_*/*.xlsx` | Midpoint endpoints; `t=.1,...,1.0`. |
| Tables S7--S8, larger missingness | `python src/run_experiment.py configs/larger_missingness_mean.json` and `python src/run_experiment.py configs/larger_missingness_variance.json` | `results/larger_missingness_*/*.xlsx` | Midpoint endpoints; `p=.5,.8`. |
| Figure S5, misspecification | `python src/run_experiment.py configs/misspecification_figure_s5.json` | `results/misspecification_figure_s5/*.xlsx` | `tau=5`, `kappa=0,.5,1,1.5,2,3`, 500 generations. |
| Table S9, coverage decomposition | `python src/run_experiment.py configs/coverage_decomposition.json` | `results/coverage_decomposition/*.xlsx` | Replicate rows report subset-wise, majority-region, and final coverage. |
| Table S10, CMC-Bonf | `python src/run_experiment.py configs/bonferroni_homogeneous.json` and `python src/run_experiment.py configs/bonferroni_heterogeneous.json` | `results/bonferroni_*/*.xlsx` | Midpoint endpoints; `p=.98` and `tau=4`. |
| Tables S11--S12, regression functional | `python src/run_experiment.py configs/beta1.json` | `results/beta1/*.xlsx` | 5-fold ALS rank selection; midpoint endpoints. |
| Tables S13--S14, spectral functional | `python src/run_experiment.py configs/singular.json` | `results/singular/*.xlsx` | 5-fold ALS rank selection; midpoint endpoints. |
| Tables S15--S16, vector functional | `python src/run_experiment.py configs/vector.json` | `results/vector/*.xlsx` | Midpoint radius; ranks 20 and 40. |

`configs/scalability.json` and `configs/sensitivity.json` are retained as
smaller exploratory configurations. They are not the full paper-reproduction
settings; use the specifically named configurations in the table above.

The main-paper configs use the certified `objbound` endpoint because the paper
reports certified objective bounds. Several supplementary experiments instead
use the midpoint endpoint where the supplement explicitly specifies it. Raw
workbooks retain incumbent, midpoint, and objective-bound diagnostics, so an
endpoint choice is auditable after a run.

## Reported method names

Results workbooks and figures use the paper-facing names `Bound`, `ALS`,
`CMC-Bonf`, `MFCP-Maj-max`, `MFCP-Maj-l2`, `MFCP-Maj-grad`,
`MFCP-Maj-grad-l2`, `MFCP-Full-max`, `MFCP-Full-l2`, `MFCP-Full-grad`, and
`MFCP-Full-grad-l2`. JSON method tuples and the `--score` command-line option
use these same paper-facing identifiers.

For a subset of cells, the standardized residual is
`v=(Z-Xhat)/s_hat` and `g_tilde=s_hat*grad T(X_tilde)`. The plain `grad`
score is `|<g_tilde,v>|` without gradient normalization. The `grad-l2` score
is `max(||v||_2, |<u,v>|/t)`, where `u=g_tilde/||g_tilde||_2` and
`0 < t <= 1`; when `g_tilde` is zero, it reduces to the ordinary l2 score.
Use `--grad-l2-t` to set `t` (or the third element of a grad-l2 method tuple
in a JSON configuration).

## Random seeds

All supplied reproduction configurations use base seed `12345`. For replicate
index `b` starting at zero, simulation and real-data runners deterministically
derive the data-generation, missingness, split, calibration-subset,
majority-subset, additive-randomization, and Gurobi seeds from `12345 + b`.
The scalability runner keeps one data matrix at seed `12345` and uses
`12345 + b` for its independent missingness masks, as required by that
experiment. The cross-validation settings in the two complex-functional
configs are also fixed at `12345`.

The original simulation seeds used for the submitted numerical summaries are
not claimed to be recoverable. These fixed seeds provide deterministic reruns
of the same experimental design. Because reported quantities are Monte Carlo
summaries and some projection problems are time-limited, numerical values may
differ slightly while coverage and interval-length patterns should remain
consistent.

## KuaiRec data

Use the official KuaiRec 2.0 release record at
[Zenodo](https://zenodo.org/records/18164998). Download `KuaiRec.zip` (the
record lists MD5 `261550d472c48eff4990fb13c0e5bcf7`) and extract it so the three
required files have this layout:

```text
data/
  KuaiRec/
    KuaiRec 2.0/
      data/
        small_matrix.csv
        user_features_raw.csv
        kuairec_caption_category.csv
```

No additional preprocessing command is needed: the real-data runner builds
`data/kuairec_health_cache.npz` automatically. It constructs the 1,405-by-55
Health-category matrix, replaces the 258 originally missing watch-ratio values
with zero, clips entries to `[0,10]`, and targets the male-minus-female mean
over Medical Care videos for users aged 41 or older. The package uses no
non-official data mirror. Please follow the license and terms distributed with
KuaiRec and cite Gao et al. (CIKM 2022) when using the dataset.

## Layout and validation

```text
configs/  Paper, supplementary, and smoke-test settings
data/     KuaiRec placement instructions; no source data
src/      Experiment runners, matrix completion, CMC, and projection code
results/  Created by runs; not bundled as generated output
```

`python src/validate_configs.py` parses every configuration, validates method
identifiers and runner-specific ranges, and checks the real-data configuration
without requiring the external data files. The code is released under the
[MIT License](LICENSE); the dataset remains subject to its own terms.

## Creating the submission ZIP

Create the final archive with:

```bash
python src/package_submission.py
```

This writes `MFCP_submission_final.zip` next to the package directory. It
uses POSIX (`/`) internal paths, contains one top-level `MFCP_submission/`
directory, and excludes results, data caches, source data, bytecode, Git
metadata, and local license files.
