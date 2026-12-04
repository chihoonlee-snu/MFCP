# MFCP

Code for *Conformalized Projection Intervals for Downstream Functionals of Partially Observed Matrices*
by Chihoon Lee, Kyoowon Kim, and Sungkyu Jung.

Accepted at the AAAI Conference on Artificial Intelligence (AAAI-27).

Given a partially observed matrix, MFCP constructs a conformal region for its missing entries, then projects that region onto a quantity of interest. For the group mean difference in Table 1, for example, the lower and upper endpoints come from minimizing and maximizing the difference over admissible matrix completions. The repository also implements variance contrasts, a regression coefficient, the largest singular value, and a joint mean–variance target.

## Run Table 1

From the repository root, using Python 3.12 or later and a configured Gurobi license, run

```bash
python -m pip install -r requirements.txt
python src/run_experiment.py configs/main_homogeneous.json
```

This runs the **group mean difference** experiment for Table 1. It uses 200 replicates per observation probability (0.80 and 0.98), with a 500 × 500 matrix and ALS ranks 20 and 40. The runner writes an Excel workbook with replicate and summary rows, plus coverage and interval-length plots, under `results/main_homogeneous/`. Run the variance configuration below for the other functional in the table.

## Read the implementation

For a file-by-file description of the Python modules, see the [source guide](src/README.md).

| Step | Where to look |
| --- | --- |
| Complete the matrix | [ALS estimation](src/als_projection.py) fits low-rank factors to the training entries. |
| Calibrate a region | [Conformal scores](src/projection_scores.py) computes residual scores and subset-specific weighted quantiles. The `grad` score uses the raw gradient direction. The `grad-l2` score combines the residual norm with a normalized directional term controlled by `t`. |
| Define admissible completions | [Subset construction](src/subset_cmc.py) builds the full missing set for MFCP-Full or samples subsets and constructs voting constraints for MFCP-Maj. |
| Project onto a target | Start with the [group mean difference](src/group_mean_difference_projection.py) for a linear objective. Compare the [variance difference](src/group_var_difference_projection.py), [regression coefficient](src/beta1_projection.py), [largest singular value](src/singular_projection.py), or [joint mean–variance target](src/group_mean_var_projection.py). |
| Run an experiment | The [experiment runner](src/run_experiment.py) loads the selected JSON configuration. For Tables 1 and 2 it dispatches to the [joint simulation](src/simulation_joint.py). |

## Find an experiment

Use the same command as above with the linked JSON file as its argument. Each configuration sets its output directory under `results/`.

| Main paper | Configuration |
| --- | --- |
| Table 1 · homogeneous observation probabilities | [Group mean difference](configs/main_homogeneous.json) · [Group variance difference](configs/variance_homogeneous.json) |
| Table 2 · heterogeneous observation probabilities | [Group mean difference](configs/main_heterogeneous.json) · [Group variance difference](configs/variance_heterogeneous.json) |
| Figure 1 · KuaiRec | [Real-data experiment](configs/real_data.json) · [Dataset setup](data/README.md) |

| Supplement | Configuration |
| --- | --- |
| Tables S3 and S5 · runtime by matrix size | [Small missing fraction](configs/scalability_small_matrix_size.json) · [Moderate missing fraction](configs/scalability_moderate_matrix_size.json) |
| Tables S4 and S6 · runtime by target size | [Small missing fraction](configs/scalability_small_target_size.json) · [Moderate missing fraction](configs/scalability_moderate_target_size.json) |
| Figures S1–S3 · subset sensitivity | [Subset size](configs/sensitivity_r_fraction.json) · [Number of subsets](configs/sensitivity_n_sub.json) |
| Figure S4 · grad-l2 sensitivity | [Small missing fraction](configs/sensitivity_grad_l2_t_small.json) · [Moderate missing fraction](configs/sensitivity_grad_l2_t_moderate.json) |
| Figure S5 · propensity misspecification | [Conformal weight sensitivity](configs/misspecification_figure_s5.json) |
| Tables S7–S8 · larger missing fractions | [Group mean difference](configs/larger_missingness_mean.json) · [Group variance difference](configs/larger_missingness_variance.json) |
| Table S9 · coverage decomposition | [Subset, majority-region, and final coverage](configs/coverage_decomposition.json) |
| Table S10 · CMC-Bonf comparison | [Homogeneous](configs/bonferroni_homogeneous.json) · [Heterogeneous](configs/bonferroni_heterogeneous.json) |
| Tables S11–S12 · regression coefficient | [Regression experiment](configs/beta1.json) |
| Tables S13–S14 · largest singular value | [Spectral experiment](configs/singular.json) |
| Tables S15–S16 · vector-valued functional | [Joint mean–variance experiment](configs/vector.json) |

## Interpreting a rerun

The main-paper configurations report Gurobi objective bounds (`objbound`) for the interval endpoints. Several supplementary configurations use the midpoint between the incumbent and the objective bound. Consult the selected configuration for the endpoint rule and solver time limit when comparing interval lengths.

The configurations use base seed `12345` to reproduce the experimental design. The original seeds for the paper's numerical summaries are unknown, so Monte Carlo estimates can differ. Hardware and solver version can also affect time-limited solutions. Dependency versions are pinned in [requirements.txt](requirements.txt).

The code is released under the [MIT License](LICENSE).
