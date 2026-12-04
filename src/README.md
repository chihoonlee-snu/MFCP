# Source guide

For Table 1, start with the [group mean difference](group_mean_difference_projection.py) to see the quantity being optimized. Follow the [score calculations](projection_scores.py) and [subset constraints](subset_cmc.py) to see which completions are admissible. To run the experiment, use the command in the [repository README](../README.md#run-table-1).

## Completion, calibration, and projection

| File | Role |
| --- | --- |
| [`projection_data.py`](projection_data.py) | Generates simulated matrices and missingness masks, splits observed entries into training and calibration sets, and caches completions. |
| [`als_projection.py`](als_projection.py) | Fits low-rank matrices by alternating least squares (ALS) and computes baseline intervals for downstream functionals. |
| [`projection_scores.py`](projection_scores.py) | Computes calibration scores, including the gradient-based scores, and the weighted conformal quantile for each subset. |
| [`subset_cmc.py`](subset_cmc.py) | Constructs subsets of missing entries and adds their conformal constraints to the optimization model. |
| [`majority_vote_projection.py`](majority_vote_projection.py) | Evaluates candidate completions against subset constraints and solves for functional endpoints over the majority-vote region. |
| [`projection_cli.py`](projection_cli.py) | Coordinates data preparation, calibration, and endpoint optimization for one projection run. |

## Target functionals

| File | Role |
| --- | --- |
| [`group_mean_difference_projection.py`](group_mean_difference_projection.py) | Defines the linear contrast between two group means and solves for its lower and upper endpoints (Tables 1 and 2). |
| [`group_var_difference_projection.py`](group_var_difference_projection.py) | Defines the difference between two group variances and solves the corresponding quadratic endpoint problems (Tables 1 and 2). |
| [`beta1_projection.py`](beta1_projection.py) | Projects onto an ordinary least squares regression coefficient (Tables S11–S12). |
| [`singular_projection.py`](singular_projection.py) | Finds lower and upper bounds on the largest singular value (Tables S13–S14). |
| [`group_mean_var_projection.py`](group_mean_var_projection.py) | Computes a disk radius for the joint mean-difference and variance-difference target (Tables S15–S16). |

## Experiment runners

| File | Role |
| --- | --- |
| [`run_experiment.py`](run_experiment.py) | Reads a paper configuration, resolves its paths, and dispatches it to the selected experiment. |
| [`simulation_joint.py`](simulation_joint.py) | Generates a new matrix and observation mask for each replicate and summarizes interval coverage and length (Tables 1 and 2). |
| [`simulation.py`](simulation.py) | Provides the shared simulation logic for observation settings, methods, and replicate summaries. |
| [`kuairec_analysis.py`](kuairec_analysis.py) | Prepares the KuaiRec matrix and evaluates coverage and length across observation masks and ALS ranks (Figure 1). |
| [`scalability_test.py`](scalability_test.py) | Varies matrix dimensions or target size to measure how projection runtime scales (Tables S3–S6). |
| [`simulation_weight_sensitivity.py`](simulation_weight_sensitivity.py) | Varies the propensity temperature to measure sensitivity to misspecified conformal weights (Figure S5). |
| [`simulation_complex.py`](simulation_complex.py) | Runs the regression-coefficient and singular-value experiments with cross-validated ALS ranks. |
| [`simulation_vector.py`](simulation_vector.py) | Evaluates coverage and radius for the joint mean–variance confidence disk. |

## Shared utilities

| File | Role |
| --- | --- |
| [`projection_types.py`](projection_types.py) | Defines method identifiers and the data structures for a functional, a solver state, and an endpoint result. |
| [`projection_runtime.py`](projection_runtime.py) | Configures Gurobi, monitors solver progress, and extracts objective bounds and endpoint values. |
| [`projection_common_api.py`](projection_common_api.py) | Collects the shared imports used by the projection modules. |
| [`functional_projection_common.py`](functional_projection_common.py) | Exposes the common helpers and command-line interface imported by the target-specific projection files. |
| [`simulation_config.py`](simulation_config.py) | Expands parameter grids and interprets method names and settings. |
| [`simulation_process.py`](simulation_process.py) | Builds projection commands, starts worker processes, and manages parallel execution. |
| [`simulation_reports.py`](simulation_reports.py) | Reads replicate outputs, writes Excel workbooks, and plots simulation results. |
