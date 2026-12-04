"""Focused checks for the paper-aligned MFCP split and score construction."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import majority_vote_projection
import projection_scores
import subset_cmc
from projection_cli import (
    build_parser,
    build_score_linearization_center,
    calibration_indices,
    projection_mode_label,
    score_description,
    validate_conformal_split,
)
from projection_data import combine_index_arrays, make_train_cal_split, shared_completion_cache_path
from simulation_config import method_label, score_display_name
from simulation import score_supports_majority_region, score_supports_subset_cmc
from projection_types import FunctionalSpec


def observed_indices(nobs: int) -> np.ndarray:
    """Make deterministic, unique matrix indices for split tests."""
    return np.asarray([(index // 10, index % 10) for index in range(nobs)], dtype=int)


def index_set(indices: np.ndarray) -> set[tuple[int, int]]:
    return {(int(i), int(j)) for i, j in np.asarray(indices, dtype=int).reshape((-1, 2))}


class TrainCalibrationSplitTests(unittest.TestCase):
    def split(self, nobs: int, r: int, c: float, seed: int = 9):
        return make_train_cal_split(
            observed_indices(nobs),
            r,
            np.random.default_rng(seed),
            np.random.default_rng(seed + 1),
            calibration_split_ratio=c,
        )

    def assert_partition(self, split: dict[str, object], original: np.ndarray, r: int) -> None:
        cal_idx = calibration_indices(split["cal_blocks"])
        train_idx = np.asarray(split["train_idx"], dtype=int)
        self.assertTrue(index_set(cal_idx).isdisjoint(index_set(train_idx)))
        self.assertEqual(index_set(cal_idx).union(index_set(train_idx)), index_set(original))
        self.assertTrue(all(np.asarray(block).shape == (r, 2) for block in split["cal_blocks"]))

    def test_floor_calibration_block_count_and_partition(self) -> None:
        cases = ((10, 3, 0.8, 2), (100, 8, 0.8, 10), (10, 3, 1.0, 3))
        for nobs, r, c, expected_ncal in cases:
            with self.subTest(nobs=nobs, r=r, c=c):
                original = observed_indices(nobs)
                split = self.split(nobs, r, c)
                self.assertEqual(split["ncal"], expected_ncal)
                self.assert_partition(split, original, r)

    def test_zero_blocks_for_small_observation_count_or_zero_ratio(self) -> None:
        for nobs, r, c in ((2, 3, 0.8), (10, 3, 0.0)):
            with self.subTest(nobs=nobs, r=r, c=c):
                original = observed_indices(nobs)
                split = self.split(nobs, r, c)
                self.assertEqual(split["ncal"], 0)
                self.assertEqual(split["cal_blocks"], [])
                np.testing.assert_array_equal(split["train_idx"], original)

    def test_fixed_seeds_reproduce_the_same_split(self) -> None:
        first = self.split(40, 4, 0.8, seed=12345)
        second = self.split(40, 4, 0.8, seed=12345)
        self.assertEqual(first["ncal"], second["ncal"])
        np.testing.assert_array_equal(first["train_idx"], second["train_idx"])
        for first_block, second_block in zip(first["cal_blocks"], second["cal_blocks"]):
            np.testing.assert_array_equal(first_block, second_block)

    def test_conformal_training_set_has_no_calibration_overlap(self) -> None:
        split_obs = observed_indices(20)
        split = self.split(20, 4, 0.8)
        outside = np.asarray([(5, 0), (5, 1)], dtype=int)
        completion_train = combine_index_arrays(split["train_idx"], outside)
        diagnostics = validate_conformal_split(
            split_obs_idx=split_obs,
            split=split,
            outside_cmc_obs_idx=outside,
            completion_train_idx=completion_train,
            effective_subset_r=4,
        )
        self.assertEqual(diagnostics["calibration_entry_count"], 16)
        self.assertEqual(diagnostics["train_cal_overlap_count"], 0)
        self.assertEqual(diagnostics["completion_train_observed"], 6)


class ScoreLinearizationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.X = np.arange(9, dtype=float).reshape(3, 3)
        self.Xhat = np.zeros((3, 3), dtype=float)
        self.train_mask = np.zeros((3, 3), dtype=bool)
        self.train_mask[0, 0] = True
        self.train_mask[2, 1] = True

    def test_x_tilde_copies_only_completion_training_entries(self) -> None:
        x_tilde = build_score_linearization_center(self.X, self.Xhat, self.train_mask)
        np.testing.assert_array_equal(x_tilde[self.train_mask], self.X[self.train_mask])
        calibration_cell = (0, 1)
        missing_cell = (1, 2)
        self.assertEqual(x_tilde[calibration_cell], self.Xhat[calibration_cell])
        self.assertEqual(x_tilde[missing_cell], self.Xhat[missing_cell])

    def test_linear_gradient_is_unchanged_but_nonlinear_gradient_can_change(self) -> None:
        x_tilde = build_score_linearization_center(self.X, self.Xhat, self.train_mask)
        linear_gradient = lambda matrix: np.ones_like(matrix)
        nonlinear_gradient = lambda matrix: 2.0 * matrix
        np.testing.assert_array_equal(linear_gradient(self.Xhat), linear_gradient(x_tilde))
        self.assertFalse(np.array_equal(nonlinear_gradient(self.Xhat), nonlinear_gradient(x_tilde)))

    def test_calibration_and_projection_score_paths_receive_the_same_gradient(self) -> None:
        gradient = np.full((3, 3), 2.0)
        block = np.asarray([[0, 1], [1, 2]], dtype=int)
        with patch.object(projection_scores, "functional_grad_score", return_value=1.0) as calibration_score:
            projection_scores.compute_calibration_scores(
                self.X,
                self.Xhat,
                np.zeros(3),
                [block],
                "grad",
                functional_gradient=gradient,
            )
            self.assertIs(calibration_score.call_args.args[2], gradient)
        with patch.object(majority_vote_projection.base, "functional_grad_score", return_value=1.0) as projection_score:
            majority_vote_projection.majority_excesses_for_candidate(
                self.X,
                Y=np.zeros(3),
                center=self.Xhat,
                subsets=[[(0, 1), (1, 2)]],
                q=1.0,
                score="grad",
                s_hat=np.ones_like(self.X),
                grad_center=gradient,
                ridge_lambda=0.5,
                grad_l2_t=0.5,
                grad_l2_scale_info=None,
                target_index=0,
            )
            self.assertIs(projection_score.call_args.args[2], gradient)

    def test_grad_scores_require_the_precomputed_gradient(self) -> None:
        with self.assertRaisesRegex(ValueError, "functional_gradient"):
            projection_scores.compute_calibration_scores(
                self.X,
                self.Xhat,
                np.zeros(3),
                [np.asarray([[0, 1]], dtype=int)],
                "grad",
            )


class GradientScoreDefinitionTests(unittest.TestCase):
    """Regression tests for distinct raw-grad and normalized grad-l2 scores."""

    def setUp(self) -> None:
        self.cells = [(0, 0), (0, 1)]
        self.center = np.zeros((1, 2), dtype=float)
        # g_tilde = s_hat * gradient = [2 * 1.5, 4 * 1] = [3, 4].
        self.s_hat = np.asarray([[2.0, 4.0]])
        self.gradient = np.asarray([[1.5, 1.0]])
        # v = (X-center)/s_hat = [2/2, 8/4] = [1, 2].
        self.candidate = np.asarray([[2.0, 8.0]])

    def test_raw_grad_and_normalized_grad_l2_numeric_definition(self) -> None:
        raw_coefficients = projection_scores.functional_gradient_coefficients_for_cells(
            self.gradient, self.cells, self.s_hat, normalized=False
        )
        unit_coefficients = projection_scores.functional_gradient_coefficients_for_cells(
            self.gradient, self.cells, self.s_hat, normalized=True
        )
        np.testing.assert_allclose(raw_coefficients, [3.0, 4.0])
        np.testing.assert_allclose(unit_coefficients, [0.6, 0.8])
        self.assertAlmostEqual(
            projection_scores.functional_raw_grad_signed_score(
                self.candidate, self.center, self.gradient, self.cells, self.s_hat
            ),
            11.0,
        )
        self.assertAlmostEqual(
            projection_scores.functional_grad_score(
                self.candidate, self.center, self.gradient, self.cells, self.s_hat
            ),
            11.0,
        )
        self.assertAlmostEqual(
            projection_scores.functional_unit_grad_signed_score(
                self.candidate, self.center, self.gradient, self.cells, self.s_hat
            ),
            2.2,
        )
        self.assertAlmostEqual(
            projection_scores.grad_l2_score(
                self.candidate, self.center, self.gradient, self.cells,
                s_hat=self.s_hat, grad_l2_t=0.5,
            ),
            4.4,
        )

    def test_subset_gradient_norms_are_not_normalized_for_plain_grad(self) -> None:
        cells_one = [(0, 0), (0, 1)]
        cells_two = [(0, 2), (0, 3)]
        center = np.zeros((1, 4), dtype=float)
        candidate = np.asarray([[1.0, 2.0, 1.0, 2.0]])
        s_hat = np.ones((1, 4), dtype=float)
        gradient = np.asarray([[3.0, 4.0, 6.0, 8.0]])
        raw_one = projection_scores.functional_grad_score(candidate, center, gradient, cells_one, s_hat)
        raw_two = projection_scores.functional_grad_score(candidate, center, gradient, cells_two, s_hat)
        unit_one = projection_scores.functional_unit_grad_signed_score(candidate, center, gradient, cells_one, s_hat)
        unit_two = projection_scores.functional_unit_grad_signed_score(candidate, center, gradient, cells_two, s_hat)
        self.assertAlmostEqual(raw_one, 11.0)
        self.assertAlmostEqual(raw_two, 22.0)
        self.assertAlmostEqual(unit_one, unit_two)

    def test_zero_gradient_reduces_grad_l2_to_l2(self) -> None:
        zero_gradient = np.zeros_like(self.gradient)
        l2_score = projection_scores.standardized_l2_score_for_cells(
            self.candidate, self.center, self.cells, self.s_hat
        )
        self.assertAlmostEqual(l2_score, 5.0**0.5)
        self.assertEqual(
            projection_scores.functional_grad_score(
                self.candidate, self.center, zero_gradient, self.cells, self.s_hat
            ),
            0.0,
        )
        self.assertAlmostEqual(
            projection_scores.grad_l2_score(
                self.candidate, self.center, zero_gradient, self.cells,
                s_hat=self.s_hat, grad_l2_t=0.5,
            ),
            l2_score,
        )

    def test_full_linear_functional_identity(self) -> None:
        cells = [(0, 0), (0, 1), (1, 0), (1, 1)]
        center = np.asarray([[1.0, -1.0], [2.0, 3.0]])
        truth = np.asarray([[2.0, 1.0], [0.0, 5.0]])
        linear_gradient = np.asarray([[0.5, -2.0], [1.5, 3.0]])
        s_hat = np.asarray([[2.0, 3.0], [5.0, 7.0]])
        score = projection_scores.functional_grad_score(
            truth, center, linear_gradient, cells, s_hat
        )
        functional_difference = float(np.sum(linear_gradient * (truth - center)))
        self.assertAlmostEqual(score, abs(functional_difference))

    def test_t_one_makes_grad_l2_equal_l2(self) -> None:
        alternatives = (
            (np.asarray([[2.0, 8.0]]), self.gradient),
            (np.asarray([[-6.0, 4.0]]), np.asarray([[1.0, -3.0]])),
        )
        for candidate, gradient in alternatives:
            with self.subTest(candidate=candidate.tolist()):
                l2_score = projection_scores.standardized_l2_score_for_cells(
                    candidate, self.center, self.cells, self.s_hat
                )
                self.assertAlmostEqual(
                    projection_scores.grad_l2_score(
                        candidate, self.center, gradient, self.cells,
                        s_hat=self.s_hat, grad_l2_t=1.0,
                    ),
                    l2_score,
                )

    def test_calibration_candidate_and_solver_share_coefficients(self) -> None:
        block = np.asarray(self.cells, dtype=int)
        calibration = projection_scores.compute_calibration_scores(
            self.candidate,
            self.center,
            np.zeros(1),
            [block],
            "grad",
            s_hat=self.s_hat,
            functional_gradient=self.gradient,
        )
        candidate = majority_vote_projection.candidate_subset_score(
            self.candidate,
            Y=np.zeros(1),
            center=self.center,
            cells=self.cells,
            score="grad",
            s_hat=self.s_hat,
            grad_center=self.gradient,
            ridge_lambda=0.5,
            grad_l2_t=0.5,
            grad_l2_scale_info=None,
            target_index=0,
        )
        self.assertAlmostEqual(float(calibration[0]), 11.0)
        self.assertAlmostEqual(candidate, float(calibration[0]))
        self.assertIs(
            subset_cmc.functional_gradient_coefficients_for_cells,
            projection_scores.functional_gradient_coefficients_for_cells,
        )
        np.testing.assert_allclose(
            subset_cmc.functional_gradient_coefficients_for_cells(
                self.gradient, self.cells, self.s_hat, normalized=False
            ),
            [3.0, 4.0],
        )
        np.testing.assert_allclose(
            subset_cmc.functional_gradient_coefficients_for_cells(
                self.gradient, self.cells, self.s_hat, normalized=True
            ),
            [0.6, 0.8],
        )


class MetadataAndLabelTests(unittest.TestCase):
    def test_coverage_decomposition_uses_public_method_identifiers(self) -> None:
        for score in ("MFCP-Maj-grad", "MFCP-Maj-grad-l2", "MFCP-Full-grad", "MFCP-Full-grad-l2"):
            with self.subTest(score=score):
                self.assertTrue(score_supports_subset_cmc(score))
        for score in ("MFCP-Maj-grad", "MFCP-Maj-grad-l2"):
            with self.subTest(score=score):
                self.assertTrue(score_supports_majority_region(score))
        for score in ("Bound", "ALS", "CMC-Bonf", "MFCP-Full-grad", "MFCP-Full-grad-l2"):
            with self.subTest(score=score):
                self.assertFalse(score_supports_majority_region(score))

    def test_projection_mode_distinguishes_full_from_majority(self) -> None:
        self.assertEqual(projection_mode_label(is_baseline=True, is_als_baseline=False, is_bonferroni=False, is_full_method=False), "Bound")
        self.assertEqual(projection_mode_label(is_baseline=False, is_als_baseline=True, is_bonferroni=False, is_full_method=False), "als")
        self.assertEqual(projection_mode_label(is_baseline=False, is_als_baseline=False, is_bonferroni=True, is_full_method=False), "CMC-Bonf")
        self.assertEqual(projection_mode_label(is_baseline=False, is_als_baseline=False, is_bonferroni=False, is_full_method=True), "full")
        self.assertEqual(projection_mode_label(is_baseline=False, is_als_baseline=False, is_bonferroni=False, is_full_method=False), "majority")

    def test_paper_facing_method_labels(self) -> None:
        self.assertEqual(score_display_name("Bound"), "Bound")
        self.assertEqual(score_display_name("ALS"), "ALS")
        self.assertEqual(score_display_name("CMC-Bonf"), "CMC-Bonf")
        self.assertEqual(score_display_name("MFCP-Maj-grad-l2"), "MFCP-Maj-grad-l2")
        self.assertEqual(score_display_name("MFCP-Full-grad-l2"), "MFCP-Full-grad-l2")
        self.assertEqual(method_label(("Bound", None, None, 20)), "Bound")
        self.assertIn("t = 0.5", method_label(("MFCP-Maj-grad-l2", None, 0.5, 20)))
        self.assertIn("t = 0.5", method_label(("MFCP-Full-grad-l2", None, 0.5, 20)))

    def test_help_labels_and_score_descriptions_use_floor_raw_grad_and_t(self) -> None:
        dummy_spec = FunctionalSpec(
            name="test",
            csv_method="test",
            description="test",
            value_func=lambda matrix: 0.0,
            gradient_func=lambda matrix, y, target_index: np.zeros_like(matrix),
            endpoint_solver=lambda **kwargs: None,
        )
        help_text = build_parser(dummy_spec).format_help()
        self.assertIn("--grad-l2-t", help_text)
        self.assertIn("ncal=floor", help_text)
        self.assertNotIn("ncal=ceil", help_text)
        grad_text = score_description("grad", "test", 0.5)
        grad_l2_text = score_description("grad-l2", "test", 0.5)
        self.assertIn("g_tilde", grad_text)
        self.assertIn("without gradient normalization", grad_text)
        self.assertIn("normalized", grad_l2_text)
        self.assertIn("/t", grad_l2_text)


class CompletionCacheTests(unittest.TestCase):
    def test_completion_training_mask_is_part_of_the_cache_key(self) -> None:
        X = np.arange(4, dtype=float).reshape(2, 2)
        observed = np.ones((2, 2), dtype=bool)
        cmc_mask = np.ones((2, 2), dtype=bool)
        first_train = np.asarray([[True, False], [False, False]])
        second_train = np.asarray([[False, True], [False, False]])
        with tempfile.TemporaryDirectory() as directory:
            common = dict(
                cache_dir=directory,
                spec_name="test",
                score_group="regular_full",
                X=X,
                M_obs=observed,
                cmc_entry_mask=cmc_mask,
                data_seed=12345,
                mask_seed=12345,
                split_seed=12345,
                cal_subset_seed=12345,
                calibration_split_ratio=0.8,
                als_rank=1,
                mc_maxit=2,
                mc_tol=1e-5,
                entry_lower_bound=-1.0,
                entry_upper_bound=1.0,
            )
            first = shared_completion_cache_path(
                completion_train_mask=first_train,
                **common,
            )
            second = shared_completion_cache_path(
                completion_train_mask=second_train,
                **common,
            )
        self.assertNotEqual(first, second)


if __name__ == "__main__":
    unittest.main()
