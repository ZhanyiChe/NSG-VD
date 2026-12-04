import unittest

import torch

from utils.adaptive_evaluation import (
    AdaptiveReferencePool,
    CompactFixedRandomReferencePool,
    build_normalized_nsg_statistical_descriptors,
    build_normalized_pooled_nsg_descriptors,
    normalize_nsg_statistics,
    score_fixed_random_average_batch,
    select_and_score_adaptive_batch,
)
from utils.adaptive_mmd import (
    precompute_candidate_kernel_matrix,
    slow_adaptive_mmd_scores,
)
from utils.reference_selection import build_fixed_random_groups


class AdaptiveEvaluationTest(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(7)
        self.candidate_deep = torch.randn(5, 3, generator=generator, dtype=torch.float64)
        self.candidate_raw = torch.randn(
            5, 1, 2, 2, generator=generator, dtype=torch.float64
        )
        self.query_deep = torch.randn(1, 3, generator=generator, dtype=torch.float64)
        self.query_raw = torch.randn(
            1, 1, 2, 2, generator=generator, dtype=torch.float64
        )
        self.sigma = 2.0
        self.sigma0 = 0.5
        self.epsilon = 0.1
        kernel = precompute_candidate_kernel_matrix(
            self.candidate_deep,
            self.candidate_raw,
            self.sigma,
            self.sigma0,
            self.epsilon,
            block_size=2,
        )
        clip_embeddings = torch.tensor(
            [
                [1.0, 0.0],
                [0.8, 0.6],
                [0.0, 1.0],
                [-1.0, 0.0],
                [0.0, -1.0],
            ]
        )
        self.pool = AdaptiveReferencePool(
            video_ids=("A", "B", "C", "D", "E"),
            raw_features=self.candidate_raw,
            deep_features=self.candidate_deep,
            kernel_matrix=kernel,
            normalized_deep_features=torch.nn.functional.normalize(
                self.candidate_deep,
                p=2,
                dim=1,
            ),
            normalized_pooled_nsg_features=(
                build_normalized_pooled_nsg_descriptors(
                    self.candidate_raw,
                    pool_size=2,
                )
            ),
            nsg_pool_size=2,
            normalized_nsg_statistical_features=(
                build_normalized_nsg_statistical_descriptors(
                    self.candidate_raw,
                )
            ),
            nsg_statistics=("mean", "std", "mean_abs", "rms", "max_abs"),
            clip_embeddings=clip_embeddings,
        )

    def test_clip_selection_flows_into_exact_mmd_score(self):
        result = select_and_score_adaptive_batch(
            self.pool,
            query_ids=["query"],
            query_raw_features=self.query_raw,
            query_deep_features=self.query_deep,
            mode="clip_topn",
            top_n=2,
            random_seed=42,
            sigma=self.sigma,
            sigma0=self.sigma0,
            epsilon=self.epsilon,
            is_smooth=True,
            query_clip_embeddings=torch.tensor([[1.0, 0.0]]),
        )

        self.assertEqual(
            [selection.reference_id for selection in result.selections[0]],
            ["A", "B"],
        )
        expected = slow_adaptive_mmd_scores(
            self.candidate_deep,
            self.candidate_raw,
            self.query_deep,
            self.query_raw,
            torch.tensor([[0, 1]]),
            self.sigma,
            self.sigma0,
            self.epsilon,
        )
        torch.testing.assert_close(result.scores, expected, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(
            result.scores,
            result.mean_krr - 2 * result.mean_krq + result.kqq,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            result.kqq, torch.ones_like(result.kqq), rtol=0, atol=0
        )

    def test_clip_bottom_selection_flows_into_exact_mmd_score(self):
        result = select_and_score_adaptive_batch(
            self.pool,
            query_ids=["query"],
            query_raw_features=self.query_raw,
            query_deep_features=self.query_deep,
            mode="clip_bottomn",
            top_n=2,
            random_seed=42,
            sigma=self.sigma,
            sigma0=self.sigma0,
            epsilon=self.epsilon,
            is_smooth=True,
            query_clip_embeddings=torch.tensor([[1.0, 0.0]]),
        )

        self.assertEqual(
            [selection.reference_id for selection in result.selections[0]],
            ["D", "C"],
        )
        expected = slow_adaptive_mmd_scores(
            self.candidate_deep,
            self.candidate_raw,
            self.query_deep,
            self.query_raw,
            torch.tensor([[3, 2]]),
            self.sigma,
            self.sigma0,
            self.epsilon,
        )
        torch.testing.assert_close(result.scores, expected, rtol=1e-12, atol=1e-12)

    def test_deep_feature_selection_flows_into_exact_mmd_score(self):
        result = select_and_score_adaptive_batch(
            self.pool,
            query_ids=["query"],
            query_raw_features=self.query_raw,
            query_deep_features=self.query_deep,
            mode="deep_feature_topn",
            top_n=2,
            random_seed=42,
            sigma=self.sigma,
            sigma0=self.sigma0,
            epsilon=self.epsilon,
            is_smooth=True,
        )

        normalized_candidates = self.pool.normalized_deep_features
        normalized_query = torch.nn.functional.normalize(
            self.query_deep,
            p=2,
            dim=1,
        )[0]
        similarities = torch.mv(normalized_candidates, normalized_query)
        expected_indices = sorted(
            range(len(self.pool.video_ids)),
            key=lambda index: (
                -float(similarities[index]),
                self.pool.video_ids[index].casefold(),
                index,
            ),
        )[:2]
        self.assertEqual(
            [selection.candidate_index for selection in result.selections[0]],
            expected_indices,
        )
        expected = slow_adaptive_mmd_scores(
            self.candidate_deep,
            self.candidate_raw,
            self.query_deep,
            self.query_raw,
            torch.tensor([expected_indices]),
            self.sigma,
            self.sigma0,
            self.epsilon,
        )
        torch.testing.assert_close(result.scores, expected, rtol=1e-12, atol=1e-12)

    def test_nsg_pooled_selection_flows_into_exact_mmd_score(self):
        result = select_and_score_adaptive_batch(
            self.pool,
            query_ids=["query"],
            query_raw_features=self.query_raw,
            query_deep_features=self.query_deep,
            mode="nsg_pooled_topn",
            top_n=2,
            random_seed=42,
            sigma=self.sigma,
            sigma0=self.sigma0,
            epsilon=self.epsilon,
            is_smooth=True,
        )

        normalized_query = build_normalized_pooled_nsg_descriptors(
            self.query_raw,
            pool_size=2,
        )[0]
        similarities = torch.mv(
            self.pool.normalized_pooled_nsg_features,
            normalized_query,
        )
        expected_indices = sorted(
            range(len(self.pool.video_ids)),
            key=lambda index: (
                -float(similarities[index]),
                self.pool.video_ids[index].casefold(),
                index,
            ),
        )[:2]
        self.assertEqual(
            [selection.candidate_index for selection in result.selections[0]],
            expected_indices,
        )
        expected = slow_adaptive_mmd_scores(
            self.candidate_deep,
            self.candidate_raw,
            self.query_deep,
            self.query_raw,
            torch.tensor([expected_indices]),
            self.sigma,
            self.sigma0,
            self.epsilon,
        )
        torch.testing.assert_close(result.scores, expected, rtol=1e-12, atol=1e-12)

    def test_nsg_statistics_selection_flows_into_exact_mmd_score(self):
        result = select_and_score_adaptive_batch(
            self.pool,
            query_ids=["query"],
            query_raw_features=self.query_raw,
            query_deep_features=self.query_deep,
            mode="nsg_statistics_topn",
            top_n=2,
            random_seed=42,
            sigma=self.sigma,
            sigma0=self.sigma0,
            epsilon=self.epsilon,
            is_smooth=True,
        )

        normalized_query = build_normalized_nsg_statistical_descriptors(
            self.query_raw,
        )[0]
        similarities = torch.mv(
            self.pool.normalized_nsg_statistical_features,
            normalized_query,
        )
        expected_indices = sorted(
            range(len(self.pool.video_ids)),
            key=lambda index: (
                -float(similarities[index]),
                self.pool.video_ids[index].casefold(),
                index,
            ),
        )[:2]
        self.assertEqual(
            [selection.candidate_index for selection in result.selections[0]],
            expected_indices,
        )
        expected = slow_adaptive_mmd_scores(
            self.candidate_deep,
            self.candidate_raw,
            self.query_deep,
            self.query_raw,
            torch.tensor([expected_indices]),
            self.sigma,
            self.sigma0,
            self.epsilon,
        )
        torch.testing.assert_close(result.scores, expected, rtol=1e-12, atol=1e-12)

    def test_pooled_nsg_descriptor_preserves_frames_and_normalizes(self):
        raw = torch.tensor([
            [
                [[1.0, 3.0], [5.0, 7.0]],
                [[2.0, 4.0], [6.0, 8.0]],
            ]
        ])

        descriptor = build_normalized_pooled_nsg_descriptors(raw, pool_size=1)
        expected = torch.nn.functional.normalize(
            torch.tensor([[4.0, 5.0]]),
            p=2,
            dim=1,
        )

        self.assertEqual(tuple(descriptor.shape), (1, 2))
        torch.testing.assert_close(descriptor, expected)

    def test_pooled_nsg_descriptor_averages_channels_per_frame(self):
        raw = torch.tensor([
            [
                [
                    [[1.0, 3.0], [5.0, 7.0]],
                    [[3.0, 5.0], [7.0, 9.0]],
                ],
                [
                    [[2.0, 4.0], [6.0, 8.0]],
                    [[4.0, 6.0], [8.0, 10.0]],
                ],
            ]
        ])

        descriptor = build_normalized_pooled_nsg_descriptors(raw, pool_size=1)
        expected = torch.nn.functional.normalize(
            torch.tensor([[5.0, 6.0]]),
            p=2,
            dim=1,
        )

        self.assertEqual(tuple(descriptor.shape), (1, 2))
        torch.testing.assert_close(descriptor, expected)

    def test_pooled_nsg_descriptor_can_preserve_channels(self):
        raw = torch.tensor([
            [
                [
                    [[1.0, 3.0], [5.0, 7.0]],
                    [[3.0, 5.0], [7.0, 9.0]],
                ],
                [
                    [[2.0, 4.0], [6.0, 8.0]],
                    [[4.0, 6.0], [8.0, 10.0]],
                ],
            ]
        ])

        descriptor = build_normalized_pooled_nsg_descriptors(
            raw,
            pool_size=1,
            channel_reduction="none",
        )
        expected = torch.nn.functional.normalize(
            torch.tensor([[4.0, 6.0, 5.0, 7.0]]),
            p=2,
            dim=1,
        )

        self.assertEqual(tuple(descriptor.shape), (1, 4))
        torch.testing.assert_close(descriptor, expected)

    def test_pooled_nsg_descriptor_rejects_unknown_channel_reduction(self):
        with self.assertRaisesRegex(ValueError, "mean, none"):
            build_normalized_pooled_nsg_descriptors(
                self.candidate_raw,
                pool_size=1,
                channel_reduction="sum",
            )

    def test_full_resolution_none_matches_direct_flatten(self):
        generator = torch.Generator().manual_seed(13)
        raw = torch.randn(2, 3, 4, 5, 5, generator=generator)

        descriptor = build_normalized_pooled_nsg_descriptors(
            raw,
            pool_size=5,
            channel_reduction="none",
        )
        expected = torch.nn.functional.normalize(raw.flatten(1), p=2, dim=1)

        self.assertEqual(tuple(descriptor.shape), (2, 3 * 4 * 5 * 5))
        torch.testing.assert_close(descriptor, expected)

    def test_nsg_statistical_descriptor_has_expected_values_and_order(self):
        raw = torch.tensor([[[[[1.0, 2.0], [3.0, 4.0]]]]])
        statistics = ("mean", "std", "mean_abs", "rms", "max_abs")

        descriptor = build_normalized_nsg_statistical_descriptors(
            raw,
            statistics,
        )
        expected_raw = torch.tensor([[
            2.5,
            1.25 ** 0.5,
            2.5,
            7.5 ** 0.5,
            4.0,
        ]])
        expected = torch.nn.functional.normalize(expected_raw, p=2, dim=1)

        self.assertEqual(tuple(descriptor.shape), (1, 5))
        torch.testing.assert_close(descriptor, expected)

    def test_nsg_statistical_descriptor_preserves_frames_and_channels(self):
        raw = torch.arange(1, 1 + 2 * 3 * 2 * 2, dtype=torch.float32).reshape(
            1, 2, 3, 2, 2
        )
        descriptor = build_normalized_nsg_statistical_descriptors(
            raw,
            ("mean", "std"),
        )

        self.assertEqual(tuple(descriptor.shape), (1, 2 * 3 * 2))
        torch.testing.assert_close(
            torch.linalg.vector_norm(descriptor, dim=1),
            torch.ones(1),
        )

    def test_nsg_statistics_specification_validates_names_and_duplicates(self):
        self.assertEqual(
            normalize_nsg_statistics([" MEAN ", "Std"]),
            ("mean", "std"),
        )
        with self.assertRaisesRegex(ValueError, "unsupported"):
            normalize_nsg_statistics(["median"])
        with self.assertRaisesRegex(ValueError, "unique"):
            normalize_nsg_statistics(["mean", "mean"])

    def test_fixed_selection_is_identical_for_every_query(self):
        query_deep = self.query_deep.repeat(2, 1)
        query_raw = self.query_raw.repeat(2, 1, 1, 1)
        result = select_and_score_adaptive_batch(
            self.pool,
            query_ids=["A", "different-query"],
            query_raw_features=query_raw,
            query_deep_features=query_deep,
            mode="fixed_topn",
            top_n=2,
            random_seed=42,
            sigma=self.sigma,
            sigma0=self.sigma0,
            epsilon=self.epsilon,
            is_smooth=True,
        )

        self.assertEqual(result.selections[0], result.selections[1])
        self.assertEqual(
            [selection.candidate_index for selection in result.selections[0]],
            [0, 1],
        )

    def test_random_selection_is_independent_of_batch_repetition(self):
        arguments = dict(
            reference_pool=self.pool,
            query_ids=["query"],
            query_raw_features=self.query_raw,
            query_deep_features=self.query_deep,
            mode="random_topn",
            top_n=3,
            random_seed=9,
            sigma=self.sigma,
            sigma0=self.sigma0,
            epsilon=self.epsilon,
            is_smooth=True,
        )

        first = select_and_score_adaptive_batch(**arguments)
        second = select_and_score_adaptive_batch(**arguments)

        self.assertEqual(first.selections, second.selections)
        torch.testing.assert_close(first.scores, second.scores)

    def test_fixed_random_average_matches_manual_group_average(self):
        groups = build_fixed_random_groups(
            self.pool.video_ids,
            group_num=3,
            group_size=2,
            random_seed=42,
        )
        result = score_fixed_random_average_batch(
            self.pool,
            groups,
            query_ids=["query"],
            query_raw_features=self.query_raw,
            query_deep_features=self.query_deep,
            sigma=self.sigma,
            sigma0=self.sigma0,
            epsilon=self.epsilon,
            is_smooth=True,
        )

        manual_scores = []
        for group in groups:
            indices = torch.tensor(
                [[selection.candidate_index for selection in group.selections]]
            )
            manual_scores.append(
                slow_adaptive_mmd_scores(
                    self.candidate_deep,
                    self.candidate_raw,
                    self.query_deep,
                    self.query_raw,
                    indices,
                    self.sigma,
                    self.sigma0,
                    self.epsilon,
                )
            )
        manual_scores = torch.stack(manual_scores)

        torch.testing.assert_close(result.group_scores, manual_scores)
        torch.testing.assert_close(result.scores, manual_scores.mean(dim=0))
        torch.testing.assert_close(
            result.scores,
            result.mean_krr - 2 * result.mean_krq + result.kqq,
        )
        torch.testing.assert_close(
            result.mmd_score_std,
            manual_scores.std(dim=0, unbiased=False),
        )

        required_indices = sorted({
            selection.candidate_index
            for group in groups
            for selection in group.selections
        })
        candidate_to_compact = [-1] * len(self.pool.video_ids)
        for compact_index, candidate_index in enumerate(required_indices):
            candidate_to_compact[candidate_index] = compact_index
        compact_group_krr = []
        for group in groups:
            indices = torch.tensor([
                selection.candidate_index for selection in group.selections
            ])
            compact_group_krr.append(
                self.pool.kernel_matrix.index_select(0, indices)
                .index_select(1, indices)
                .mean()
            )
        compact_pool = CompactFixedRandomReferencePool(
            video_ids=self.pool.video_ids,
            raw_features=self.candidate_raw[required_indices],
            deep_features=self.candidate_deep[required_indices],
            candidate_to_compact=tuple(candidate_to_compact),
            group_numbers=tuple(group.group_number for group in groups),
            group_mean_krr=torch.stack(compact_group_krr),
        )
        compact_result = score_fixed_random_average_batch(
            compact_pool,
            groups,
            query_ids=["query"],
            query_raw_features=self.query_raw,
            query_deep_features=self.query_deep,
            sigma=self.sigma,
            sigma0=self.sigma0,
            epsilon=self.epsilon,
            is_smooth=True,
        )
        torch.testing.assert_close(compact_result.scores, result.scores)
        torch.testing.assert_close(compact_result.mean_krr, result.mean_krr)
        torch.testing.assert_close(compact_result.mean_krq, result.mean_krq)
        torch.testing.assert_close(compact_result.group_scores, result.group_scores)

    def test_fixed_random_average_rejects_query_reference_overlap(self):
        groups = build_fixed_random_groups(self.pool.video_ids, 1, 2, 42)
        with self.assertRaisesRegex(ValueError, "disjoint query and reference pools"):
            score_fixed_random_average_batch(
                self.pool,
                groups,
                query_ids=["A"],
                query_raw_features=self.query_raw,
                query_deep_features=self.query_deep,
                sigma=self.sigma,
                sigma0=self.sigma0,
                epsilon=self.epsilon,
                is_smooth=True,
            )

    def test_clip_mode_requires_both_candidate_and_query_embeddings(self):
        pool_without_clip = AdaptiveReferencePool(
            video_ids=self.pool.video_ids,
            raw_features=self.pool.raw_features,
            deep_features=self.pool.deep_features,
            kernel_matrix=self.pool.kernel_matrix,
        )
        with self.assertRaisesRegex(ValueError, "candidate CLIP embeddings"):
            select_and_score_adaptive_batch(
                pool_without_clip,
                ["query"],
                self.query_raw,
                self.query_deep,
                "clip_topn",
                2,
                0,
                self.sigma,
                self.sigma0,
                self.epsilon,
                True,
                query_clip_embeddings=torch.tensor([[1.0, 0.0]]),
            )

        with self.assertRaisesRegex(ValueError, "clip_bottomn requires"):
            select_and_score_adaptive_batch(
                pool_without_clip,
                ["query"],
                self.query_raw,
                self.query_deep,
                "clip_bottomn",
                2,
                0,
                self.sigma,
                self.sigma0,
                self.epsilon,
                True,
                query_clip_embeddings=torch.tensor([[1.0, 0.0]]),
            )

    def test_deep_feature_mode_requires_normalized_candidate_features(self):
        pool_without_normalized_deep = AdaptiveReferencePool(
            video_ids=self.pool.video_ids,
            raw_features=self.pool.raw_features,
            deep_features=self.pool.deep_features,
            kernel_matrix=self.pool.kernel_matrix,
        )
        with self.assertRaisesRegex(
                ValueError,
                "normalized candidate deep features"):
            select_and_score_adaptive_batch(
                pool_without_normalized_deep,
                ["query"],
                self.query_raw,
                self.query_deep,
                "deep_feature_topn",
                2,
                0,
                self.sigma,
                self.sigma0,
                self.epsilon,
                True,
            )

    def test_nsg_pooled_mode_requires_candidate_descriptors(self):
        pool_without_nsg_descriptors = AdaptiveReferencePool(
            video_ids=self.pool.video_ids,
            raw_features=self.pool.raw_features,
            deep_features=self.pool.deep_features,
            kernel_matrix=self.pool.kernel_matrix,
        )
        with self.assertRaisesRegex(
                ValueError,
                "normalized candidate pooled NSG features"):
            select_and_score_adaptive_batch(
                pool_without_nsg_descriptors,
                ["query"],
                self.query_raw,
                self.query_deep,
                "nsg_pooled_topn",
                2,
                0,
                self.sigma,
                self.sigma0,
                self.epsilon,
                True,
            )


if __name__ == "__main__":
    unittest.main()
