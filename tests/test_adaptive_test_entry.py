import csv
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, Dataset
from omegaconf import OmegaConf

from test_dMMD import (
    _build_adaptive_reference_pool,
    _build_compact_fixed_random_reference_pool,
    _build_decision_scores,
    _cache_query_clip_features,
    _collect_query_clip_cache_requests,
    _evaluation_mode,
    _fixed_random_groups_hash,
    _merge_clip_cache_requests,
    _nsg_channel_reduction,
    _nsg_pool_size,
    _nsg_statistics,
    _original_reference_options,
    _real_only_metrics,
    _reference_selection_mode,
    _save_fixed_random_outputs,
    _scoring_options,
    _score_original_real_query_loader,
    test_adaptive_dMMD,
    test_dMMD as run_legacy_dMMD,
)
from utils.adaptive_evaluation import (
    AdaptiveReferencePool,
    build_normalized_nsg_statistical_descriptors,
    build_normalized_pooled_nsg_descriptors,
)
from utils.adaptive_mmd import precompute_candidate_kernel_matrix
from utils.reference_selection import build_fixed_random_groups


class _QueryDataset(Dataset):
    def __init__(self, features, label, prefix):
        self.features = features
        self.label = label
        self.prefix = prefix
        self.video_ids = tuple(
            f"{self.prefix}_{index}" for index in range(self.features.shape[0])
        )

    def __len__(self):
        return self.features.shape[0]

    def __getitem__(self, index):
        return (
            self.features[index],
            torch.tensor([self.label], dtype=torch.float32),
            f"{self.prefix}_{index}",
        )


class _FlattenNet(torch.nn.Module):
    def forward(self, inputs, out_feature=False):
        features = inputs.flatten(1)
        return inputs, features


class _EvaluationModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.tensor(0.0))
        self.net = _FlattenNet()
        self.register_buffer("sigma", torch.tensor(2.0))
        self.register_buffer("sigma0_u", torch.tensor(0.5))
        self.register_buffer("ep", torch.tensor(0.1))
        self.is_smooth = True


class AdaptiveTestEntryTest(unittest.TestCase):
    def setUp(self):
        candidate_raw = torch.tensor(
            [
                [[[0.05, 0.0]]],
                [[[0.2, 0.1]]],
                [[[0.7, 0.8]]],
                [[[1.0, 1.0]]],
            ]
        )
        candidate_deep = candidate_raw.flatten(1)
        kernel = precompute_candidate_kernel_matrix(
            candidate_deep,
            candidate_raw,
            sigma=2.0,
            sigma0=0.5,
            epsilon=0.1,
            block_size=2,
        )
        self.pool = AdaptiveReferencePool(
            video_ids=("candidate_0", "candidate_1", "candidate_2", "candidate_3"),
            raw_features=candidate_raw,
            deep_features=candidate_deep,
            kernel_matrix=kernel,
            normalized_deep_features=torch.nn.functional.normalize(
                candidate_deep,
                p=2,
                dim=1,
            ),
            normalized_pooled_nsg_features=(
                build_normalized_pooled_nsg_descriptors(
                    candidate_raw,
                    pool_size=2,
                )
            ),
            nsg_pool_size=2,
            normalized_nsg_statistical_features=(
                build_normalized_nsg_statistical_descriptors(candidate_raw)
            ),
            nsg_statistics=("mean", "std", "mean_abs", "rms", "max_abs"),
        )
        self.model = _EvaluationModel()
        real = torch.tensor([[[[0.1, 0.0]]], [[[0.3, 0.2]]]])
        fake = torch.tensor([[[[1.5, 1.5]]], [[[2.0, 2.0]]]])
        self.loaders = {
            "real": DataLoader(_QueryDataset(real, 0, "real"), batch_size=2),
            "fake": DataLoader(_QueryDataset(fake, 1, "fake"), batch_size=2),
        }
        self.selection_cfg = SimpleNamespace(top_n=2, random_seed=42)

    def test_random_mode_produces_metrics_and_auditable_rows(self):
        metrics, query_rows, selection_rows = test_adaptive_dMMD(
            self.model,
            self.loaders,
            self.pool,
            "random_topn",
            self.selection_cfg,
            "SyntheticGenerator",
            "/tmp/checkpoint.pth",
            "abc123",
        )

        self.assertEqual(set(metrics), {"precision", "recall", "f1", "accuracy", "auroc"})
        self.assertEqual(len(query_rows), 4)
        self.assertEqual(len(selection_rows), 4 * self.selection_cfg.top_n)
        self.assertEqual({row["query_label"] for row in query_rows}, {0, 1})
        self.assertTrue(all(row["reference_mode"] == "random_topn" for row in query_rows))
        self.assertTrue(all(row["checkpoint_hash"] == "abc123" for row in query_rows))
        self.assertTrue(all(row["kqq"] == 1.0 for row in query_rows))
        self.assertEqual(
            set(query_rows[0]),
            {
                "generator", "query_id", "query_label", "mmd_score",
                "decision_score", "score_mode", "mean_krr", "mean_krq",
                "kqq", "prediction", "threshold", "reference_mode",
                "top_n", "random_seed", "candidate_pool_size",
                "checkpoint_path", "checkpoint_hash",
            },
        )
        self.assertEqual(
            set(selection_rows[0]),
            {
                "generator", "query_id", "query_label", "reference_id",
                "candidate_index", "rank", "clip_similarity",
                "reference_mode", "top_n", "random_seed",
            },
        )
        for row in query_rows:
            self.assertAlmostEqual(
                row["mmd_score"],
                row["mean_krr"] - 2 * row["mean_krq"] + row["kqq"],
                places=6,
            )
            self.assertAlmostEqual(row["decision_score"], row["mmd_score"])
            self.assertEqual(row["score_mode"], "mmd")
            self.assertEqual(row["threshold"], 1.0)

    def test_krq_only_uses_one_minus_mean_krq_without_overwriting_mmd(self):
        threshold = 0.35
        metrics, query_rows, _ = test_adaptive_dMMD(
            self.model,
            self.loaders,
            self.pool,
            "random_topn",
            self.selection_cfg,
            "SyntheticGenerator",
            "/tmp/checkpoint.pth",
            "abc123",
            scoring_mode="krq_only",
            scoring_threshold=threshold,
        )

        self.assertEqual(set(metrics), {"precision", "recall", "f1", "accuracy", "auroc"})
        for row in query_rows:
            self.assertAlmostEqual(
                row["mmd_score"],
                row["mean_krr"] - 2 * row["mean_krq"] + row["kqq"],
                places=6,
            )
            self.assertAlmostEqual(
                row["decision_score"],
                1.0 - row["mean_krq"],
                places=6,
            )
            self.assertEqual(row["prediction"], int(row["decision_score"] > threshold))
            self.assertEqual(row["score_mode"], "krq_only")
            self.assertEqual(row["threshold"], threshold)

    def test_deep_feature_topn_supports_krq_only_and_auditable_similarity(self):
        threshold = 0.35
        metrics, query_rows, selection_rows = test_adaptive_dMMD(
            self.model,
            self.loaders,
            self.pool,
            "deep_feature_topn",
            self.selection_cfg,
            "SyntheticGenerator",
            "/tmp/checkpoint.pth",
            "abc123",
            scoring_mode="krq_only",
            scoring_threshold=threshold,
        )

        self.assertEqual(set(metrics), {"precision", "recall", "f1", "accuracy", "auroc"})
        self.assertEqual(len(query_rows), 4)
        self.assertEqual(len(selection_rows), 4 * self.selection_cfg.top_n)
        self.assertTrue(
            all(row["reference_mode"] == "deep_feature_topn" for row in query_rows)
        )
        self.assertTrue(
            all("deep_feature_similarity" in row for row in selection_rows)
        )
        self.assertTrue(all("clip_similarity" not in row for row in selection_rows))
        for row in query_rows:
            self.assertAlmostEqual(
                row["mmd_score"],
                row["mean_krr"] - 2 * row["mean_krq"] + row["kqq"],
                places=6,
            )
            self.assertAlmostEqual(
                row["decision_score"],
                1.0 - row["mean_krq"],
                places=6,
            )
            self.assertEqual(row["prediction"], int(row["decision_score"] > threshold))

    def test_nsg_pooled_topn_supports_krq_only_and_auditable_similarity(self):
        threshold = 0.35
        metrics, query_rows, selection_rows = test_adaptive_dMMD(
            self.model,
            self.loaders,
            self.pool,
            "nsg_pooled_topn",
            self.selection_cfg,
            "SyntheticGenerator",
            "/tmp/checkpoint.pth",
            "abc123",
            scoring_mode="krq_only",
            scoring_threshold=threshold,
        )

        self.assertEqual(set(metrics), {"precision", "recall", "f1", "accuracy", "auroc"})
        self.assertEqual(len(query_rows), 4)
        self.assertEqual(len(selection_rows), 4 * self.selection_cfg.top_n)
        self.assertTrue(
            all(row["reference_mode"] == "nsg_pooled_topn" for row in query_rows)
        )
        self.assertTrue(all(row["nsg_pool_size"] == 2 for row in query_rows))
        self.assertTrue(
            all(row["nsg_channel_reduction"] == "mean" for row in query_rows)
        )
        self.assertTrue(all("nsg_similarity" in row for row in selection_rows))
        self.assertTrue(all(row["nsg_pool_size"] == 2 for row in selection_rows))
        self.assertTrue(
            all(row["nsg_channel_reduction"] == "mean" for row in selection_rows)
        )
        self.assertTrue(all("clip_similarity" not in row for row in selection_rows))
        for row in query_rows:
            self.assertAlmostEqual(
                row["mmd_score"],
                row["mean_krr"] - 2 * row["mean_krq"] + row["kqq"],
                places=6,
            )
            self.assertAlmostEqual(
                row["decision_score"],
                1.0 - row["mean_krq"],
                places=6,
            )
            self.assertEqual(row["prediction"], int(row["decision_score"] > threshold))

    def test_nsg_statistics_topn_supports_krq_only_and_auditable_similarity(self):
        threshold = 0.35
        metrics, query_rows, selection_rows = test_adaptive_dMMD(
            self.model,
            self.loaders,
            self.pool,
            "nsg_statistics_topn",
            self.selection_cfg,
            "SyntheticGenerator",
            "/tmp/checkpoint.pth",
            "abc123",
            scoring_mode="krq_only",
            scoring_threshold=threshold,
        )

        expected_statistics = "mean|std|mean_abs|rms|max_abs"
        self.assertEqual(set(metrics), {"precision", "recall", "f1", "accuracy", "auroc"})
        self.assertEqual(len(query_rows), 4)
        self.assertEqual(len(selection_rows), 4 * self.selection_cfg.top_n)
        self.assertTrue(
            all(row["reference_mode"] == "nsg_statistics_topn" for row in query_rows)
        )
        self.assertTrue(
            all(row["nsg_statistics"] == expected_statistics for row in query_rows)
        )
        self.assertTrue(
            all("nsg_statistical_similarity" in row for row in selection_rows)
        )
        self.assertTrue(
            all(row["nsg_statistics"] == expected_statistics for row in selection_rows)
        )
        self.assertTrue(all("clip_similarity" not in row for row in selection_rows))
        for row in query_rows:
            self.assertAlmostEqual(
                row["mmd_score"],
                row["mean_krr"] - 2 * row["mean_krq"] + row["kqq"],
                places=6,
            )
            self.assertAlmostEqual(
                row["decision_score"],
                1.0 - row["mean_krq"],
                places=6,
            )
            self.assertEqual(row["prediction"], int(row["decision_score"] > threshold))

    def test_fixed_mode_uses_one_shared_reference_set(self):
        metrics, query_rows, selection_rows = test_adaptive_dMMD(
            self.model,
            self.loaders,
            self.pool,
            "fixed_topn",
            self.selection_cfg,
            "SyntheticGenerator",
            "/tmp/checkpoint.pth",
            "abc123",
        )

        self.assertEqual(set(metrics), {"precision", "recall", "f1", "accuracy", "auroc"})
        self.assertEqual(len(query_rows), 4)
        selections_by_query = {}
        for row in selection_rows:
            key = (row["query_id"], row["query_label"])
            selections_by_query.setdefault(key, []).append(row["reference_id"])
        self.assertEqual(len(selections_by_query), 4)
        self.assertEqual(
            {tuple(reference_ids) for reference_ids in selections_by_query.values()},
            {("candidate_0", "candidate_1")},
        )
        self.assertEqual(
            {row["candidate_index"] for row in selection_rows},
            {0, 1},
        )

    def test_fixed_random_average_returns_averaged_and_per_group_scores(self):
        groups = build_fixed_random_groups(
            self.pool.video_ids,
            group_num=3,
            group_size=2,
            random_seed=42,
        )
        groups_hash = _fixed_random_groups_hash(groups)

        metrics, query_rows, group_score_rows = test_adaptive_dMMD(
            self.model,
            self.loaders,
            self.pool,
            "fixed_random_average",
            self.selection_cfg,
            "SyntheticGenerator",
            "/tmp/checkpoint.pth",
            "abc123",
            fixed_random_groups=groups,
            reference_groups_hash=groups_hash,
        )

        self.assertEqual(set(metrics), {"precision", "recall", "f1", "accuracy", "auroc"})
        self.assertEqual(len(query_rows), 4)
        self.assertEqual(len(group_score_rows), 4 * len(groups))
        self.assertTrue(all(row["group_num"] == 3 for row in query_rows))
        self.assertTrue(all(row["group_size"] == 2 for row in query_rows))
        self.assertTrue(all("top_n" not in row for row in query_rows))
        self.assertTrue(
            all(row["reference_groups_hash"] == groups_hash for row in query_rows)
        )
        for row in query_rows:
            self.assertAlmostEqual(
                row["mmd_score"],
                row["mean_krr"] - 2 * row["mean_krq"] + row["kqq"],
                places=6,
            )
            matching_scores = [
                item["mmd_score"]
                for item in group_score_rows
                if item["query_id"] == row["query_id"]
                and item["query_label"] == row["query_label"]
            ]
            self.assertEqual(len(matching_scores), 3)
            self.assertAlmostEqual(
                row["mmd_score"],
                sum(matching_scores) / len(matching_scores),
                places=6,
            )
            self.assertAlmostEqual(row["mmd_score_min"], min(matching_scores))
            self.assertAlmostEqual(row["mmd_score_max"], max(matching_scores))

    def test_compact_fixed_random_pool_loads_only_group_union(self):
        groups = build_fixed_random_groups(
            self.pool.video_ids,
            group_num=1,
            group_size=2,
            random_seed=42,
        )
        candidate_loader = DataLoader(
            _QueryDataset(self.pool.raw_features, 0, "candidate"),
            batch_size=2,
            shuffle=False,
        )
        compact_pool = _build_compact_fixed_random_reference_pool(
            self.model,
            candidate_loader,
            groups,
            torch.device("cpu"),
        )

        selected_indices = sorted(
            selection.candidate_index for selection in groups[0].selections
        )
        self.assertEqual(compact_pool.video_ids, self.pool.video_ids)
        self.assertEqual(compact_pool.raw_features.shape[0], 2)
        torch.testing.assert_close(
            compact_pool.raw_features,
            self.pool.raw_features[selected_indices],
        )
        full_indices = torch.tensor([
            selection.candidate_index for selection in groups[0].selections
        ])
        expected_krr = (
            self.pool.kernel_matrix.index_select(0, full_indices)
            .index_select(1, full_indices)
            .mean()
        )
        torch.testing.assert_close(compact_pool.group_mean_krr[0], expected_krr)

    def test_full_reference_pool_normalizes_deep_features_only_when_requested(self):
        candidate_loader = DataLoader(
            _QueryDataset(self.pool.raw_features, 0, "candidate"),
            batch_size=2,
            shuffle=False,
        )

        legacy_pool = _build_adaptive_reference_pool(
            self.model,
            candidate_loader,
            torch.device("cpu"),
            kernel_block_size=2,
        )
        self.assertIsNone(legacy_pool.normalized_deep_features)
        self.assertIsNone(legacy_pool.normalized_pooled_nsg_features)

        deep_selection_pool = _build_adaptive_reference_pool(
            self.model,
            candidate_loader,
            torch.device("cpu"),
            kernel_block_size=2,
            normalize_deep_features=True,
        )
        torch.testing.assert_close(
            deep_selection_pool.deep_features,
            legacy_pool.deep_features,
        )
        torch.testing.assert_close(
            torch.linalg.vector_norm(
                deep_selection_pool.normalized_deep_features,
                dim=1,
            ),
            torch.ones(len(self.pool.video_ids)),
        )
        self.assertIsNone(deep_selection_pool.normalized_pooled_nsg_features)

        nsg_selection_pool = _build_adaptive_reference_pool(
            self.model,
            candidate_loader,
            torch.device("cpu"),
            kernel_block_size=2,
            nsg_pool_size=2,
            nsg_channel_reduction="none",
        )
        self.assertIsNone(nsg_selection_pool.normalized_deep_features)
        self.assertEqual(nsg_selection_pool.nsg_pool_size, 2)
        self.assertEqual(nsg_selection_pool.nsg_channel_reduction, "none")
        torch.testing.assert_close(
            torch.linalg.vector_norm(
                nsg_selection_pool.normalized_pooled_nsg_features,
                dim=1,
            ),
            torch.ones(len(self.pool.video_ids)),
        )
        torch.testing.assert_close(
            nsg_selection_pool.raw_features,
            legacy_pool.raw_features,
        )
        statistics_selection_pool = _build_adaptive_reference_pool(
            self.model,
            candidate_loader,
            torch.device("cpu"),
            kernel_block_size=2,
            nsg_statistics=("mean", "std"),
        )
        self.assertEqual(
            statistics_selection_pool.nsg_statistics,
            ("mean", "std"),
        )
        self.assertEqual(
            tuple(statistics_selection_pool.normalized_nsg_statistical_features.shape),
            (len(self.pool.video_ids), 2),
        )
        torch.testing.assert_close(
            nsg_selection_pool.deep_features,
            legacy_pool.deep_features,
        )

    def test_fixed_random_outputs_are_compact_and_auditable(self):
        groups = build_fixed_random_groups(
            self.pool.video_ids,
            group_num=3,
            group_size=2,
            random_seed=42,
        )
        groups_hash = _fixed_random_groups_hash(groups)
        with tempfile.TemporaryDirectory() as temporary_directory:
            cfg = OmegaConf.create({
                "log_path": temporary_directory,
                "reference_selection": {
                    "random_groups_output_file": "fixed_random_reference_groups.csv",
                    "random_group_scores_output_file": "fixed_random_group_scores.csv",
                },
            })
            score_rows = [{
                "query_id": "query",
                "group_number": 1,
                "mmd_score": 0.5,
            }]
            _save_fixed_random_outputs(cfg, groups, groups_hash, score_rows)

            groups_path = Path(temporary_directory) / "fixed_random_reference_groups.csv"
            scores_path = Path(temporary_directory) / "fixed_random_group_scores.csv"
            with groups_path.open(newline="") as file:
                saved_groups = list(csv.DictReader(file))
            with scores_path.open(newline="") as file:
                saved_scores = list(csv.DictReader(file))

            self.assertEqual(len(saved_groups), 3 * 2)
            self.assertEqual(len(saved_scores), 1)
            self.assertEqual(
                {row["reference_groups_hash"] for row in saved_groups},
                {groups_hash},
            )
            self.assertEqual({row["group_num"] for row in saved_groups}, {"3"})
            self.assertEqual({row["group_size"] for row in saved_groups}, {"2"})

    def test_original_mode_can_return_id_aligned_query_rows(self):
        legacy_metrics = run_legacy_dMMD(
            self.model,
            self.loaders,
            self.pool.deep_features[:2],
            self.pool.raw_features[:2],
        )
        metrics, query_rows = run_legacy_dMMD(
            self.model,
            self.loaders,
            self.pool.deep_features[:2],
            self.pool.raw_features[:2],
            return_query_rows=True,
            generator_name="SyntheticGenerator",
            checkpoint_path="/tmp/checkpoint.pth",
            checkpoint_hash="abc123",
        )

        self.assertEqual(metrics, legacy_metrics)
        self.assertEqual(set(metrics), {"precision", "recall", "f1", "accuracy", "auroc"})
        self.assertEqual(len(query_rows), 4)
        self.assertEqual(
            {(row["query_id"], row["query_label"]) for row in query_rows},
            {("real_0", 0), ("real_1", 0), ("fake_0", 1), ("fake_1", 1)},
        )
        self.assertTrue(all(row["reference_mode"] == "original" for row in query_rows))
        self.assertTrue(all(row["top_n"] == 2 for row in query_rows))
        self.assertTrue(all(row["checkpoint_hash"] == "abc123" for row in query_rows))
        for row in query_rows:
            self.assertAlmostEqual(
                row["mmd_score"],
                row["mean_krr"] - 2 * row["mean_krq"] + row["kqq"],
                places=6,
            )
            self.assertAlmostEqual(row["decision_score"], row["mmd_score"])
            self.assertEqual(row["score_mode"], "mmd")

    def test_original_mode_supports_krq_only_without_changing_mmd_components(self):
        threshold = 0.35
        _, query_rows = run_legacy_dMMD(
            self.model,
            self.loaders,
            self.pool.deep_features[:2],
            self.pool.raw_features[:2],
            return_query_rows=True,
            generator_name="SyntheticGenerator",
            checkpoint_path="/tmp/checkpoint.pth",
            checkpoint_hash="abc123",
            scoring_mode="krq_only",
            scoring_threshold=threshold,
        )

        for row in query_rows:
            self.assertAlmostEqual(
                row["mmd_score"],
                row["mean_krr"] - 2 * row["mean_krq"] + row["kqq"],
                places=6,
            )
            self.assertAlmostEqual(
                row["decision_score"],
                1.0 - row["mean_krq"],
                places=6,
            )
            self.assertEqual(row["prediction"], int(row["decision_score"] > threshold))
            self.assertEqual(row["score_mode"], "krq_only")

    def test_missing_reference_configuration_falls_back_to_original(self):
        self.assertEqual(_reference_selection_mode({}), "original")

    def test_original_reference_options_preserve_legacy_defaults(self):
        cfg = OmegaConf.create({"data": {"ref_load_len": 100}})

        self.assertEqual(_original_reference_options(cfg), {
            "split": "val",
            "start_idx": 0,
            "load_len": 100,
            "ids_file": None,
        })

    def test_original_reference_options_accept_custom_selection(self):
        cfg = OmegaConf.create({
            "data": {"ref_load_len": 100},
            "original_reference": {
                "split": "test",
                "start_idx": 200,
                "load_len": 75,
                "ids_file": "/tmp/reference_ids.txt",
            },
        })

        self.assertEqual(_original_reference_options(cfg), {
            "split": "test",
            "start_idx": 200,
            "load_len": 75,
            "ids_file": "/tmp/reference_ids.txt",
        })

    def test_original_reference_options_reject_invalid_values(self):
        invalid_configs = (
            ({"split": "invalid", "start_idx": 0, "load_len": 100}, "split"),
            ({"split": "val", "start_idx": -1, "load_len": 100}, "start_idx"),
            ({"split": "val", "start_idx": 0, "load_len": 0}, "load_len"),
            ({"split": "val", "start_idx": 0, "load_len": 100, "ids_file": ""}, "ids_file"),
        )
        for original_reference, message in invalid_configs:
            cfg = OmegaConf.create({
                "data": {"ref_load_len": 100},
                "original_reference": original_reference,
            })
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    _original_reference_options(cfg)

    def test_missing_evaluation_configuration_preserves_standard_mode(self):
        self.assertEqual(_evaluation_mode({}), "standard")

    def test_missing_scoring_configuration_preserves_legacy_mmd(self):
        self.assertEqual(_scoring_options({}), ("mmd", 1.0))

    def test_scoring_configuration_accepts_krq_only_and_custom_threshold(self):
        cfg = OmegaConf.create({
            "scoring": {"mode": "krq_only", "threshold": 0.42},
        })

        self.assertEqual(_scoring_options(cfg), ("krq_only", 0.42))

    def test_nsg_pool_size_defaults_and_validates(self):
        self.assertEqual(_nsg_pool_size(OmegaConf.create({})), 14)
        self.assertEqual(
            _nsg_pool_size(OmegaConf.create({"nsg_pool_size": 28})),
            28,
        )
        for invalid in (True, 0, -1, 1.5, "14"):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    _nsg_pool_size(OmegaConf.create({"nsg_pool_size": invalid}))

    def test_nsg_channel_reduction_defaults_normalizes_and_validates(self):
        self.assertEqual(_nsg_channel_reduction(OmegaConf.create({})), "mean")
        self.assertEqual(
            _nsg_channel_reduction(
                OmegaConf.create({"nsg_channel_reduction": " NONE "})
            ),
            "none",
        )
        for invalid in (None, True, "sum", 3):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "mean, none"):
                    _nsg_channel_reduction(
                        OmegaConf.create({"nsg_channel_reduction": invalid})
                    )

    def test_nsg_statistics_defaults_normalizes_and_validates(self):
        self.assertEqual(
            _nsg_statistics(OmegaConf.create({})),
            ("mean", "std", "mean_abs", "rms", "max_abs"),
        )
        self.assertEqual(
            _nsg_statistics(OmegaConf.create({"nsg_statistics": [" RMS ", "Mean"]})),
            ("rms", "mean"),
        )
        for invalid in ([], "mean", ["median"], ["mean", "mean"]):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    _nsg_statistics(OmegaConf.create({"nsg_statistics": invalid}))

    def test_scoring_configuration_rejects_unknown_mode_and_nonfinite_threshold(self):
        with self.assertRaisesRegex(ValueError, "scoring.mode"):
            _scoring_options(OmegaConf.create({
                "scoring": {"mode": "unknown", "threshold": 1.0},
            }))
        with self.assertRaisesRegex(ValueError, "finite"):
            _scoring_options(OmegaConf.create({
                "scoring": {"mode": "mmd", "threshold": float("nan")},
            }))

    def test_decision_score_builder_preserves_mmd_and_transforms_krq(self):
        mmd_scores = torch.tensor([0.2, 1.3])
        mean_krq = torch.tensor([0.8, 0.25])

        self.assertIs(_build_decision_scores(mmd_scores, mean_krq, "mmd"), mmd_scores)
        torch.testing.assert_close(
            _build_decision_scores(mmd_scores, mean_krq, "krq_only"),
            torch.tensor([0.2, 0.75]),
        )
        with self.assertRaisesRegex(ValueError, "requires mean_krq"):
            _build_decision_scores(mmd_scores, None, "krq_only")

    def test_clip_cache_requests_merge_repeated_real_queries(self):
        requests = _merge_clip_cache_requests([
            ("real", "MSR-VTT", "test", ("Video1", "video2")),
            ("fake", "GenA", "test", ("fake1",)),
            ("real", "MSR-VTT", "test", ("video1", "video3")),
        ])

        self.assertEqual(requests, [
            ("real", "MSR-VTT", "test", ("Video1", "video2", "video3")),
            ("fake", "GenA", "test", ("fake1",)),
        ])

    def test_real_only_clip_cache_request_uses_effective_dataset_ids(self):
        loader = DataLoader(_QueryDataset(
            torch.zeros(2, 1, 2), 0, "real"
        ), batch_size=2)
        loader.dataset.video_ids = ["kept_a", "kept_b"]
        cfg = OmegaConf.create({
            "real_only": {"real_model": "Kinetics-400", "split": "test"},
        })

        requests = _collect_query_clip_cache_requests(
            "real_only", cfg, real_only_loader=loader
        )

        self.assertEqual(requests, [
            ("real", "Kinetics-400", "test", ("kept_a", "kept_b")),
        ])

    def test_query_clip_precache_extracts_missing_then_skips_existing(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_root = root / "GenVideo"
            split_file = data_root / "split/real/MSR-VTT/test_ids.txt"
            split_file.parent.mkdir(parents=True)
            split_file.write_text("Video_A.mp4\nvideo_b.mp4\n", encoding="utf-8")
            for video_id in ("Video_A", "video_b"):
                frame_dir = data_root / f"video_frames/real/MSR-VTT/test/{video_id}"
                frame_dir.mkdir(parents=True)
                for frame_index in range(8):
                    (frame_dir / f"{frame_index:03d}.jpg").touch()

            cfg = OmegaConf.create({
                "data": {
                    "data_path": str(data_root),
                    "dataset_name": "GenVideo",
                },
                "reference_selection": {
                    "feature_cache_dir": str(data_root / "clip_features"),
                    "clip_model_name": "Fake-CLIP",
                    "clip_pretrained": "fake-weights",
                    "clip_num_frames": 8,
                    "clip_batch_size": 4,
                    "auto_cache_query_features": True,
                },
            })
            fake_model = SimpleNamespace(
                visual=SimpleNamespace(output_dim=3),
            )
            requests = [
                ("real", "MSR-VTT", "test", ("Video_A", "video_b")),
            ]

            with patch(
                    "test_dMMD.load_open_clip_model",
                    return_value=(fake_model, object(), "test-version")) as load_mock, patch(
                    "test_dMMD.encode_video_frames",
                    return_value=torch.tensor([1.0, 0.0, 0.0])) as encode_mock:
                _cache_query_clip_features(cfg, requests, torch.device("cpu"))
                self.assertEqual(load_mock.call_count, 1)
                self.assertEqual(encode_mock.call_count, 2)

            with patch(
                    "test_dMMD.load_open_clip_model",
                    side_effect=AssertionError("OpenCLIP must not reload")) as load_mock, patch(
                    "test_dMMD.encode_video_frames",
                    side_effect=AssertionError("Cached videos must not be re-encoded")) as encode_mock:
                _cache_query_clip_features(cfg, requests, torch.device("cpu"))
                load_mock.assert_not_called()
                encode_mock.assert_not_called()

    def test_real_only_metrics_report_true_negatives_and_false_positives(self):
        metrics = _real_only_metrics(torch.tensor([0.2, 1.0, 1.1, 2.0]))

        self.assertEqual(metrics["num_real"], 4)
        self.assertEqual(metrics["true_negatives"], 2)
        self.assertEqual(metrics["false_positives"], 2)
        self.assertEqual(metrics["tnr"], 0.5)
        self.assertEqual(metrics["fpr"], 0.5)
        self.assertAlmostEqual(metrics["mean_mmd_score"], 1.075)

    def test_real_only_metrics_use_configured_threshold(self):
        metrics = _real_only_metrics(
            torch.tensor([0.2, 0.5, 0.7]),
            threshold=0.5,
        )

        self.assertEqual(metrics["true_negatives"], 2)
        self.assertEqual(metrics["false_positives"], 1)

    def test_original_real_only_scorer_returns_one_row_per_real_query(self):
        real = torch.tensor([[[[0.1, 0.0]]], [[[0.3, 0.2]]]])
        loader = DataLoader(_QueryDataset(real, 0, "real"), batch_size=2)

        scores, rows, metrics = _score_original_real_query_loader(
            self.model,
            loader,
            self.pool.deep_features[:2],
            self.pool.raw_features[:2],
            "SyntheticReal",
            "/tmp/checkpoint.pth",
            "abc123",
        )

        self.assertEqual(len(scores), 2)
        self.assertEqual(len(rows), 2)
        self.assertEqual(metrics["num_real"], 2)
        self.assertEqual({row["query_label"] for row in rows}, {0})
        self.assertEqual({row["query_id"] for row in rows}, {"real_0", "real_1"})
        self.assertTrue(all(row["reference_mode"] == "original" for row in rows))
        for row in rows:
            self.assertAlmostEqual(
                row["mmd_score"],
                row["mean_krr"] - 2 * row["mean_krq"] + row["kqq"],
                places=6,
            )

    def test_original_real_only_scorer_supports_krq_only(self):
        real = torch.tensor([[[[0.1, 0.0]]], [[[0.3, 0.2]]]])
        loader = DataLoader(_QueryDataset(real, 0, "real"), batch_size=2)
        threshold = 0.35

        decision_scores, rows, metrics = _score_original_real_query_loader(
            self.model,
            loader,
            self.pool.deep_features[:2],
            self.pool.raw_features[:2],
            "SyntheticReal",
            "/tmp/checkpoint.pth",
            "abc123",
            scoring_mode="krq_only",
            scoring_threshold=threshold,
        )

        torch.testing.assert_close(
            decision_scores,
            torch.tensor([row["decision_score"] for row in rows]),
        )
        self.assertAlmostEqual(
            metrics["mean_mmd_score"],
            sum(row["mmd_score"] for row in rows) / len(rows),
            places=6,
        )
        self.assertAlmostEqual(
            metrics["mean_decision_score"],
            sum(row["decision_score"] for row in rows) / len(rows),
            places=6,
        )
        for row in rows:
            self.assertAlmostEqual(row["decision_score"], 1.0 - row["mean_krq"])
            self.assertEqual(row["prediction"], int(row["decision_score"] > threshold))


if __name__ == "__main__":
    unittest.main()
