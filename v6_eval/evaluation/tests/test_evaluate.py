import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

import evaluate as ENTRY
from evaluation import clip_topn as CLIP_MODULE
from evaluation import fixed as MODULE

ORIGINAL_SPEC = importlib.util.spec_from_file_location(
    "nsg_vd_reference_selection_tested",
    Path("/root/autodl-tmp/NSG-VD/utils/reference_selection.py"),
)
ORIGINAL = importlib.util.module_from_spec(ORIGINAL_SPEC)
sys.modules[ORIGINAL_SPEC.name] = ORIGINAL
ORIGINAL_SPEC.loader.exec_module(ORIGINAL)


class EvaluationEntryPointTest(unittest.TestCase):
    def test_default_reference_mode_is_original(self):
        mode, remaining = ENTRY.split_reference_mode(["--package", "v6"])
        self.assertEqual(mode, "original")
        self.assertEqual(remaining, ["--package", "v6"])

    def test_clip_reference_mode_is_removed_before_dispatch(self):
        mode, remaining = ENTRY.split_reference_mode(
            ["--package", "v6", "--reference-mode", "clip_topn"]
        )
        self.assertEqual(mode, "clip_topn")
        self.assertEqual(remaining, ["--package", "v6"])

    def test_equals_style_reference_mode_is_supported(self):
        mode, remaining = ENTRY.split_reference_mode(
            ["--reference-mode=clip_topn", "--package", "v6"]
        )
        self.assertEqual(mode, "clip_topn")
        self.assertEqual(remaining, ["--package", "v6"])


class V6Table1AdapterTest(unittest.TestCase):
    def test_split_interval_is_filtered_without_backfilling(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            split_dir = root / "split/fake/Example"
            frame_root = root / "video_frames/fake/Example/test"
            cache_root = root / "nsg-vd/STEPS_5/fake/Example/test/input"
            split_dir.mkdir(parents=True)
            cache_root.mkdir(parents=True)
            (split_dir / "test_ids.txt").write_text(
                "first.mp4\nmissing.mp4\nlater.mp4\nignored.gif\n",
                encoding="utf-8",
            )
            for video_id in ("first", "later"):
                frame_dir = frame_root / video_id
                frame_dir.mkdir(parents=True)
                for index in range(8):
                    (frame_dir / f"frame{index}.jpg").touch()
                (cache_root / f"nsg_{video_id}.npy").touch()

            samples = MODULE.valid_split_samples(
                root,
                label="fake",
                model="Example",
                split="test",
                limit=2,
            )
            self.assertEqual([sample.video_id for sample in samples], ["first"])

    def test_vectorized_exact_scores_match_reference_implementation(self):
        generator = torch.Generator().manual_seed(42)
        reference = torch.rand((100, 100), generator=generator, dtype=torch.float64)
        reference = (reference + reference.T) / 2
        cross = torch.rand((3, 100), generator=generator, dtype=torch.float64)
        query = torch.rand((3,), generator=generator, dtype=torch.float64)

        diagonal = torch.cat(
            (reference.diagonal().expand(3, -1), query[:, None]), dim=1
        )
        row_sums = torch.cat(
            (
                reference.sum(1).expand(3, -1) + cross,
                cross.sum(1, keepdim=True) + query[:, None],
            ),
            dim=1,
        )
        vectorized = (
            diagonal
            + (diagonal.sum(1, keepdim=True) - diagonal) / 100
            - 2 * (row_sums - diagonal) / 100
        )
        for index in range(3):
            augmented = torch.cat(
                (
                    torch.cat((reference, cross[index, :, None]), dim=1),
                    torch.cat((cross[index], query[index, None]))[None],
                ),
                dim=0,
            )
            diag = augmented.diagonal()
            direct = (
                diag
                + (diag.sum() - diag) / 100
                - 2 * (augmented.sum(1) - diag) / 100
            )
            torch.testing.assert_close(vectorized[index], direct, rtol=0, atol=1e-14)

    def test_table1_selection_counts(self):
        data_root = Path("/root/autodl-tmp/Data/GenVideo")
        references = MODULE.valid_split_samples(
            data_root,
            label="real",
            model="MSR-VTT",
            split="val",
            limit=100,
        )
        reference_ids = {sample.video_id for sample in references}
        real, fake = MODULE.build_selection(
            data_root,
            exclude_real_ids=reference_ids,
            real_start_index=200,
        )
        self.assertEqual(len(real), 500)
        self.assertTrue(reference_ids.isdisjoint({sample.video_id for sample in real}))
        for generator in MODULE.GENERATORS:
            self.assertEqual(len(fake[generator]), 51 if generator == "Sora" else 500)

    def test_msrvtt_val100_reference_selection(self):
        data_root = Path("/root/autodl-tmp/Data/GenVideo")
        references = MODULE.valid_split_samples(
            data_root,
            label="real",
            model="MSR-VTT",
            split="val",
            limit=100,
        )
        self.assertEqual(len(references), 100)
        reference_ids = {sample.video_id for sample in references}
        self.assertEqual(len(reference_ids), 100)

        real, _ = MODULE.build_selection(
            data_root,
            exclude_real_ids=reference_ids,
            real_start_index=200,
        )
        self.assertEqual(len(real), 500)
        self.assertTrue(reference_ids.isdisjoint({sample.video_id for sample in real}))

    def test_k400_reference_and_real_selection(self):
        data_root = Path("/root/autodl-tmp/Data/GenVideo")
        references = MODULE.valid_split_samples(
            data_root,
            label="real",
            model="Kinetics-400",
            split="val",
            limit=100,
            start_index=0,
        )
        self.assertEqual(len(references), 100)
        reference_ids = {sample.video_id for sample in references}

        real, fake = MODULE.build_selection(
            data_root,
            exclude_real_ids=reference_ids,
            real_model="Kinetics-400",
            real_split="test",
            real_start_index=200,
            real_count=500,
        )
        self.assertEqual(len(real), 500)
        self.assertTrue(reference_ids.isdisjoint({sample.video_id for sample in real}))
        for generator in MODULE.GENERATORS:
            self.assertEqual(len(fake[generator]), 51 if generator == "Sora" else 500)


class ClipTopNEvaluationTest(unittest.TestCase):
    def test_selection_matches_nsg_vd_exactly(self):
        generator = torch.Generator().manual_seed(2026)
        candidate_ids = [f"video_{index:03d}.mp4" for index in range(105)]
        candidate_embeddings = torch.nn.functional.normalize(
            torch.randn((105, 32), generator=generator), dim=1
        )
        query_embedding = torch.nn.functional.normalize(
            torch.randn((32,), generator=generator), dim=0
        )
        query_id = candidate_ids[3]
        expected = ORIGINAL.select_clip_topn(
            candidate_ids,
            candidate_embeddings,
            query_id,
            query_embedding,
            100,
        )
        indices, similarities = CLIP_MODULE.select_clip_topn_indices(
            candidate_ids,
            candidate_embeddings,
            query_id,
            query_embedding,
            100,
        )
        self.assertEqual(indices, tuple(item.candidate_index for item in expected))
        self.assertEqual(
            similarities,
            tuple(item.similarity for item in expected),
        )
        self.assertNotIn(3, indices)

    def test_selection_tie_breaking_matches_nsg_vd(self):
        candidate_ids = ["z.mp4", "A.mp4", "m.mp4", "q.mp4"]
        candidate_embeddings = torch.tensor(
            [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
        )
        query_embedding = torch.tensor([1.0, 0.0])
        expected = ORIGINAL.select_clip_topn(
            candidate_ids,
            candidate_embeddings,
            "unseen.mp4",
            query_embedding,
            3,
        )
        indices, _ = CLIP_MODULE.select_clip_topn_indices(
            candidate_ids,
            candidate_embeddings,
            "unseen.mp4",
            query_embedding,
            3,
        )
        self.assertEqual(indices, tuple(item.candidate_index for item in expected))

    def test_adaptive_block_scores_match_direct_augmented_matrices(self):
        generator = torch.Generator().manual_seed(42)
        candidate = torch.rand((120, 120), generator=generator, dtype=torch.float64)
        candidate = (candidate + candidate.T) / 2
        indices = torch.stack(
            [torch.randperm(120, generator=generator)[:100] for _ in range(3)]
        )
        cross = torch.rand((3, 100), generator=generator, dtype=torch.float64)
        query_diagonal = torch.rand((3,), generator=generator, dtype=torch.float64)

        observed, p_values = CLIP_MODULE.exact_adaptive_block_results(
            candidate,
            indices,
            cross,
            query_diagonal,
        )
        for query_index in range(3):
            selected = indices[query_index]
            reference = candidate[selected[:, None], selected[None, :]]
            augmented = torch.cat(
                (
                    torch.cat((reference, cross[query_index, :, None]), dim=1),
                    torch.cat(
                        (cross[query_index], query_diagonal[query_index, None])
                    )[None],
                ),
                dim=0,
            )
            diagonal = augmented.diagonal()
            direct_scores = (
                diagonal
                + (diagonal.sum() - diagonal) / 100.0
                - 2.0 * (augmented.sum(1) - diagonal) / 100.0
            )
            torch.testing.assert_close(
                observed[query_index], direct_scores[-1], rtol=0, atol=1e-14
            )
            direct_p = (direct_scores >= direct_scores[-1]).double().mean()
            torch.testing.assert_close(
                p_values[query_index], direct_p, rtol=0, atol=0
            )

if __name__ == "__main__":
    unittest.main()
