#!/usr/bin/env python3
"""Evaluate a portable v6 NSG detector in the NSG-VD Table 1 layout.

The adapter deliberately imports the model and scoring implementation from the
selected inference package. It does not translate the checkpoint into the
original NSG-VD checkpoint format and does not modify NSG-VD source code.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score


GENERATORS = [
    "ModelScope",
    "MorphStudio",
    "MoonValley",
    "HotShot",
    "Show_1",
    "Gen2",
    "Crafter",
    "Lavie",
    "Sora",
    "WildScrape",
]
METRICS = ["Recall", "Accuracy", "F1", "AUROC"]


@dataclass(frozen=True)
class Sample:
    video_id: str
    path: Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for piece in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(piece)
    return digest.hexdigest()


def valid_split_samples(
    data_root: Path,
    *,
    label: str,
    model: str,
    split: str,
    limit: int,
    exclude_ids: set[str] | None = None,
    start_index: int = 0,
) -> list[Sample]:
    split_file = data_root / "split" / label / model / f"{split}_ids.txt"
    cache_root = (
        data_root / "nsg-vd" / "STEPS_5" / label / model / split / "input"
    )
    frame_root = data_root / "video_frames" / label / model / split
    if not split_file.is_file():
        raise FileNotFoundError(f"split file not found: {split_file}")
    if not cache_root.is_dir():
        raise FileNotFoundError(f"NSG cache directory not found: {cache_root}")
    values = [
        line.strip()
        for line in split_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and line.strip().endswith(".mp4")
    ]
    # Match NSG-VD's VideoFramesDataset exactly: first select the requested
    # split interval, then filter incomplete frame/NSG caches.  Do not backfill
    # an invalid item with a later ID outside this interval.
    values = values[start_index : start_index + limit]
    samples: list[Sample] = []
    for value in values:
        video_id = Path(value).stem
        if exclude_ids and video_id in exclude_ids:
            continue
        frame_dir = frame_root / video_id
        path = cache_root / f"nsg_{video_id}.npy"
        if (
            frame_dir.is_dir()
            and sum(1 for _ in frame_dir.iterdir()) == 8
            and path.is_file()
        ):
            samples.append(Sample(video_id, path))
    return samples


def load_nsg(path: Path) -> torch.Tensor:
    array = np.load(path, allow_pickle=False)
    if array.shape != (8, 3, 224, 224) or array.dtype != np.float32:
        raise ValueError(
            f"{path}: expected float32 [8,3,224,224], got {array.dtype} {array.shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError(f"{path}: nonfinite NSG values")
    array = array.copy()
    # Portable v6 packages expect unscaled STEPS_5 caches and apply this once.
    array[[0, 7]] *= 100
    return torch.from_numpy(array)


def iter_batches(items: list[Sample], size: int) -> Iterable[list[Sample]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


class V6BatchDetector:
    def __init__(
        self,
        package: Path,
        *,
        device: str,
        encoder_batch: int,
        reference_samples: list[Sample],
    ) -> None:
        self.package = package.resolve()
        self.device = torch.device(device)
        self.encoder_batch = encoder_batch
        if not (self.package / "model.py").is_file():
            raise FileNotFoundError(f"invalid v6 package: {self.package}")

        sys.path.insert(0, str(self.package))
        try:
            model_module = importlib.import_module("model")
            scoring_module = importlib.import_module("scoring")
            # FrameNSGEncoder imports models.tall lazily in its constructor.
            # Resolve it while the selected portable package is on sys.path.
            importlib.import_module("models.tall")
        finally:
            sys.path.pop(0)
        self._block_means = scoring_module.block_means

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        state = torch.load(
            self.package / "weights.pt", map_location="cpu", weights_only=True
        )
        self.metadata = dict(state["metadata"])
        self.model = model_module.DualKernel().to(self.device).eval()
        self.model.load_state_dict(state["model"], strict=True)

        if (
            len(reference_samples) != 100
            or len({sample.video_id for sample in reference_samples}) != 100
        ):
            raise ValueError("reference pool must contain 100 distinct videos")
        reference_videos = torch.stack(
            [load_nsg(sample.path) for sample in reference_samples]
        ).to(self.device)
        with torch.inference_mode():
            self.reference_raw = reference_videos.reshape(800, 3, 224, 224)
            self.reference_features = self.model.encode(
                reference_videos, self.encoder_batch, False
            ).reshape(800, 300)
            frame_gram = self.model.gram(
                self.reference_features, self.reference_raw
            )
            self.reference_blocks = self._block_means(frame_gram, frames=8)
        self.reference_diagonal = self.reference_blocks.diagonal()
        self.reference_row_sums = self.reference_blocks.sum(dim=1)

    @torch.inference_mode()
    def score_paths(self, paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
        raw = torch.stack([load_nsg(path) for path in paths]).to(self.device)
        features = self.model.encode(raw, self.encoder_batch, False)
        cross_frames = self.model.gram(
            self.reference_features,
            self.reference_raw,
            features,
            raw,
        )
        query_frames = self.model.gram(features, raw)

        batch = len(paths)
        cross_blocks = cross_frames.reshape(batch, 100, 8, 8).mean((2, 3))
        query_diagonal = query_frames.mean((1, 2))

        reference_diagonal = self.reference_diagonal.unsqueeze(0).expand(batch, -1)
        diagonal = torch.cat((reference_diagonal, query_diagonal[:, None]), dim=1)
        reference_rows = self.reference_row_sums.unsqueeze(0) + cross_blocks
        query_rows = cross_blocks.sum(dim=1, keepdim=True) + query_diagonal[:, None]
        row_sums = torch.cat((reference_rows, query_rows), dim=1)
        diagonal_sum = diagonal.sum(dim=1, keepdim=True)
        # scoring.exact_block_scores, vectorized over a query batch.
        scores = (
            diagonal
            + (diagonal_sum - diagonal) / 100.0
            - 2.0 * (row_sums - diagonal) / 100.0
        )
        observed = scores[:, -1]
        p_values = (scores >= observed[:, None]).double().mean(dim=1)
        return observed.cpu().numpy(), p_values.cpu().numpy()


def read_score_cache(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    output: dict[str, dict[str, str]] = {}
    for row in rows:
        video_id = row["video_id"]
        if video_id in output:
            raise ValueError(f"duplicate cached video ID in {path}: {video_id}")
        output[video_id] = row
    return output


def append_score_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["video_id", "nsg_path", "D_obs", "p_block"]
    exists = path.is_file() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)
        handle.flush()


def score_dataset(
    detector: V6BatchDetector,
    samples: list[Sample],
    *,
    cache_file: Path,
    query_batch: int,
) -> list[dict[str, object]]:
    cached = read_score_cache(cache_file)
    expected_ids = {sample.video_id for sample in samples}
    extra = set(cached) - expected_ids
    if extra:
        raise ValueError(
            f"stale score cache {cache_file} contains unexpected IDs: {sorted(extra)[:5]}"
        )
    missing = [sample for sample in samples if sample.video_id not in cached]
    for batch_index, batch in enumerate(iter_batches(missing, query_batch), start=1):
        observed, p_values = detector.score_paths([sample.path for sample in batch])
        rows = [
            {
                "video_id": sample.video_id,
                "nsg_path": str(sample.path),
                "D_obs": float(observed[index]),
                "p_block": float(p_values[index]),
            }
            for index, sample in enumerate(batch)
        ]
        append_score_rows(cache_file, rows)
        for row in rows:
            cached[str(row["video_id"])] = {key: str(value) for key, value in row.items()}
        print(
            f"{cache_file.stem}: {len(samples)-len(missing)+min(batch_index*query_batch,len(missing))}/{len(samples)}",
            flush=True,
        )
    ordered: list[dict[str, object]] = []
    for sample in samples:
        row = cached[sample.video_id]
        if Path(row["nsg_path"]).resolve() != sample.path.resolve():
            raise ValueError(f"cache path mismatch for {sample.video_id}")
        ordered.append(
            {
                "video_id": sample.video_id,
                "nsg_path": str(sample.path),
                "D_obs": float(row["D_obs"]),
                "p_block": float(row["p_block"]),
            }
        )
    return ordered


def metric_percentages(
    real_rows: list[dict[str, object]],
    fake_rows: list[dict[str, object]],
    *,
    p_threshold: float,
) -> dict[str, float]:
    labels = np.concatenate(
        (np.zeros(len(real_rows), dtype=np.int64), np.ones(len(fake_rows), dtype=np.int64))
    )
    scores = np.array(
        [row["D_obs"] for row in real_rows] + [row["D_obs"] for row in fake_rows],
        dtype=np.float64,
    )
    p_values = np.array(
        [row["p_block"] for row in real_rows]
        + [row["p_block"] for row in fake_rows],
        dtype=np.float64,
    )
    predictions = (p_values <= p_threshold).astype(np.int64)
    return {
        "Recall": 100.0 * recall_score(labels, predictions, zero_division=0),
        "Accuracy": 100.0 * accuracy_score(labels, predictions),
        "F1": 100.0 * f1_score(labels, predictions, zero_division=0),
        "AUROC": 100.0 * roc_auc_score(labels, scores),
    }


def write_table(path: Path, metrics: dict[str, dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["Dataset", *GENERATORS, "Avg."]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for metric in METRICS:
            values = [metrics[generator][metric] for generator in GENERATORS]
            row: dict[str, object] = {"Dataset": metric}
            row.update(
                {generator: f"{metrics[generator][metric]:.2f}" for generator in GENERATORS}
            )
            row["Avg."] = f"{np.mean(values):.2f}"
            writer.writerow(row)


def verify_package_files(package: Path) -> None:
    checksums = json.loads(
        (package / "SHA256SUMS.json").read_text(encoding="utf-8")
    )
    for relative, expected in checksums.items():
        actual = sha256_file(package / relative)
        if actual != expected:
            raise RuntimeError(f"package checksum mismatch: {relative}")
    print(f"verified {len(checksums)} package files", flush=True)


def build_selection(
    data_root: Path,
    *,
    exclude_real_ids: set[str],
    real_model: str = "MSR-VTT",
    real_split: str = "test",
    real_start_index: int = 200,
    real_count: int = 500,
) -> tuple[list[Sample], dict[str, list[Sample]]]:
    real = valid_split_samples(
        data_root,
        label="real",
        model=real_model,
        split=real_split,
        limit=real_count,
        exclude_ids=exclude_real_ids,
        start_index=real_start_index,
    )
    fake = {
        generator: valid_split_samples(
            data_root,
            label="fake",
            model=generator,
            split="test",
            limit=56 if generator == "Sora" else 500,
        )
        for generator in GENERATORS
    }
    return real, fake


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument(
        "--data-root", type=Path, default=Path("/root/autodl-tmp/Data/GenVideo")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--encoder-batch", type=int, default=24)
    parser.add_argument("--query-batch", type=int, default=8)
    parser.add_argument("--verify-files", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument(
        "--reference-source",
        choices=("msrvtt-val100", "dataset"),
        default="dataset",
        help=(
            "Use the MSR-VTT val100 alias or a dataset selection configured "
            "by --reference-* arguments (default: MSR-VTT val, first 100)."
        ),
    )
    parser.add_argument("--reference-model", default="MSR-VTT")
    parser.add_argument("--reference-split", default="val")
    parser.add_argument("--reference-start-index", type=int, default=0)
    parser.add_argument("--reference-count", type=int, default=100)
    parser.add_argument("--real-model", default="MSR-VTT")
    parser.add_argument("--real-split", default="test")
    parser.add_argument("--real-start-index", type=int, default=200)
    parser.add_argument("--real-count", type=int, default=500)
    args = parser.parse_args(argv)
    if args.encoder_batch <= 0 or args.query_batch <= 0:
        parser.error("batch sizes must be positive")
    if args.reference_start_index < 0 or args.real_start_index < 0:
        parser.error("split start indices must be non-negative")
    if args.reference_count != 100:
        parser.error(
            "the portable v6 exact permutation score currently requires "
            "--reference-count=100"
        )
    if args.real_count <= 0:
        parser.error("--real-count must be positive")

    package = args.package.resolve()
    output = args.output.resolve()
    data_root = args.data_root.resolve()
    reference_protocol: dict[str, object]
    if args.reference_source == "msrvtt-val100":
        reference_model = "MSR-VTT"
        reference_split = "val"
        reference_start_index = 0
    else:
        reference_model = args.reference_model
        reference_split = args.reference_split
        reference_start_index = args.reference_start_index
    reference_samples = valid_split_samples(
        data_root,
        label="real",
        model=reference_model,
        split=reference_split,
        limit=args.reference_count,
        start_index=reference_start_index,
    )
    if len(reference_samples) != args.reference_count:
        raise RuntimeError(
            f"expected {args.reference_count} valid {reference_model} "
            f"{reference_split} references, "
            f"got {len(reference_samples)}"
        )
    reference_ids = {sample.video_id for sample in reference_samples}
    reference_protocol = {
        "source": args.reference_source,
        "model": reference_model,
        "split": reference_split,
        "start_index": reference_start_index,
        "count": args.reference_count,
    }
    real_samples, fake_samples = build_selection(
        data_root,
        exclude_real_ids=reference_ids,
        real_model=args.real_model,
        real_split=args.real_split,
        real_start_index=args.real_start_index,
        real_count=args.real_count,
    )
    if not real_samples:
        raise RuntimeError(
            f"no valid {args.real_model} real samples in the requested split interval"
        )
    for generator in GENERATORS:
        if not fake_samples[generator]:
            raise RuntimeError(
                f"no valid {generator} fake samples in the requested split interval"
            )
    print("Table 1 selection:", flush=True)
    print(
        "  references: "
        f"source={reference_protocol['source']}, "
        f"model={reference_protocol['model']}, "
        f"split={reference_protocol['split']}, count={len(reference_ids)}",
        flush=True,
    )
    print(
        "  real queries: "
        f"model={args.real_model}, split={args.real_split}, "
        f"start_index={args.real_start_index}, count={len(real_samples)}",
        flush=True,
    )
    for generator in GENERATORS:
        real_count = min(56, len(real_samples)) if generator == "Sora" else len(real_samples)
        print(
            f"  {generator}: real={real_count}, fake={len(fake_samples[generator])}",
            flush=True,
        )
    if args.plan_only:
        return
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA evaluation requested but torch.cuda.is_available() is False")
    if args.verify_files:
        verify_package_files(package)

    output.mkdir(parents=True, exist_ok=True)
    weights_sha = sha256_file(package / "weights.pt")
    metadata_path = output / "run_metadata.json"
    default_real_selection = (
        args.real_model == "MSR-VTT"
        and args.real_split == "test"
        and args.real_start_index == 200
        and args.real_count == 500
    )
    if default_real_selection:
        real_protocol_description = (
            "MSR-VTT test split positions 201-700, retaining valid caches and "
            "excluding reference IDs; Sora column uses first 56"
        )
    else:
        real_protocol_description = (
            f"{args.real_model} {args.real_split}, start_index={args.real_start_index}, "
            f"first {args.real_count} valid caches after excluding reference IDs; "
            "Sora column uses first min(56, real_count)"
        )
    metadata = {
        "package": str(package),
        "weights_sha256": weights_sha,
        "data_root": str(data_root),
        "real_protocol": real_protocol_description,
        "reference_source": args.reference_source,
        "reference_ids": sorted(reference_ids),
        "reference_ids_excluded_from_real_queries": True,
        "fake_protocol": "generator test first 500 valid; Sora has 51",
        "positive_label": "fake",
        "primary_threshold": "p_block <= 0.20",
        "auroc_score": "D_obs",
    }
    metadata["reference_protocol"] = reference_protocol
    metadata["real_selection"] = {
        "model": args.real_model,
        "split": args.real_split,
        "start_index": args.real_start_index,
        "count": args.real_count,
    }
    if len(real_samples) != args.real_count:
        metadata["real_selection"]["effective_count"] = len(real_samples)
        metadata["real_selection"]["ordered_ids"] = [
            sample.video_id for sample in real_samples
        ]
    if metadata_path.is_file():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        if existing != metadata:
            raise RuntimeError(f"output metadata mismatch: {metadata_path}")
    else:
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    detector = V6BatchDetector(
        package,
        device=args.device,
        encoder_batch=args.encoder_batch,
        reference_samples=reference_samples,
    )
    cache_dir = output / "score_cache"
    real_rows = score_dataset(
        detector,
        real_samples,
        cache_file=(
            cache_dir
            / f"real_{args.real_model}_{args.real_split}{args.real_count}.csv"
        ),
        query_batch=args.query_batch,
    )
    fake_rows = {
        generator: score_dataset(
            detector,
            fake_samples[generator],
            cache_file=cache_dir / f"fake_{generator}_test.csv",
            query_batch=args.query_batch,
        )
        for generator in GENERATORS
    }

    all_metrics: dict[str, dict[str, dict[str, float]]] = {"p020": {}, "p005": {}}
    query_rows: list[dict[str, object]] = []
    detailed_rows: list[dict[str, object]] = []
    for generator in GENERATORS:
        generator_real = real_rows[:56] if generator == "Sora" else real_rows
        for threshold_name, threshold in (("p020", 0.20), ("p005", 0.05)):
            values = metric_percentages(
                generator_real, fake_rows[generator], p_threshold=threshold
            )
            all_metrics[threshold_name][generator] = values
            detailed_rows.append(
                {
                    "threshold_name": threshold_name,
                    "p_threshold": threshold,
                    "generator": generator,
                    "real_count": len(generator_real),
                    "fake_count": len(fake_rows[generator]),
                    **values,
                }
            )
        for label, rows in ((0, generator_real), (1, fake_rows[generator])):
            for row in rows:
                query_rows.append(
                    {
                        "generator": generator,
                        "query_id": row["video_id"],
                        "query_label": label,
                        "D_obs": row["D_obs"],
                        "p_block": row["p_block"],
                        "prediction_p020": int(float(row["p_block"]) <= 0.20),
                        "prediction_p005": int(float(row["p_block"]) <= 0.05),
                        "nsg_path": row["nsg_path"],
                    }
                )

    write_table(output / "table1_p020.csv", all_metrics["p020"])
    write_table(output / "table1_p005.csv", all_metrics["p005"])
    with (output / "per_generator_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(detailed_rows[0]))
        writer.writeheader()
        writer.writerows(detailed_rows)
    with (output / "query_scores.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(query_rows[0]))
        writer.writeheader()
        writer.writerows(query_rows)
    print(f"primary Table 1 result: {output / 'table1_p020.csv'}", flush=True)
    print(f"supplementary result: {output / 'table1_p005.csv'}", flush=True)


if __name__ == "__main__":
    main()
