#!/usr/bin/env python3
"""Evaluate portable v6 weights with per-query CLIP Top-N references.

This backend reuses the shared data/metric helpers from
``evaluation.fixed`` but leaves its fixed-reference detector unchanged.
For each query, CLIP retrieval selects 100 videos from an ordered real-video
candidate pool.  The selected reference block kernel is sliced from a cached
candidate/candidate matrix, then the original v6 exact 101-role block
permutation statistic is evaluated without changing its formula.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import re
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable, Sequence
from urllib.parse import quote

import numpy as np
import torch

from . import fixed as table1


FORMAT_VERSION = 1
VIDEO_EXTENSIONS = frozenset({".avi", ".gif", ".mkv", ".mov", ".mp4", ".webm"})
CLIP_COMPATIBILITY_FIELDS = (
    "model_name",
    "pretrained",
    "open_clip_version",
    "embedding_dim",
    "num_frames",
    "frame_source",
    "preprocess_fingerprint",
    "dataset_name",
    "dtype",
)


def normalize_video_id(video_id: str) -> str:
    """Match NSG-VD's stable, case-insensitive video-ID normalization."""

    if not isinstance(video_id, str):
        raise TypeError(f"video_id must be a string, got {type(video_id).__name__}")
    cleaned = video_id.strip().replace("\\", "/")
    if not cleaned:
        raise ValueError("video_id must not be empty")
    name = PurePosixPath(cleaned).name
    suffix = PurePosixPath(name).suffix.lower()
    if suffix in VIDEO_EXTENSIONS:
        name = name[: -len(suffix)]
    if not name:
        raise ValueError(f"video_id {video_id!r} has no usable identifier")
    return name.casefold()


def select_clip_topn_indices(
    candidate_ids: Sequence[str],
    candidate_embeddings: torch.Tensor,
    query_id: str,
    query_embedding: torch.Tensor,
    top_n: int,
    normalization_tolerance: float = 1e-4,
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Apply the exact NSG-VD CLIP Top-N ranking and tie-breaking rule."""

    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n <= 0:
        raise ValueError("top_n must be a positive integer")
    if candidate_embeddings.ndim != 2:
        raise ValueError("candidate_embeddings must be two-dimensional")
    if candidate_embeddings.shape[0] != len(candidate_ids):
        raise ValueError("candidate IDs and embeddings are misaligned")
    if query_embedding.ndim == 2 and query_embedding.shape[0] == 1:
        query_embedding = query_embedding.squeeze(0)
    if query_embedding.ndim != 1:
        raise ValueError("query_embedding must be one-dimensional")
    if query_embedding.shape[0] != candidate_embeddings.shape[1]:
        raise ValueError("candidate and query embedding dimensions differ")
    if not candidate_embeddings.is_floating_point() or not query_embedding.is_floating_point():
        raise TypeError("CLIP embeddings must use floating-point dtypes")
    if not torch.isfinite(candidate_embeddings).all() or not torch.isfinite(query_embedding).all():
        raise ValueError("CLIP embeddings contain NaN or infinity")

    normalized_ids = tuple(normalize_video_id(video_id) for video_id in candidate_ids)
    if len(set(normalized_ids)) != len(normalized_ids):
        raise ValueError("candidate IDs contain normalized duplicates")
    candidate_norms = torch.linalg.vector_norm(candidate_embeddings, dim=1)
    query_norm = torch.linalg.vector_norm(query_embedding)
    if not torch.allclose(
        candidate_norms,
        torch.ones_like(candidate_norms),
        atol=normalization_tolerance,
        rtol=normalization_tolerance,
    ):
        raise ValueError("candidate CLIP embeddings are not L2-normalized")
    if not torch.isclose(
        query_norm,
        torch.ones_like(query_norm),
        atol=normalization_tolerance,
        rtol=normalization_tolerance,
    ):
        raise ValueError("query CLIP embedding is not L2-normalized")

    normalized_query_id = normalize_video_id(query_id)
    eligible = tuple(
        index
        for index, normalized_id in enumerate(normalized_ids)
        if normalized_id != normalized_query_id
    )
    if len(eligible) < top_n:
        raise ValueError(
            f"only {len(eligible)} candidates remain after excluding query {query_id!r}; "
            f"cannot select top_n={top_n}"
        )
    similarities = torch.mv(candidate_embeddings, query_embedding).detach().cpu().tolist()
    selected = tuple(
        sorted(
            eligible,
            key=lambda index: (-similarities[index], normalized_ids[index], index),
        )[:top_n]
    )
    return selected, tuple(float(similarities[index]) for index in selected)


@dataclass(frozen=True)
class ClipCacheMetadata:
    cache_dir: Path
    spec: dict[str, object]


class ClipCacheReader:
    """Read and validate NSG-VD format-v2 CLIP embeddings without OpenCLIP."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir).resolve()
        metadata_path = self.cache_dir / "metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"CLIP metadata not found: {metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("format_version") != 2:
            raise ValueError(f"unsupported CLIP cache format: {metadata_path}")
        spec = metadata.get("spec")
        if not isinstance(spec, dict):
            raise ValueError(f"invalid CLIP cache spec: {metadata_path}")
        self.spec = dict(spec)
        if self.spec.get("dtype") != "float32":
            raise ValueError("only float32 CLIP caches are supported")
        self.embedding_dim = int(self.spec["embedding_dim"])
        self.num_frames = int(self.spec["num_frames"])
        self.embedding_dir = self.cache_dir / "embeddings"
        self.record_dir = self.cache_dir / "records"

    @staticmethod
    def _cache_key(video_id: str) -> str:
        filesystem_id = quote(normalize_video_id(video_id), safe="-_.")
        return f"clip_{filesystem_id}"

    def paths(self, video_id: str) -> tuple[Path, Path]:
        key = self._cache_key(video_id)
        return self.embedding_dir / f"{key}.npy", self.record_dir / f"{key}.json"

    def load(self, video_id: str) -> torch.Tensor:
        embedding_path, record_path = self.paths(video_id)
        if not embedding_path.is_file() or not record_path.is_file():
            raise FileNotFoundError(
                f"no complete CLIP cache entry for {video_id!r} in {self.cache_dir}"
            )
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record.get("format_version") != 2:
            raise ValueError(f"unsupported CLIP record: {record_path}")
        if record.get("normalized_id") != normalize_video_id(video_id):
            raise ValueError(f"CLIP record ID mismatch: {record_path}")
        if record.get("embedding_file") != embedding_path.name:
            raise ValueError(f"CLIP record embedding mismatch: {record_path}")
        if len(record.get("frame_names", [])) != self.num_frames:
            raise ValueError(f"CLIP record frame-count mismatch: {record_path}")
        array = np.load(embedding_path, allow_pickle=False)
        if array.dtype != np.float32 or array.shape != (self.embedding_dim,):
            raise ValueError(
                f"invalid CLIP embedding {embedding_path}: {array.dtype} {array.shape}"
            )
        embedding = torch.from_numpy(array.copy())
        if not torch.isfinite(embedding).all():
            raise ValueError(f"nonfinite CLIP embedding: {embedding_path}")
        norm = torch.linalg.vector_norm(embedding)
        if not torch.isclose(norm, torch.ones_like(norm), atol=1e-4, rtol=1e-4):
            raise ValueError(f"non-normalized CLIP embedding: {embedding_path}")
        return embedding

    def load_many(self, video_ids: Sequence[str]) -> torch.Tensor:
        if not video_ids:
            raise ValueError("video_ids must not be empty")
        return torch.stack([self.load(video_id) for video_id in video_ids])

    def missing(self, video_ids: Iterable[str]) -> tuple[str, ...]:
        missing = []
        for video_id in video_ids:
            embedding_path, record_path = self.paths(video_id)
            if not embedding_path.is_file() or not record_path.is_file():
                missing.append(video_id)
        return tuple(missing)

    def assert_compatible(self, other: "ClipCacheReader") -> None:
        mismatches = {
            field: (self.spec.get(field), other.spec.get(field))
            for field in CLIP_COMPATIBILITY_FIELDS
            if self.spec.get(field) != other.spec.get(field)
        }
        if mismatches:
            raise ValueError(
                f"incompatible CLIP caches {self.cache_dir} and {other.cache_dir}: "
                f"{mismatches}"
            )


def discover_clip_model_dir(
    data_root: Path,
    candidate_model: str,
    candidate_split: str,
    explicit: Path | None,
) -> Path:
    if explicit is not None:
        model_dir = explicit.resolve()
        if not (model_dir / "real" / candidate_model / candidate_split / "metadata.json").is_file():
            raise FileNotFoundError(
                f"candidate CLIP cache not found under explicit model directory: {model_dir}"
            )
        return model_dir
    root = data_root / "clip_features"
    matches = sorted(
        child
        for child in root.iterdir()
        if child.is_dir()
        and (child / "real" / candidate_model / candidate_split / "metadata.json").is_file()
    )
    if len(matches) != 1:
        raise RuntimeError(
            f"expected exactly one compatible CLIP model directory under {root}, "
            f"found {len(matches)}: {matches}. Pass --clip-model-dir explicitly."
        )
    return matches[0]


def atomic_save_numpy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            np.save(handle, array, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def safe_component(value: str) -> str:
    component = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    if not component:
        raise ValueError(f"cannot form a safe path component from {value!r}")
    return component


def load_candidate_raw(samples: Sequence[table1.Sample]) -> torch.Tensor:
    raw = torch.empty((len(samples), 8, 3, 224, 224), dtype=torch.float32)
    for index, sample in enumerate(samples):
        raw[index].copy_(table1.load_nsg(sample.path))
        if (index + 1) % 100 == 0 or index + 1 == len(samples):
            print(f"candidate NSG arrays: {index + 1}/{len(samples)}", flush=True)
    return raw


def exact_adaptive_block_results(
    candidate_blocks: torch.Tensor,
    selected_indices: torch.Tensor,
    cross_blocks: torch.Tensor,
    query_diagonal: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorize v6 ``exact_block_scores`` for query-specific references."""

    if selected_indices.ndim != 2:
        raise ValueError("selected_indices must have shape [queries, references]")
    batch, reference_count = selected_indices.shape
    if reference_count != 100:
        raise ValueError("v6 exact block permutation requires 100 references")
    if cross_blocks.shape != (batch, reference_count):
        raise ValueError("cross_blocks shape does not match selected references")
    if query_diagonal.shape != (batch,):
        raise ValueError("query_diagonal shape does not match query batch")
    reference_blocks = candidate_blocks[
        selected_indices[:, :, None], selected_indices[:, None, :]
    ]
    reference_diagonal = reference_blocks.diagonal(dim1=1, dim2=2)
    diagonal = torch.cat((reference_diagonal, query_diagonal[:, None]), dim=1)
    reference_rows = reference_blocks.sum(dim=2) + cross_blocks
    query_rows = cross_blocks.sum(dim=1, keepdim=True) + query_diagonal[:, None]
    row_sums = torch.cat((reference_rows, query_rows), dim=1)
    diagonal_sum = diagonal.sum(dim=1, keepdim=True)
    scores = (
        diagonal
        + (diagonal_sum - diagonal) / float(reference_count)
        - 2.0 * (row_sums - diagonal) / float(reference_count)
    )
    observed = scores[:, -1]
    p_values = (scores >= observed[:, None]).double().mean(dim=1)
    return observed, p_values


class V6ClipTopNDetector:
    """v6 exact block detector with a query-adaptive CLIP Top-100 set."""

    def __init__(
        self,
        package: Path,
        candidate_samples: Sequence[table1.Sample],
        candidate_clip_embeddings: torch.Tensor,
        *,
        device: str,
        encoder_batch: int,
        top_n: int,
        kernel_block_size: int,
        kernel_cache_dir: Path,
    ) -> None:
        if top_n != 100:
            raise ValueError("v6 exact block permutation currently requires top_n=100")
        self.package = package.resolve()
        self.device = torch.device(device)
        self.encoder_batch = encoder_batch
        self.top_n = top_n
        self.candidate_samples = tuple(candidate_samples)
        self.candidate_ids = tuple(sample.video_id for sample in candidate_samples)
        if len(set(map(normalize_video_id, self.candidate_ids))) != len(self.candidate_ids):
            raise ValueError("candidate pool contains duplicate normalized IDs")
        if candidate_clip_embeddings.shape[0] != len(self.candidate_ids):
            raise ValueError("candidate CLIP features and IDs are misaligned")
        self.candidate_clip_embeddings = candidate_clip_embeddings.cpu().contiguous()

        sys.path.insert(0, str(self.package))
        try:
            model_module = importlib.import_module("model")
            importlib.import_module("models.tall")
        finally:
            sys.path.pop(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        state = torch.load(
            self.package / "weights.pt", map_location="cpu", weights_only=True
        )
        self.model_metadata = dict(state["metadata"])
        self.model = model_module.DualKernel().to(self.device).eval()
        self.model.load_state_dict(state["model"], strict=True)
        weights_sha = table1.sha256_file(self.package / "weights.pt")

        cache_dir = kernel_cache_dir.resolve()
        feature_path = cache_dir / "candidate_features.npy"
        block_path = cache_dir / "candidate_block_gram.npy"
        metadata_path = cache_dir / "metadata.json"
        cache_metadata = {
            "format_version": FORMAT_VERSION,
            "weights_sha256": weights_sha,
            "package": str(self.package),
            "candidate_ids": list(self.candidate_ids),
            "candidate_nsg_paths": [str(sample.path.resolve()) for sample in candidate_samples],
            "nsg_preprocessing": "float32[8,3,224,224]; frame positions 0 and 7 multiplied by 100",
            "feature_shape": [len(candidate_samples), 8, 300],
            "block_gram_shape": [len(candidate_samples), len(candidate_samples)],
        }
        if metadata_path.is_file():
            existing = json.loads(metadata_path.read_text(encoding="utf-8"))
            if existing != cache_metadata:
                raise RuntimeError(f"candidate kernel cache metadata mismatch: {metadata_path}")
        else:
            # Record provenance before expensive feature/kernel generation so
            # an interrupted run can safely resume only this exact cache.
            atomic_write_json(metadata_path, cache_metadata)

        candidate_raw_cpu = load_candidate_raw(candidate_samples)
        candidate_raw_float = candidate_raw_cpu.to(self.device)
        if feature_path.is_file():
            feature_array = np.load(feature_path, allow_pickle=False)
            expected_shape = (len(candidate_samples), 8, 300)
            if feature_array.dtype != np.float32 or feature_array.shape != expected_shape:
                raise ValueError(
                    f"invalid cached candidate features: {feature_array.dtype} {feature_array.shape}"
                )
            candidate_features_float = torch.from_numpy(feature_array.copy()).to(self.device)
            print(f"loaded candidate deep features: {feature_path}", flush=True)
        else:
            with torch.inference_mode():
                candidate_features_float = self.model.encode(
                    candidate_raw_float, self.encoder_batch, False
                )
            atomic_save_numpy(
                feature_path,
                candidate_features_float.detach().cpu().numpy().astype(np.float32, copy=False),
            )
            print(f"saved candidate deep features: {feature_path}", flush=True)

        self.candidate_features = candidate_features_float.double()
        self.candidate_raw = candidate_raw_float.double()
        del candidate_features_float, candidate_raw_float, candidate_raw_cpu
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        if block_path.is_file():
            block_array = np.load(block_path, allow_pickle=False)
            expected_shape = (len(candidate_samples), len(candidate_samples))
            if block_array.dtype != np.float64 or block_array.shape != expected_shape:
                raise ValueError(
                    f"invalid cached candidate block Gram: {block_array.dtype} {block_array.shape}"
                )
            candidate_blocks = torch.from_numpy(block_array.copy())
            print(f"loaded candidate block Gram: {block_path}", flush=True)
        else:
            candidate_blocks = self._precompute_candidate_blocks(kernel_block_size)
            atomic_save_numpy(block_path, candidate_blocks.numpy())
            print(f"saved candidate block Gram: {block_path}", flush=True)
        self.candidate_blocks = candidate_blocks.to(self.device)

    @torch.inference_mode()
    def _precompute_candidate_blocks(self, block_size: int) -> torch.Tensor:
        if block_size <= 0:
            raise ValueError("kernel_block_size must be positive")
        count = len(self.candidate_ids)
        feature_frames = self.candidate_features.reshape(count * 8, 300)
        raw_frames = self.candidate_raw.reshape(count * 8, 3, 224, 224)
        output = torch.empty((count, count), dtype=torch.float64, device="cpu")
        for start in range(0, count, block_size):
            stop = min(start + block_size, count)
            frame_start, frame_stop = start * 8, stop * 8
            frame_kernel = self.model.gram(
                feature_frames[frame_start:frame_stop],
                raw_frames[frame_start:frame_stop],
                feature_frames,
                raw_frames,
            )
            block_kernel = frame_kernel.reshape(
                stop - start, 8, count, 8
            ).mean((1, 3))
            output[start:stop].copy_(block_kernel.cpu())
            print(f"candidate block Gram: {stop}/{count}", flush=True)
        output = (output + output.T) / 2.0
        if not torch.isfinite(output).all():
            raise FloatingPointError("candidate block Gram contains nonfinite values")
        return output.contiguous()

    @torch.inference_mode()
    def score_batch(
        self,
        samples: Sequence[table1.Sample],
        query_clip_embeddings: torch.Tensor,
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[str, ...]], list[tuple[float, ...]]]:
        if len(samples) != query_clip_embeddings.shape[0]:
            raise ValueError("query samples and CLIP embeddings are misaligned")
        selected_indices: list[tuple[int, ...]] = []
        selected_similarities: list[tuple[float, ...]] = []
        for index, sample in enumerate(samples):
            indices, similarities = select_clip_topn_indices(
                self.candidate_ids,
                self.candidate_clip_embeddings,
                sample.video_id,
                query_clip_embeddings[index],
                self.top_n,
            )
            selected_indices.append(indices)
            selected_similarities.append(similarities)

        indices = torch.tensor(selected_indices, dtype=torch.long, device=self.device)
        batch = len(samples)
        frame_offsets = torch.arange(8, device=self.device)
        frame_indices = (indices[:, :, None] * 8 + frame_offsets).reshape(-1)
        candidate_feature_frames = self.candidate_features.reshape(-1, 300)
        candidate_raw_frames = self.candidate_raw.reshape(-1, 3, 224, 224)
        selected_features = candidate_feature_frames.index_select(0, frame_indices).reshape(
            batch, self.top_n * 8, 300
        )
        selected_raw = candidate_raw_frames.index_select(0, frame_indices).reshape(
            batch, self.top_n * 8, 3, 224, 224
        )

        query_raw = torch.stack([table1.load_nsg(sample.path) for sample in samples]).to(
            self.device
        )
        query_features = self.model.encode(query_raw, self.encoder_batch, False)
        cross_frames = self.model.gram(
            selected_features,
            selected_raw,
            query_features,
            query_raw,
        )
        cross_blocks = cross_frames.reshape(
            batch, self.top_n, 8, 8
        ).mean((2, 3))
        query_diagonal = self.model.gram(query_features, query_raw).mean((1, 2))
        observed, p_values = exact_adaptive_block_results(
            self.candidate_blocks,
            indices,
            cross_blocks,
            query_diagonal,
        )
        selected_ids = [
            tuple(self.candidate_ids[candidate_index] for candidate_index in row)
            for row in selected_indices
        ]
        return (
            observed.cpu().numpy(),
            p_values.cpu().numpy(),
            selected_ids,
            selected_similarities,
        )


SCORE_FIELDS = (
    "video_id",
    "nsg_path",
    "D_obs",
    "p_block",
    "selected_reference_ids",
    "selected_similarities",
)


def read_clip_score_cache(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if rows and tuple(rows[0]) != SCORE_FIELDS:
        raise ValueError(f"unexpected CLIP score-cache schema: {path}")
    output = {}
    for row in rows:
        if row["video_id"] in output:
            raise ValueError(f"duplicate cached video ID in {path}: {row['video_id']}")
        output[row["video_id"]] = row
    return output


def append_clip_score_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCORE_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)
        handle.flush()


def decode_score_row(row: dict[str, str], sample: table1.Sample, top_n: int) -> dict[str, object]:
    if Path(row["nsg_path"]).resolve() != sample.path.resolve():
        raise ValueError(f"cache path mismatch for {sample.video_id}")
    reference_ids = json.loads(row["selected_reference_ids"])
    similarities = json.loads(row["selected_similarities"])
    if len(reference_ids) != top_n or len(similarities) != top_n:
        raise ValueError(f"cached Top-N selection has wrong length for {sample.video_id}")
    return {
        "video_id": sample.video_id,
        "nsg_path": str(sample.path),
        "D_obs": float(row["D_obs"]),
        "p_block": float(row["p_block"]),
        "selected_reference_ids": tuple(str(value) for value in reference_ids),
        "selected_similarities": tuple(float(value) for value in similarities),
    }


def score_dataset(
    detector: V6ClipTopNDetector,
    samples: list[table1.Sample],
    query_clip_cache: ClipCacheReader,
    *,
    cache_file: Path,
    query_batch: int,
) -> list[dict[str, object]]:
    cached = read_clip_score_cache(cache_file)
    expected_ids = {sample.video_id for sample in samples}
    extra = set(cached) - expected_ids
    if extra:
        raise ValueError(
            f"stale score cache {cache_file} contains unexpected IDs: {sorted(extra)[:5]}"
        )
    missing = [sample for sample in samples if sample.video_id not in cached]
    for batch_index, batch in enumerate(table1.iter_batches(missing, query_batch), start=1):
        query_clip = query_clip_cache.load_many([sample.video_id for sample in batch])
        observed, p_values, reference_ids, similarities = detector.score_batch(
            batch, query_clip
        )
        rows = []
        for index, sample in enumerate(batch):
            row = {
                "video_id": sample.video_id,
                "nsg_path": str(sample.path),
                "D_obs": float(observed[index]),
                "p_block": float(p_values[index]),
                "selected_reference_ids": json.dumps(reference_ids[index]),
                "selected_similarities": json.dumps(similarities[index]),
            }
            rows.append(row)
        append_clip_score_rows(cache_file, rows)
        cached.update({str(row["video_id"]): {k: str(v) for k, v in row.items()} for row in rows})
        completed = len(samples) - len(missing) + min(batch_index * query_batch, len(missing))
        print(f"{cache_file.stem}: {completed}/{len(samples)}", flush=True)
    return [decode_score_row(cached[sample.video_id], sample, detector.top_n) for sample in samples]


def query_cache(
    clip_model_dir: Path,
    label: str,
    model: str,
    split: str,
    canonical: ClipCacheReader,
) -> ClipCacheReader:
    cache = ClipCacheReader(clip_model_dir / label / model / split)
    canonical.assert_compatible(cache)
    return cache


def audit_clip_caches(
    clip_model_dir: Path,
    candidate_samples: Sequence[table1.Sample],
    real_samples: Sequence[table1.Sample],
    fake_samples: dict[str, list[table1.Sample]],
    candidate_model: str,
    candidate_split: str,
    real_model: str,
    real_split: str,
) -> tuple[ClipCacheReader, ClipCacheReader, dict[str, ClipCacheReader]]:
    candidate_cache = ClipCacheReader(
        clip_model_dir / "real" / candidate_model / candidate_split
    )
    real_cache = query_cache(
        clip_model_dir, "real", real_model, real_split, candidate_cache
    )
    fake_caches = {
        generator: query_cache(
            clip_model_dir, "fake", generator, "test", candidate_cache
        )
        for generator in table1.GENERATORS
    }
    requests = [
        ("candidate", candidate_cache, [sample.video_id for sample in candidate_samples]),
        ("real", real_cache, [sample.video_id for sample in real_samples]),
    ]
    requests.extend(
        (f"fake/{generator}", fake_caches[generator], [sample.video_id for sample in samples])
        for generator, samples in fake_samples.items()
    )
    for name, cache, video_ids in requests:
        missing = cache.missing(video_ids)
        if missing:
            raise RuntimeError(
                f"CLIP cache incomplete for {name}: {len(missing)} missing; "
                f"first IDs: {list(missing[:10])}"
            )
        # Validate record provenance, dtype, shape, finiteness and L2 norm;
        # file existence alone is not sufficient for a reproducible plan.
        cache.load_many(video_ids)
        print(f"CLIP cache ready: {name}={len(video_ids)}", flush=True)
    return candidate_cache, real_cache, fake_caches


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument(
        "--data-root", type=Path, default=Path("/root/autodl-tmp/Data/GenVideo")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-model", default="MSR-VTT")
    parser.add_argument("--candidate-split", default="val")
    parser.add_argument("--candidate-start-index", type=int, default=0)
    parser.add_argument("--candidate-pool-size", type=int, default=1000)
    parser.add_argument("--top-n", type=int, default=100)
    parser.add_argument("--real-model", default="MSR-VTT")
    parser.add_argument("--real-split", default="test")
    parser.add_argument("--real-start-index", type=int, default=200)
    parser.add_argument("--real-count", type=int, default=500)
    parser.add_argument("--clip-model-dir", type=Path)
    parser.add_argument(
        "--kernel-cache-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "clip_topn_kernel_cache",
    )
    parser.add_argument("--kernel-block-size", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--encoder-batch", type=int, default=24)
    parser.add_argument("--query-batch", type=int, default=2)
    parser.add_argument("--verify-files", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    positive_values = {
        "candidate_pool_size": args.candidate_pool_size,
        "top_n": args.top_n,
        "real_count": args.real_count,
        "kernel_block_size": args.kernel_block_size,
        "encoder_batch": args.encoder_batch,
        "query_batch": args.query_batch,
    }
    invalid = [name for name, value in positive_values.items() if value <= 0]
    if invalid:
        parser.error(f"these arguments must be positive: {invalid}")
    if args.candidate_start_index < 0 or args.real_start_index < 0:
        parser.error("split start indices must be non-negative")
    if args.top_n != 100:
        parser.error("v6 exact block permutation currently requires --top-n=100")
    if args.candidate_pool_size < args.top_n:
        parser.error("candidate pool must contain at least top_n videos")

    package = args.package.resolve()
    data_root = args.data_root.resolve()
    output = args.output.resolve()
    candidate_samples = table1.valid_split_samples(
        data_root,
        label="real",
        model=args.candidate_model,
        split=args.candidate_split,
        limit=args.candidate_pool_size,
        start_index=args.candidate_start_index,
    )
    if len(candidate_samples) < args.top_n:
        raise RuntimeError(
            f"candidate interval contains only {len(candidate_samples)} valid videos; "
            f"at least {args.top_n} are required"
        )
    real_samples, fake_samples = table1.build_selection(
        data_root,
        exclude_real_ids=set(),
        real_model=args.real_model,
        real_split=args.real_split,
        real_start_index=args.real_start_index,
        real_count=args.real_count,
    )
    if not real_samples:
        raise RuntimeError("no valid real queries in the requested split interval")
    for generator in table1.GENERATORS:
        if not fake_samples[generator]:
            raise RuntimeError(
                f"no valid {generator} fake queries in the requested split interval"
            )
    clip_model_dir = discover_clip_model_dir(
        data_root,
        args.candidate_model,
        args.candidate_split,
        args.clip_model_dir,
    )
    candidate_clip_cache, real_clip_cache, fake_clip_caches = audit_clip_caches(
        clip_model_dir,
        candidate_samples,
        real_samples,
        fake_samples,
        args.candidate_model,
        args.candidate_split,
        args.real_model,
        args.real_split,
    )
    print(
        "CLIP Top-N plan: "
        f"package={package.name}, candidates={args.candidate_model}/{args.candidate_split} "
        f"start={args.candidate_start_index} pool={len(candidate_samples)}, "
        f"top_n={args.top_n}, real={args.real_model}/{args.real_split} "
        f"start={args.real_start_index} count={len(real_samples)}",
        flush=True,
    )
    if args.plan_only:
        return
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA evaluation requested but torch.cuda.is_available() is False")
    if args.verify_files:
        table1.verify_package_files(package)

    weights_sha = table1.sha256_file(package / "weights.pt")
    kernel_cache_dir = (
        args.kernel_cache_root.resolve()
        / weights_sha[:16]
        / (
            f"{safe_component(args.candidate_model)}_{safe_component(args.candidate_split)}"
            f"_start{args.candidate_start_index}_pool{args.candidate_pool_size}"
        )
    )
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format_version": FORMAT_VERSION,
        "package": str(package),
        "weights_sha256": weights_sha,
        "data_root": str(data_root),
        "reference_selection": {
            "mode": "clip_topn",
            "candidate_model": args.candidate_model,
            "candidate_split": args.candidate_split,
            "candidate_start_index": args.candidate_start_index,
            "candidate_pool_size": args.candidate_pool_size,
            "top_n": args.top_n,
            "ordered_candidate_ids": [sample.video_id for sample in candidate_samples],
        },
        "real_selection": {
            "model": args.real_model,
            "split": args.real_split,
            "start_index": args.real_start_index,
            "count": args.real_count,
        },
        "clip_model_dir": str(clip_model_dir),
        "clip_spec": candidate_clip_cache.spec,
        "kernel_cache_dir": str(kernel_cache_dir),
        "positive_label": "fake",
        "primary_threshold": "p_block <= 0.20",
        "auroc_score": "D_obs",
    }
    if len(real_samples) != args.real_count:
        metadata["real_selection"]["effective_count"] = len(real_samples)
        metadata["real_selection"]["ordered_ids"] = [
            sample.video_id for sample in real_samples
        ]
    metadata_path = output / "run_metadata.json"
    if metadata_path.is_file():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        if existing != metadata:
            raise RuntimeError(f"output metadata mismatch: {metadata_path}")
    else:
        atomic_write_json(metadata_path, metadata)

    candidate_clip_embeddings = candidate_clip_cache.load_many(
        [sample.video_id for sample in candidate_samples]
    )
    detector = V6ClipTopNDetector(
        package,
        candidate_samples,
        candidate_clip_embeddings,
        device=args.device,
        encoder_batch=args.encoder_batch,
        top_n=args.top_n,
        kernel_block_size=args.kernel_block_size,
        kernel_cache_dir=kernel_cache_dir,
    )
    cache_dir = output / "score_cache"
    real_rows = score_dataset(
        detector,
        real_samples,
        real_clip_cache,
        cache_file=(cache_dir / f"real_{args.real_model}_{args.real_split}{args.real_count}.csv"),
        query_batch=args.query_batch,
    )
    fake_rows = {
        generator: score_dataset(
            detector,
            fake_samples[generator],
            fake_clip_caches[generator],
            cache_file=cache_dir / f"fake_{generator}_test.csv",
            query_batch=args.query_batch,
        )
        for generator in table1.GENERATORS
    }

    all_metrics: dict[str, dict[str, dict[str, float]]] = {"p020": {}, "p005": {}}
    detailed_rows: list[dict[str, object]] = []
    query_fields = (
        "generator",
        "query_id",
        "query_label",
        "D_obs",
        "p_block",
        "prediction_p020",
        "prediction_p005",
        "mean_clip_similarity",
        "min_clip_similarity",
        "max_clip_similarity",
        "nsg_path",
    )
    selection_fields = (
        "generator",
        "query_id",
        "query_label",
        "rank",
        "reference_id",
        "clip_similarity",
    )
    with (output / "query_scores.csv").open("w", newline="", encoding="utf-8") as query_handle, (
        output / "reference_selection.csv"
    ).open("w", newline="", encoding="utf-8") as selection_handle:
        query_writer = csv.DictWriter(query_handle, fieldnames=query_fields)
        selection_writer = csv.DictWriter(selection_handle, fieldnames=selection_fields)
        query_writer.writeheader()
        selection_writer.writeheader()
        for generator in table1.GENERATORS:
            generator_real = real_rows[:56] if generator == "Sora" else real_rows
            for threshold_name, threshold in (("p020", 0.20), ("p005", 0.05)):
                values = table1.metric_percentages(
                    generator_real,
                    fake_rows[generator],
                    p_threshold=threshold,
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
            for query_label, rows in ((0, generator_real), (1, fake_rows[generator])):
                for row in rows:
                    similarities = row["selected_similarities"]
                    query_writer.writerow(
                        {
                            "generator": generator,
                            "query_id": row["video_id"],
                            "query_label": query_label,
                            "D_obs": row["D_obs"],
                            "p_block": row["p_block"],
                            "prediction_p020": int(float(row["p_block"]) <= 0.20),
                            "prediction_p005": int(float(row["p_block"]) <= 0.05),
                            "mean_clip_similarity": float(np.mean(similarities)),
                            "min_clip_similarity": float(np.min(similarities)),
                            "max_clip_similarity": float(np.max(similarities)),
                            "nsg_path": row["nsg_path"],
                        }
                    )
                    for rank, (reference_id, similarity) in enumerate(
                        zip(row["selected_reference_ids"], similarities), start=1
                    ):
                        selection_writer.writerow(
                            {
                                "generator": generator,
                                "query_id": row["video_id"],
                                "query_label": query_label,
                                "rank": rank,
                                "reference_id": reference_id,
                                "clip_similarity": similarity,
                            }
                        )

    table1.write_table(output / "table1_p020.csv", all_metrics["p020"])
    table1.write_table(output / "table1_p005.csv", all_metrics["p005"])
    with (output / "per_generator_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(detailed_rows[0]))
        writer.writeheader()
        writer.writerows(detailed_rows)
    print(f"primary Table 1 result: {output / 'table1_p020.csv'}", flush=True)
    print(f"supplementary result: {output / 'table1_p005.csv'}", flush=True)


if __name__ == "__main__":
    main()
