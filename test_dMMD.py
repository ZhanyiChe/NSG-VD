from utils.experiment_utils import set_seed
from data.utils import get_generation_models, get_label_from_generation_model
from omegaconf import DictConfig
from hydra.utils import to_absolute_path
from models.deep_mmd import deep_MMD
from models.tall import SingleSwinBlockDiscriminator
from utils.train_utils import *
from utils.data_utils import *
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
    composite_kernel_matrix,
    precompute_candidate_kernel_matrix,
)
from utils.clip_feature_cache import (
    ClipFeatureCache,
    ClipFeatureCacheSpec,
    fingerprint_preprocess,
    sha256_file,
)
from utils.clip_video_features import (
    clip_cache_model_key,
    encode_video_frames,
    get_image_embedding_dim,
    load_open_clip_model,
    resolve_video_frame_paths,
)
from utils.reference_selection import (
    build_fixed_random_groups,
    normalize_video_id,
    validate_reference_selection_mode,
)
from omegaconf import OmegaConf
from loguru import logger
from tqdm import tqdm
import torch.nn as nn
import torch.nn.functional as F
import hydra
from tabulate import tabulate
import torch
import copy
import hashlib
import math
import os
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


_CLIP_REFERENCE_MODES = frozenset({"clip_topn", "clip_bottomn"})
_FIXED_RANDOM_AVERAGE_MODE = "fixed_random_average"
_CLIP_FRAME_SOURCE = "existing_nsg_vd_8_frame_cache"
_SCORING_MODES = frozenset({"mmd", "krq_only"})


def _evaluation_mode(cfg):
    evaluation_cfg = cfg.get("evaluation", None)
    mode = "standard" if evaluation_cfg is None else evaluation_cfg.get("mode", "standard")
    if mode not in {"standard", "real_only"}:
        raise ValueError("evaluation.mode must be one of: standard, real_only")
    return mode


def _reference_selection_mode(cfg):
    selection_cfg = cfg.get("reference_selection", None)
    if selection_cfg is None:
        return "original"
    return validate_reference_selection_mode(selection_cfg.get("mode", "original"))


def _scoring_options(cfg):
    """Return a validated, legacy-compatible test-time scoring policy."""

    scoring_cfg = cfg.get("scoring", None)
    if scoring_cfg is None:
        mode = "mmd"
        threshold = 1.0
    else:
        mode = str(scoring_cfg.get("mode", "mmd"))
        threshold = float(scoring_cfg.get("threshold", 1.0))

    if mode not in _SCORING_MODES:
        raise ValueError(
            f"scoring.mode must be one of: {', '.join(sorted(_SCORING_MODES))}"
        )
    if not math.isfinite(threshold):
        raise ValueError("scoring.threshold must be finite")
    return mode, threshold


def _nsg_pool_size(selection_cfg):
    """Return the validated per-frame pooling size for NSG retrieval."""

    pool_size = selection_cfg.get("nsg_pool_size", 14)
    if isinstance(pool_size, bool) or not isinstance(pool_size, int) or pool_size <= 0:
        raise ValueError("reference_selection.nsg_pool_size must be a positive integer")
    return pool_size


def _nsg_channel_reduction(selection_cfg):
    """Return the validated channel reduction used for NSG retrieval."""

    channel_reduction = selection_cfg.get("nsg_channel_reduction", "mean")
    if not isinstance(channel_reduction, str):
        raise ValueError(
            "reference_selection.nsg_channel_reduction must be one of: mean, none"
        )
    channel_reduction = channel_reduction.strip().lower()
    if channel_reduction not in {"mean", "none"}:
        raise ValueError(
            "reference_selection.nsg_channel_reduction must be one of: mean, none"
        )
    return channel_reduction


def _nsg_statistics(selection_cfg):
    """Return the validated ordered statistics used for NSG retrieval."""

    return normalize_nsg_statistics(
        selection_cfg.get(
            "nsg_statistics",
            ("mean", "std", "mean_abs", "rms", "max_abs"),
        )
    )


def _build_decision_scores(mmd_scores, mean_krq, mode):
    """Map auditable kernel components to a high-means-fake decision score."""

    if mode not in _SCORING_MODES:
        raise ValueError(
            f"Unsupported scoring mode: {mode}. "
            f"Expected one of {sorted(_SCORING_MODES)}"
        )
    if mode == "mmd":
        return mmd_scores
    if mean_krq is None:
        raise ValueError("krq_only scoring requires mean_krq")
    return 1.0 - mean_krq


def _original_reference_options(cfg):
    """Return validated fixed-reference options with legacy-compatible defaults."""

    reference_cfg = cfg.get("original_reference", None)
    if reference_cfg is None:
        split = "val"
        start_idx = 0
        load_len = int(cfg.data.ref_load_len)
        ids_file = None
    else:
        split = str(reference_cfg.get("split", "val"))
        start_idx = reference_cfg.get("start_idx", 0)
        load_len = reference_cfg.get("load_len", cfg.data.ref_load_len)
        ids_file = reference_cfg.get("ids_file", None)

    if split not in {"train", "val", "test"}:
        raise ValueError(
            "original_reference.split must be one of: train, val, test"
        )
    if isinstance(start_idx, bool) or not isinstance(start_idx, int) or start_idx < 0:
        raise ValueError("original_reference.start_idx must be a non-negative integer")
    if isinstance(load_len, bool) or not isinstance(load_len, int) or load_len <= 0:
        raise ValueError("original_reference.load_len must be a positive integer")
    if ids_file is not None:
        ids_file = str(ids_file).strip()
        if not ids_file:
            raise ValueError("original_reference.ids_file must be null or a non-empty path")

    return {
        "split": split,
        "start_idx": start_idx,
        "load_len": load_len,
        "ids_file": ids_file,
    }


def _clip_cache_directory(cfg, label, generation_model, split):
    base_dir = Path(to_absolute_path(str(cfg.reference_selection.feature_cache_dir)))
    return (
        base_dir
        / clip_cache_model_key(
            cfg.reference_selection.clip_model_name,
            cfg.reference_selection.clip_pretrained,
        )
        / label
        / generation_model
        / split
    )


def _open_validated_clip_cache(cfg, label, generation_model, split):
    cache_dir = _clip_cache_directory(cfg, label, generation_model, split)
    cache = ClipFeatureCache.open_existing(cache_dir)
    expected = {
        "model_name": str(cfg.reference_selection.clip_model_name),
        "pretrained": str(cfg.reference_selection.clip_pretrained),
        "num_frames": int(cfg.reference_selection.clip_num_frames),
        "dataset_name": str(cfg.data.dataset_name),
        "label": label,
        "generation_model": generation_model,
        "split": split,
    }
    mismatches = {
        field: (getattr(cache.spec, field), expected_value)
        for field, expected_value in expected.items()
        if getattr(cache.spec, field) != expected_value
    }
    if mismatches:
        raise ValueError(
            f"CLIP cache metadata does not match the evaluation request at {cache_dir}: "
            f"{mismatches}"
        )
    return cache


def _dataset_video_ids(dataloader):
    """Return the exact ordered video IDs exposed by a query dataloader."""

    video_ids = getattr(dataloader.dataset, "video_ids", None)
    if video_ids is None:
        raise ValueError(
            "CLIP query pre-caching requires dataloader.dataset.video_ids so cached "
            "embeddings remain aligned with NSG features."
        )
    raw_ids = tuple(str(video_id) for video_id in video_ids)
    normalized_ids = [normalize_video_id(video_id) for video_id in raw_ids]
    if len(normalized_ids) != len(set(normalized_ids)):
        raise ValueError("Query dataset contains duplicate normalized video IDs.")
    return raw_ids


def _merge_clip_cache_requests(requests):
    """Merge repeated datasets while preserving first-seen query-ID order."""

    merged = {}
    for label, generation_model, split, video_ids in requests:
        key = (str(label), str(generation_model), str(split))
        if key not in merged:
            merged[key] = []
        known = {normalize_video_id(video_id) for video_id in merged[key]}
        for video_id in video_ids:
            raw_id = str(video_id)
            normalized_id = normalize_video_id(raw_id)
            if normalized_id not in known:
                merged[key].append(raw_id)
                known.add(normalized_id)
    return [(*key, tuple(video_ids)) for key, video_ids in merged.items()]


def _collect_query_clip_cache_requests(
        evaluation_mode,
        cfg,
        real_only_loader=None,
        test_dataloaders=None):
    """Describe only the query videos that the current evaluation will score."""

    if evaluation_mode == "real_only":
        return [
            (
                "real",
                str(cfg.real_only.real_model),
                str(cfg.real_only.split),
                _dataset_video_ids(real_only_loader),
            )
        ]

    requests = []
    for fake_model, loaders in test_dataloaders.items():
        requests.extend([
            (
                "real",
                str(cfg.data.test_real_model),
                "test",
                _dataset_video_ids(loaders["real"]),
            ),
            (
                "fake",
                str(fake_model),
                "test",
                _dataset_video_ids(loaders["fake"]),
            ),
        ])
    return _merge_clip_cache_requests(requests)


def _cache_query_clip_features(cfg, requests, device):
    """Incrementally cache missing CLIP query features before MMD evaluation.

    Existing entries are validated and skipped. OpenCLIP is loaded only when at
    least one requested query embedding is absent, and one model instance is
    reused for every missing query dataset in this evaluation run.
    """

    requests = list(requests)
    if not requests:
        return

    pending = []
    total_requested = 0
    total_cached = 0
    for label, generation_model, split, video_ids in requests:
        if not video_ids:
            raise ValueError(
                f"CLIP query set is empty: {label}/{generation_model}/{split}"
            )
        total_requested += len(video_ids)
        try:
            cache = _open_validated_clip_cache(
                cfg, label, generation_model, split
            )
        except FileNotFoundError:
            cache = None
            missing_ids = tuple(video_ids)
        else:
            missing_ids = cache.missing(video_ids)
            total_cached += len(video_ids) - len(missing_ids)
        if missing_ids:
            pending.append(
                (label, generation_model, split, tuple(video_ids), missing_ids)
            )

    logger.info(
        f"CLIP query pre-cache check: requested={total_requested}, "
        f"cached={total_cached}, missing={sum(len(item[4]) for item in pending)}"
    )
    if not pending:
        logger.info("All query CLIP features are already cached; skipping extraction")
        return

    if not bool(
            cfg.reference_selection.get("auto_cache_query_features", True)):
        first = pending[0]
        raise RuntimeError(
            "Query CLIP cache is incomplete and automatic extraction is disabled: "
            f"{sum(len(item[4]) for item in pending)} missing; "
            f"first dataset={first[0]}/{first[1]}/{first[2]}, "
            f"first IDs={list(first[4][:10])}"
        )

    clip_model = None
    try:
        logger.info(
            "Loading OpenCLIP to extract missing query features: "
            f"model={cfg.reference_selection.clip_model_name}, "
            f"pretrained={cfg.reference_selection.clip_pretrained}, device={device}"
        )
        clip_model, preprocess, open_clip_version = load_open_clip_model(
            str(cfg.reference_selection.clip_model_name),
            str(cfg.reference_selection.clip_pretrained),
            device,
        )
        embedding_dim = get_image_embedding_dim(clip_model)
        preprocess_fingerprint = fingerprint_preprocess(preprocess)
        data_root = Path(to_absolute_path(str(cfg.data.data_path)))
        num_frames = int(cfg.reference_selection.clip_num_frames)
        frame_batch_size = int(cfg.reference_selection.clip_batch_size)

        for label, generation_model, split, video_ids, _ in pending:
            split_file = (
                data_root
                / "split"
                / label
                / generation_model
                / f"{split}_ids.txt"
            )
            if not split_file.is_file():
                raise FileNotFoundError(
                    f"CLIP query split file does not exist: {split_file}"
                )
            frame_root = (
                data_root
                / "video_frames"
                / label
                / generation_model
                / split
            )
            spec = ClipFeatureCacheSpec(
                model_name=str(cfg.reference_selection.clip_model_name),
                pretrained=str(cfg.reference_selection.clip_pretrained),
                open_clip_version=open_clip_version,
                embedding_dim=embedding_dim,
                num_frames=num_frames,
                frame_source=_CLIP_FRAME_SOURCE,
                preprocess_fingerprint=preprocess_fingerprint,
                split_sha256=sha256_file(split_file),
                dataset_name=str(cfg.data.dataset_name),
                label=label,
                generation_model=generation_model,
                split=split,
            )
            cache = ClipFeatureCache(
                _clip_cache_directory(cfg, label, generation_model, split),
                spec,
            )
            missing_ids = cache.missing(video_ids)
            logger.info(
                "Caching query CLIP features: "
                f"dataset={label}/{generation_model}/{split}, "
                f"queries={len(video_ids)}, missing={len(missing_ids)}"
            )
            for video_id in tqdm(
                    missing_ids,
                    desc=f"Caching CLIP {generation_model}/{split}",
                    unit="video"):
                frame_paths = resolve_video_frame_paths(
                    frame_root / video_id,
                    num_frames,
                )
                embedding = encode_video_frames(
                    clip_model,
                    preprocess,
                    frame_paths,
                    device,
                    frame_batch_size,
                )
                cache.put(
                    video_id,
                    embedding,
                    relative_frame_dir=str(
                        frame_paths[0].parent.relative_to(frame_root.parent)
                    ),
                    frame_names=[path.name for path in frame_paths],
                )

            remaining_ids = cache.missing(video_ids)
            if remaining_ids:
                raise RuntimeError(
                    f"CLIP query cache remains incomplete for "
                    f"{label}/{generation_model}/{split}: "
                    f"{len(remaining_ids)} missing."
                )
            logger.success(
                "Query CLIP cache ready: "
                f"dataset={label}/{generation_model}/{split}, "
                f"queries={len(video_ids)}, path={cache.cache_dir}"
            )
    finally:
        if clip_model is not None:
            del clip_model
        if device.type == "cuda":
            torch.cuda.empty_cache()


@torch.no_grad()
def _build_adaptive_reference_pool(
        model,
        candidate_dataloader,
        device,
        kernel_block_size,
        clip_cache=None,
        normalize_deep_features=False,
        nsg_pool_size=None,
        nsg_channel_reduction="mean",
        nsg_statistics=None):
    raw_batches = []
    deep_batches = []
    candidate_ids = []
    for inputs, labels, batch_ids in tqdm(
            candidate_dataloader,
            desc="Building reference candidate pool",
            unit="batch"):
        if not torch.all(labels == 0):
            raise ValueError("reference candidate pool contains non-real labels")
        inputs = inputs.float()
        _, deep_features = model.net(inputs.to(device), out_feature=True)
        raw_batches.append(inputs)
        deep_batches.append(deep_features.detach().cpu())
        candidate_ids.extend(str(video_id) for video_id in batch_ids)

    if not candidate_ids:
        raise RuntimeError("reference candidate pool is empty")
    normalized_ids = [normalize_video_id(video_id) for video_id in candidate_ids]
    if len(normalized_ids) != len(set(normalized_ids)):
        raise ValueError("reference candidate pool contains duplicate normalized video IDs")

    candidate_raw = torch.cat(raw_batches, dim=0).to(device)
    candidate_deep = torch.cat(deep_batches, dim=0).to(device)
    if candidate_raw.shape[0] != len(candidate_ids):
        raise RuntimeError("candidate NSG features and IDs are misaligned")
    normalized_candidate_deep = None
    if normalize_deep_features:
        candidate_deep_norms = torch.linalg.vector_norm(candidate_deep, dim=1)
        near_zero_mask = (
            candidate_deep_norms <= torch.finfo(candidate_deep.dtype).eps
        )
        if torch.any(near_zero_mask):
            raise RuntimeError(
                "reference candidate pool contains zero deep features: "
                f"count={int(near_zero_mask.sum().item())}"
            )
        normalized_candidate_deep = F.normalize(candidate_deep, p=2, dim=1)
    normalized_candidate_nsg = None
    if nsg_pool_size is not None:
        normalized_candidate_nsg = build_normalized_pooled_nsg_descriptors(
            candidate_raw,
            nsg_pool_size,
            nsg_channel_reduction,
        )
    normalized_candidate_nsg_statistics = None
    if nsg_statistics is not None:
        normalized_candidate_nsg_statistics = (
            build_normalized_nsg_statistical_descriptors(
                candidate_raw,
                nsg_statistics,
            )
        )

    candidate_kernel = precompute_candidate_kernel_matrix(
        candidate_deep,
        candidate_raw,
        model.sigma,
        model.sigma0_u,
        model.ep,
        is_smooth=model.is_smooth,
        block_size=kernel_block_size,
    )
    candidate_clip_embeddings = None
    if clip_cache is not None:
        missing_ids = clip_cache.missing(candidate_ids)
        if missing_ids:
            raise RuntimeError(
                f"CLIP candidate cache is incomplete: {len(missing_ids)} missing; "
                f"first IDs: {list(missing_ids[:10])}"
            )
        candidate_clip_embeddings = clip_cache.load_many(candidate_ids)

    return AdaptiveReferencePool(
        video_ids=tuple(candidate_ids),
        raw_features=candidate_raw,
        deep_features=candidate_deep,
        kernel_matrix=candidate_kernel,
        normalized_deep_features=normalized_candidate_deep,
        normalized_pooled_nsg_features=normalized_candidate_nsg,
        nsg_pool_size=nsg_pool_size,
        nsg_channel_reduction=nsg_channel_reduction,
        normalized_nsg_statistical_features=normalized_candidate_nsg_statistics,
        nsg_statistics=tuple(nsg_statistics) if nsg_statistics is not None else (),
        clip_embeddings=candidate_clip_embeddings,
    )


def _candidate_video_ids(candidate_dataloader):
    video_ids = getattr(candidate_dataloader.dataset, "video_ids", None)
    if video_ids is None:
        raise ValueError(
            "reference candidate dataset must expose ordered video_ids"
        )
    candidate_ids = tuple(str(video_id) for video_id in video_ids)
    if not candidate_ids:
        raise RuntimeError("reference candidate pool is empty")
    normalized_ids = [normalize_video_id(video_id) for video_id in candidate_ids]
    if len(normalized_ids) != len(set(normalized_ids)):
        raise ValueError(
            "reference candidate pool contains duplicate normalized video IDs"
        )
    return candidate_ids


@torch.no_grad()
def _build_compact_fixed_random_reference_pool(
        model,
        candidate_dataloader,
        fixed_random_groups,
        device):
    """Load only the union of references used by fixed random groups.

    Group selection still addresses the complete ordered candidate-ID pool.
    The compact mapping changes storage only: every selected raw/deep feature
    and every group KRR term is computed by the same model and composite kernel
    used by the legacy full-pool path.
    """

    candidate_ids = _candidate_video_ids(candidate_dataloader)
    if not fixed_random_groups:
        raise ValueError("fixed_random_groups must not be empty")

    required_candidate_indices = set()
    for group in fixed_random_groups:
        if not group.selections:
            raise ValueError(
                f"fixed random group {group.group_number} must not be empty"
            )
        for selection in group.selections:
            candidate_index = selection.candidate_index
            if not 0 <= candidate_index < len(candidate_ids):
                raise IndexError(
                    f"group {group.group_number} contains an out-of-range candidate index"
                )
            if selection.reference_id != candidate_ids[candidate_index]:
                raise ValueError(
                    f"group {group.group_number} reference ID and candidate index are misaligned"
                )
            required_candidate_indices.add(candidate_index)

    ordered_candidate_indices = tuple(sorted(required_candidate_indices))
    candidate_to_compact = [-1] * len(candidate_ids)
    compact_by_id = {}
    for compact_index, candidate_index in enumerate(ordered_candidate_indices):
        candidate_to_compact[candidate_index] = compact_index
        compact_by_id[candidate_ids[candidate_index]] = compact_index

    compact_count = len(ordered_candidate_indices)
    raw_features = None
    deep_features = None
    loaded = [False] * compact_count
    for inputs, labels, batch_ids in tqdm(
            candidate_dataloader,
            desc="Building compact fixed-random reference pool",
            unit="batch"):
        if not torch.all(labels == 0):
            raise ValueError("reference candidate pool contains non-real labels")
        batch_ids = [str(video_id) for video_id in batch_ids]
        batch_positions = [
            position
            for position, video_id in enumerate(batch_ids)
            if video_id in compact_by_id
        ]
        # Preserve the legacy feature-mapping batch exactly.  The TALL mapping
        # can depend on both complete batch composition and forward-call
        # sequence, so every candidate batch must pass through model.net even
        # when none of its features are retained by the compact pool.
        full_inputs = inputs.float().to(device)
        _, full_deep = model.net(full_inputs, out_feature=True)
        if not batch_positions:
            continue

        if raw_features is None:
            raw_features = torch.empty(
                (compact_count, *inputs.shape[1:]),
                device=device,
                dtype=torch.float32,
            )
        batch_position_tensor = torch.tensor(
            batch_positions,
            device=device,
            dtype=torch.long,
        )
        selected_inputs = full_inputs.index_select(0, batch_position_tensor)
        selected_deep = full_deep.index_select(0, batch_position_tensor)
        if deep_features is None:
            deep_features = torch.empty(
                (compact_count, selected_deep.shape[1]),
                device=device,
                dtype=selected_deep.dtype,
            )

        compact_positions = [
            compact_by_id[batch_ids[position]] for position in batch_positions
        ]
        compact_position_tensor = torch.tensor(
            compact_positions,
            device=device,
            dtype=torch.long,
        )
        raw_features.index_copy_(0, compact_position_tensor, selected_inputs)
        deep_features.index_copy_(
            0,
            compact_position_tensor,
            selected_deep.detach(),
        )
        for compact_position in compact_positions:
            if loaded[compact_position]:
                raise ValueError(
                    "reference candidate loader yielded a selected video more than once"
                )
            loaded[compact_position] = True

    missing_compact_indices = [
        index for index, was_loaded in enumerate(loaded) if not was_loaded
    ]
    if missing_compact_indices:
        missing_ids = [
            candidate_ids[ordered_candidate_indices[index]]
            for index in missing_compact_indices[:10]
        ]
        raise RuntimeError(
            "compact fixed-random reference pool is incomplete: "
            f"{len(missing_compact_indices)} missing; first IDs: {missing_ids}"
        )

    group_mean_krr = []
    for group in tqdm(
            fixed_random_groups,
            desc="Precomputing fixed-random group KRR",
            unit="group"):
        compact_indices = torch.tensor(
            [
                candidate_to_compact[selection.candidate_index]
                for selection in group.selections
            ],
            device=device,
            dtype=torch.long,
        )
        group_raw = raw_features.index_select(0, compact_indices)
        group_deep = deep_features.index_select(0, compact_indices)
        group_kernel = composite_kernel_matrix(
            group_deep,
            group_deep,
            group_raw,
            group_raw,
            model.sigma,
            model.sigma0_u,
            model.ep,
            is_smooth=model.is_smooth,
        )
        group_mean_krr.append(group_kernel.mean())

    compact_raw_gib = (
        raw_features.numel() * raw_features.element_size() / 1024 ** 3
    )
    logger.info(
        "Compact fixed-random reference storage: "
        f"candidates={len(candidate_ids)}, selected_union={compact_count}, "
        f"raw_gpu_gib={compact_raw_gib:.3f}"
    )
    return CompactFixedRandomReferencePool(
        video_ids=candidate_ids,
        raw_features=raw_features,
        deep_features=deep_features,
        candidate_to_compact=tuple(candidate_to_compact),
        group_numbers=tuple(group.group_number for group in fixed_random_groups),
        group_mean_krr=torch.stack(group_mean_krr),
    )


def _fixed_random_groups_hash(fixed_random_groups):
    hasher = hashlib.sha256()
    for group in fixed_random_groups:
        hasher.update(f"{group.group_number}\0{group.group_seed}\0".encode("utf-8"))
        for selection in group.selections:
            hasher.update(
                (
                    f"{selection.rank}\0{selection.candidate_index}\0"
                    f"{selection.reference_id}\0"
                ).encode("utf-8")
            )
    return hasher.hexdigest()


def _save_fixed_random_outputs(
        cfg,
        fixed_random_groups,
        reference_groups_hash,
        group_score_rows):
    os.makedirs(cfg.log_path, exist_ok=True)
    group_rows = []
    group_num = len(fixed_random_groups)
    group_size = len(fixed_random_groups[0].selections)
    for group in fixed_random_groups:
        for selection in group.selections:
            group_rows.append({
                "group_number": group.group_number,
                "group_seed": group.group_seed,
                "position": selection.rank,
                "reference_id": selection.reference_id,
                "candidate_index": selection.candidate_index,
                "group_num": group_num,
                "group_size": group_size,
                "reference_groups_hash": reference_groups_hash,
            })
    groups_path = os.path.join(
        cfg.log_path,
        cfg.reference_selection.random_groups_output_file,
    )
    pd.DataFrame(group_rows).to_csv(groups_path, index=False)
    group_scores_path = os.path.join(
        cfg.log_path,
        cfg.reference_selection.random_group_scores_output_file,
    )
    pd.DataFrame(group_score_rows).to_csv(group_scores_path, index=False)
    logger.success(f"Fixed random reference groups saved to {groups_path}")
    logger.success(f"Fixed random group scores saved to {group_scores_path}")


def _classification_metrics(
        real_scores,
        fake_scores,
        regression_model=None,
        threshold=1.0):
    raw_predict = torch.cat([real_scores, fake_scores], dim=0).cpu()
    if regression_model is None:
        predict = (raw_predict > threshold).int()
    else:
        predict = torch.as_tensor(
            regression_model.predict(raw_predict.reshape(-1, 1).numpy())
        )
    labels = torch.cat(
        [torch.zeros(len(real_scores)), torch.ones(len(fake_scores))], dim=0
    )
    return {
        "precision": precision_score(labels.numpy(), predict.numpy()),
        "recall": recall_score(labels.numpy(), predict.numpy()),
        "f1": f1_score(labels.numpy(), predict.numpy()),
        "accuracy": accuracy_score(labels.numpy(), predict.numpy()),
        "auroc": roc_auc_score(labels.numpy(), raw_predict.numpy()),
    }


def _real_only_metrics(real_scores, regression_model=None, threshold=1.0):
    """Summarize false positives for an all-real query set."""

    real_scores = torch.as_tensor(real_scores).reshape(-1).cpu()
    if real_scores.numel() == 0:
        raise ValueError("real_scores must not be empty")
    if regression_model is None:
        predictions = (real_scores > threshold).int()
    else:
        predictions = torch.as_tensor(
            regression_model.predict(real_scores.reshape(-1, 1).numpy())
        ).reshape(-1).int()
    if predictions.shape[0] != real_scores.shape[0]:
        raise RuntimeError("real-only predictions and scores are misaligned")

    false_positives = int((predictions == 1).sum().item())
    true_negatives = int((predictions == 0).sum().item())
    num_real = int(real_scores.numel())
    tnr = true_negatives / num_real
    fpr = false_positives / num_real
    return {
        "num_real": num_real,
        "true_negatives": true_negatives,
        "false_positives": false_positives,
        "real_accuracy": tnr,
        "tnr": tnr,
        "fpr": fpr,
        "mean_decision_score": float(real_scores.mean().item()),
        # Legacy alias retained for direct callers. Higher-level evaluation
        # replaces this with the actual MMD mean when using krq_only.
        "mean_mmd_score": float(real_scores.mean().item()),
        "predictions": predictions,
    }


@torch.no_grad()
def _score_adaptive_query_loader(
        model,
        query_dataloader,
        reference_pool,
        selection_mode,
        selection_cfg,
        query_label,
        generator_name,
        checkpoint_path,
        checkpoint_hash,
        clip_cache=None,
        fixed_random_groups=None,
        reference_groups_hash=None,
        scoring_mode="mmd",
        scoring_threshold=1.0):
    device = next(model.parameters()).device
    scores = []
    query_rows = []
    selection_rows = []
    for inputs, labels, query_ids in tqdm(
            query_dataloader,
            desc=f"Scoring {generator_name} label={query_label}",
            leave=False):
        expected_label = float(query_label)
        if not torch.all(labels == expected_label):
            raise ValueError(
                f"query loader for label={query_label} contains unexpected labels"
            )
        query_ids = [str(query_id) for query_id in query_ids]
        query_raw = inputs.float().to(device)
        _, query_deep = model.net(query_raw, out_feature=True)
        query_clip_embeddings = None
        if selection_mode in _CLIP_REFERENCE_MODES:
            if clip_cache is None:
                raise ValueError(f"{selection_mode} requires a query CLIP cache")
            missing_ids = clip_cache.missing(query_ids)
            if missing_ids:
                raise RuntimeError(
                    f"CLIP query cache is incomplete for {generator_name}: "
                    f"{len(missing_ids)} missing; first IDs: {list(missing_ids[:10])}"
                )
            query_clip_embeddings = clip_cache.load_many(query_ids)

        if selection_mode == _FIXED_RANDOM_AVERAGE_MODE:
            if fixed_random_groups is None or reference_groups_hash is None:
                raise ValueError(
                    "fixed_random_average requires pre-generated reference groups"
                )
            batch_result = score_fixed_random_average_batch(
                reference_pool,
                fixed_random_groups,
                query_ids,
                query_raw,
                query_deep,
                model.sigma,
                model.sigma0_u,
                model.ep,
                model.is_smooth,
            )
        else:
            batch_result = select_and_score_adaptive_batch(
                reference_pool,
                query_ids,
                query_raw,
                query_deep,
                selection_mode,
                int(selection_cfg.top_n),
                int(selection_cfg.random_seed),
                model.sigma,
                model.sigma0_u,
                model.ep,
                model.is_smooth,
                query_clip_embeddings=query_clip_embeddings,
            )
        batch_mmd_scores = batch_result.scores.detach().cpu()
        batch_mean_krr = batch_result.mean_krr.detach().cpu()
        batch_mean_krq = batch_result.mean_krq.detach().cpu()
        batch_kqq = batch_result.kqq.detach().cpu()
        reconstructed_scores = batch_mean_krr - 2 * batch_mean_krq + batch_kqq
        if not torch.allclose(
                batch_mmd_scores,
                reconstructed_scores,
                rtol=1e-5,
                atol=1e-6):
            max_error = torch.max(
                torch.abs(batch_mmd_scores - reconstructed_scores)
            ).item()
            raise RuntimeError(
                "Adaptive MMD component reconstruction failed: "
                f"maximum absolute error={max_error:.3e}"
            )
        batch_decision_scores = _build_decision_scores(
            batch_mmd_scores,
            batch_mean_krq,
            scoring_mode,
        )
        batch_predictions = (batch_decision_scores > scoring_threshold).int()
        scores.append(batch_decision_scores)

        if selection_mode == _FIXED_RANDOM_AVERAGE_MODE:
            batch_group_scores = batch_result.group_scores.detach().cpu()
            batch_group_mean_krr = batch_result.group_mean_krr.detach().cpu()
            batch_group_mean_krq = batch_result.group_mean_krq.detach().cpu()
            batch_group_kqq = batch_result.group_kqq.detach().cpu()
            batch_mmd_score_std = batch_result.mmd_score_std.detach().cpu()
            batch_mmd_score_min = batch_result.mmd_score_min.detach().cpu()
            batch_mmd_score_max = batch_result.mmd_score_max.detach().cpu()

        for index, query_id in enumerate(query_ids):
            query_row = {
                "generator": generator_name,
                "query_id": query_id,
                "query_label": query_label,
                "mmd_score": float(batch_mmd_scores[index]),
                "decision_score": float(batch_decision_scores[index]),
                "score_mode": scoring_mode,
                "mean_krr": float(batch_mean_krr[index]),
                "mean_krq": float(batch_mean_krq[index]),
                "kqq": float(batch_kqq[index]),
                "prediction": int(batch_predictions[index]),
                "threshold": float(scoring_threshold),
                "reference_mode": selection_mode,
            }
            if selection_mode == _FIXED_RANDOM_AVERAGE_MODE:
                query_row.update({
                    "random_seed": int(selection_cfg.random_seed),
                    "candidate_pool_size": len(reference_pool.video_ids),
                    "memory_efficient": bool(
                        getattr(selection_cfg, "memory_efficient", False)
                    ),
                    "checkpoint_path": checkpoint_path,
                    "checkpoint_hash": checkpoint_hash,
                    "group_num": len(fixed_random_groups),
                    "group_size": len(fixed_random_groups[0].selections),
                    "mmd_score_std": float(batch_mmd_score_std[index]),
                    "mmd_score_min": float(batch_mmd_score_min[index]),
                    "mmd_score_max": float(batch_mmd_score_max[index]),
                    "reference_groups_hash": reference_groups_hash,
                })
                for group_index, group in enumerate(fixed_random_groups):
                    selection_rows.append({
                        "generator": generator_name,
                        "query_id": query_id,
                        "query_label": query_label,
                        "group_number": group.group_number,
                        "group_seed": group.group_seed,
                        "mmd_score": float(batch_group_scores[group_index, index]),
                        "mean_krr": float(batch_group_mean_krr[group_index, index]),
                        "mean_krq": float(batch_group_mean_krq[group_index, index]),
                        "kqq": float(batch_group_kqq[group_index, index]),
                        "reference_mode": selection_mode,
                        "group_num": len(fixed_random_groups),
                        "group_size": len(group.selections),
                        "random_seed": int(selection_cfg.random_seed),
                        "memory_efficient": bool(
                            getattr(selection_cfg, "memory_efficient", False)
                        ),
                        "reference_groups_hash": reference_groups_hash,
                    })
            else:
                query_row.update({
                    "top_n": int(selection_cfg.top_n),
                    "random_seed": int(selection_cfg.random_seed),
                    "candidate_pool_size": len(reference_pool.video_ids),
                    "checkpoint_path": checkpoint_path,
                    "checkpoint_hash": checkpoint_hash,
                })
                if selection_mode == "nsg_pooled_topn":
                    query_row["nsg_pool_size"] = reference_pool.nsg_pool_size
                    query_row["nsg_channel_reduction"] = (
                        reference_pool.nsg_channel_reduction
                    )
                elif selection_mode == "nsg_statistics_topn":
                    query_row["nsg_statistics"] = "|".join(
                        reference_pool.nsg_statistics
                    )
                for selection in batch_result.selections[index]:
                    selection_row = {
                        "generator": generator_name,
                        "query_id": query_id,
                        "query_label": query_label,
                        "reference_id": selection.reference_id,
                        "candidate_index": selection.candidate_index,
                        "rank": selection.rank,
                        "reference_mode": selection_mode,
                        "top_n": int(selection_cfg.top_n),
                        "random_seed": int(selection_cfg.random_seed),
                    }
                    if selection_mode == "deep_feature_topn":
                        selection_row["deep_feature_similarity"] = (
                            selection.similarity
                        )
                    elif selection_mode == "nsg_pooled_topn":
                        selection_row["nsg_similarity"] = selection.similarity
                        selection_row["nsg_pool_size"] = reference_pool.nsg_pool_size
                        selection_row["nsg_channel_reduction"] = (
                            reference_pool.nsg_channel_reduction
                        )
                    elif selection_mode == "nsg_statistics_topn":
                        selection_row["nsg_statistical_similarity"] = (
                            selection.similarity
                        )
                        selection_row["nsg_statistics"] = "|".join(
                            reference_pool.nsg_statistics
                        )
                    else:
                        # Preserve the existing CSV schema for every legacy
                        # adaptive mode, including random/fixed selections.
                        selection_row["clip_similarity"] = selection.similarity
                    selection_rows.append(selection_row)
            query_rows.append(query_row)

    if not scores:
        raise RuntimeError(f"query loader is empty for {generator_name}, label={query_label}")
    return torch.cat(scores), query_rows, selection_rows


@torch.no_grad()
def _score_original_real_query_loader(
        model,
        query_dataloader,
        feature_ref,
        ref_data,
        dataset_name,
        checkpoint_path,
        checkpoint_hash,
        regression_model=None,
        scoring_mode="mmd",
        scoring_threshold=1.0):
    """Score one ordered all-real loader with the legacy fixed reference set."""

    model.eval()
    device = next(model.parameters()).device
    scores = []
    mean_krr_values = []
    mean_krq_values = []
    kqq_values = []
    query_ids = []
    for batch in tqdm(
            query_dataloader,
            desc=f"Scoring {dataset_name} real-only",
            leave=False):
        if len(batch) < 3:
            raise ValueError("real-only evaluation requires ID-bearing batches")
        inputs, labels, batch_ids = batch
        if not torch.all(labels == 0):
            raise ValueError("real-only query loader contains non-real labels")
        inputs = inputs.float().to(device)
        _, deep_features = model.net(inputs, out_feature=True)
        batch_result = MMD_batch2(
            torch.cat([feature_ref, deep_features], dim=0),
            feature_ref.shape[0],
            torch.cat([ref_data, inputs], dim=0).view(
                ref_data.shape[0] + inputs.shape[0], -1
            ),
            model.sigma,
            model.sigma0_u,
            model.ep,
            is_smooth=model.is_smooth,
            return_components=True,
        )
        (
            batch_scores,
            batch_mean_krr,
            batch_mean_krq,
            batch_kqq,
        ) = (value.cpu() for value in batch_result)
        scores.append(batch_scores)
        mean_krr_values.append(batch_mean_krr)
        mean_krq_values.append(batch_mean_krq)
        kqq_values.append(batch_kqq)
        query_ids.extend(str(video_id) for video_id in batch_ids)

    if not scores:
        raise RuntimeError(f"real-only query loader is empty for {dataset_name}")
    scores = torch.cat(scores)
    mean_krr_values = torch.cat(mean_krr_values)
    mean_krq_values = torch.cat(mean_krq_values)
    kqq_values = torch.cat(kqq_values)
    if len(query_ids) != len(scores):
        raise RuntimeError("real-only video IDs and original MMD scores are misaligned")
    decision_scores = _build_decision_scores(
        scores,
        mean_krq_values,
        scoring_mode,
    )
    metrics = _real_only_metrics(
        decision_scores,
        regression_model,
        threshold=scoring_threshold,
    )
    metrics["mean_mmd_score"] = float(scores.mean().item())
    metrics["mean_krq"] = float(mean_krq_values.mean().item())
    rows = []
    for query_id, score, decision_score, mean_krr, mean_krq, kqq, prediction in zip(
            query_ids,
            scores,
            decision_scores,
            mean_krr_values,
            mean_krq_values,
            kqq_values,
            metrics["predictions"]):
        rows.append({
            "generator": dataset_name,
            "query_id": query_id,
            "query_label": 0,
            "mmd_score": float(score),
            "decision_score": float(decision_score),
            "score_mode": scoring_mode,
            "mean_krr": float(mean_krr),
            "mean_krq": float(mean_krq),
            "kqq": float(kqq),
            "prediction": int(prediction),
            "threshold": float(scoring_threshold),
            "reference_mode": "original",
            "top_n": int(feature_ref.shape[0]),
            "random_seed": None,
            "candidate_pool_size": int(feature_ref.shape[0]),
            "checkpoint_path": checkpoint_path,
            "checkpoint_hash": checkpoint_hash,
        })
    return decision_scores, rows, metrics

@hydra.main(
    config_path="configs/nsg-vd-224x224",
    config_name="test.yaml",
    version_base=None,
)
def main(cfg: DictConfig):
    # Setup Logging
    logger.info(OmegaConf.to_yaml(cfg))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg.seed)
    evaluation_mode = _evaluation_mode(cfg)
    reference_mode = _reference_selection_mode(cfg)
    nsg_pool_size = (
        _nsg_pool_size(cfg.reference_selection)
        if reference_mode == "nsg_pooled_topn"
        else None
    )
    nsg_channel_reduction = (
        _nsg_channel_reduction(cfg.reference_selection)
        if reference_mode == "nsg_pooled_topn"
        else "mean"
    )
    nsg_statistics = (
        _nsg_statistics(cfg.reference_selection)
        if reference_mode == "nsg_statistics_topn"
        else None
    )
    scoring_mode, scoring_threshold = _scoring_options(cfg)
    if scoring_mode == "krq_only" and bool(cfg.regression):
        raise ValueError(
            "regression calibration is not supported with krq_only scoring"
        )
    is_adaptive = reference_mode != "original"
    record_original_scores = (
        reference_mode == "original"
        and (
            bool(cfg.reference_selection.get("save_original_query_scores", False))
            or scoring_mode == "krq_only"
        )
    )
    logger.info(f"Evaluation mode: {evaluation_mode}")
    logger.info(f"Reference-selection mode: {reference_mode}")
    logger.info(
        f"Scoring mode: {scoring_mode} | decision threshold: {scoring_threshold}"
    )
    if record_original_scores:
        logger.info("Original per-query score logging is enabled")

    # ----------------------------------- Model ---------------------------------- #
    logger.info(f"Loading model: {cfg.model.name}")
    if cfg.model.name in ["Velocity_Single_TALL_MMD", "Score_Single_TALL_MMD"]:
        logger.info("Using single layer of TALL_MMD model")
        discriminator = SingleSwinBlockDiscriminator(num_features=cfg.model.feature_dim)
    else:
        raise ValueError(f"Unsupported model: {cfg.model.name}")
    
    model = deep_MMD(discriminator=discriminator, 
                        sigma=cfg.model.sigma, 
                        sigma0=cfg.model.sigma0, 
                        epsilon=cfg.model.epsilon, 
                        img_size=cfg.model.img_size, 
                        is_yy_zero=cfg.model.is_yy_zero,
                        is_smooth=cfg.model.is_smooth)
    model.load_state_dict(torch.load(cfg.ckpt_path, weights_only=True))
    if torch.cuda.device_count() >= cfg.trainer.num_gpus and cfg.trainer.num_gpus > 1:
        logger.info(f"Using {cfg.trainer.num_gpus} GPUs for data parallelism.")
        model.net = nn.DataParallel(model.net, device_ids=cfg.trainer.device_ids[:cfg.trainer.num_gpus])
    model = model.to(device)
    model.eval()
    
    # ----------------------------------- Data ----------------------------------- #
    generation_models = get_generation_models(cfg.data.dataset_name)
    original_reference_options = None
    fixed_random_groups = None
    reference_groups_hash = None
    if is_adaptive:
        if cfg.data.get("ref_models", None) is not None:
            raise ValueError(
                "Adaptive reference selection currently requires one explicit "
                "MSR-VTT candidate pool; multi-source ref_models is unsupported."
            )
        candidate_dataloader = get_reference_candidate_dataloader(
            cfg.data,
            cfg.data.ref_model,
            mode=cfg.data.ref_mode,
            load_len=int(cfg.reference_selection.candidate_pool_size),
            resolution_size=cfg.data.resolution_size,
        )
    elif cfg.data.get("ref_models", None) is not None:
        ref_dataloaders = get_ref_dataloaders(
            cfg.data,
            cfg.data.ref_models,
            mode="test",
        )
    else:
        original_reference_options = _original_reference_options(cfg)
        original_ids_file = original_reference_options["ids_file"]
        if original_ids_file is not None:
            original_ids_file = to_absolute_path(original_ids_file)
            if not Path(original_ids_file).is_file():
                raise FileNotFoundError(
                    f"Original reference ID file does not exist: {original_ids_file}"
                )
        ref_dataloader = get_ref_dataloader(cfg.data, 
                                        cfg.data.ref_model,
                                        mode=original_reference_options["split"],
                                        resolution_size=cfg.data.resolution_size,
                                        load_len=original_reference_options["load_len"],
                                        start_idx=original_reference_options["start_idx"],
                                        ids_file=original_ids_file)
        logger.info(
            "Original fixed reference set: "
            f"model={cfg.data.ref_model}, "
            f"split={original_reference_options['split']}, "
            f"start_idx={original_reference_options['start_idx']}, "
            f"requested={original_reference_options['load_len']}, "
            f"ids_file={original_ids_file}"
        )
    if evaluation_mode == "real_only":
        real_model = str(cfg.real_only.real_model)
        real_split = str(cfg.real_only.split)
        if get_label_from_generation_model(real_model) != "real":
            raise ValueError(
                f"real_only.real_model must identify a real dataset, got {real_model}"
            )
        real_only_loader = get_real_score_dataloader(
            cfg.data,
            real_model,
            real_split,
            load_len=int(cfg.real_only.load_len),
            start_idx=int(cfg.real_only.start_idx),
            batch_size=int(cfg.real_only.batch_size),
            resolution_size=cfg.data.resolution_size,
            return_video_id=True,
        )
        logger.info(
            "Real-only query set: "
            f"model={real_model}, split={real_split}, "
            f"start_idx={cfg.real_only.start_idx}, requested={cfg.real_only.load_len}, "
            f"effective={len(real_only_loader.dataset)}, batch_size={cfg.real_only.batch_size}"
        )
    else:
        test_dataloaders = {}
        for fake_model in generation_models["fake"]["test"]:
            for real_model in get_generation_models(cfg.data.dataset_name)["real"]["test"]:
                real_model = cfg.data.test_real_model
                if fake_model == "Sora":
                    load_len = 56
                else:
                    load_len = cfg.data.test_load_len
                test_datasets = get_score_datasets(cfg.data,
                                                  "test",
                                                  load_len=load_len,
                                                  real_model=real_model,
                                                  generation_model=fake_model,
                                                  filter=False,
                                                  resolution_size=cfg.data.resolution_size,
                                                  return_video_id=(is_adaptive or record_original_scores))
                test_loader = get_data_loaders_for_mmd(
                    cfg.data,
                    test_datasets,
                    batch_size=cfg.data.val_batch_size,
                    shuffle=not is_adaptive,
                )
                test_dataloaders[f"{fake_model}"] = test_loader

    if reference_mode in _CLIP_REFERENCE_MODES:
        query_cache_requests = _collect_query_clip_cache_requests(
            evaluation_mode,
            cfg,
            real_only_loader=(
                real_only_loader if evaluation_mode == "real_only" else None
            ),
            test_dataloaders=(
                test_dataloaders if evaluation_mode == "standard" else None
            ),
        )
        _cache_query_clip_features(cfg, query_cache_requests, device)

    checkpoint_path = str(Path(to_absolute_path(str(cfg.ckpt_path))).resolve())
    checkpoint_hash = sha256_file(Path(checkpoint_path))
    logger.info(f"Checkpoint: path={checkpoint_path}, sha256={checkpoint_hash}")
    logger.info(
        f"Kernel parameters: epsilon={model.ep.item():.10g}, "
        f"sigma={model.sigma.item():.10g}, sigma0={model.sigma0_u.item():.10g}, "
        f"is_smooth={model.is_smooth}"
    )

    if is_adaptive:
        candidate_clip_cache = None
        if reference_mode in _CLIP_REFERENCE_MODES:
            candidate_clip_cache = _open_validated_clip_cache(
                cfg,
                "real",
                cfg.data.ref_model,
                cfg.data.ref_mode,
            )
            logger.info(
                "Using cached OpenCLIP embeddings: "
                f"model={candidate_clip_cache.spec.model_name}, "
                f"pretrained={candidate_clip_cache.spec.pretrained}, "
                f"open_clip={candidate_clip_cache.spec.open_clip_version}"
            )
        if reference_mode == _FIXED_RANDOM_AVERAGE_MODE:
            candidate_ids = _candidate_video_ids(candidate_dataloader)
            fixed_random_groups = build_fixed_random_groups(
                candidate_ids,
                group_num=int(cfg.reference_selection.group_num),
                group_size=int(cfg.reference_selection.group_size),
                random_seed=int(cfg.reference_selection.random_seed),
            )
            memory_efficient = bool(
                cfg.reference_selection.get("memory_efficient", False)
            )
            if memory_efficient:
                reference_pool = _build_compact_fixed_random_reference_pool(
                    model,
                    candidate_dataloader,
                    fixed_random_groups,
                    device,
                )
            else:
                reference_pool = _build_adaptive_reference_pool(
                    model,
                    candidate_dataloader,
                    device,
                    int(cfg.reference_selection.kernel_block_size),
                    clip_cache=None,
                )
            reference_groups_hash = _fixed_random_groups_hash(fixed_random_groups)
            logger.info(
                "Reference candidate pool: "
                f"requested={cfg.reference_selection.candidate_pool_size}, "
                f"effective={len(reference_pool.video_ids)}, "
                f"group_num={cfg.reference_selection.group_num}, "
                f"group_size={cfg.reference_selection.group_size}, "
                f"memory_efficient={memory_efficient}, "
                f"split={cfg.data.ref_mode}, "
                f"reference_groups_hash={reference_groups_hash}"
            )
        else:
            if bool(cfg.reference_selection.get("memory_efficient", False)):
                raise ValueError(
                    "reference_selection.memory_efficient is supported only "
                    "for fixed_random_average"
                )
            reference_pool = _build_adaptive_reference_pool(
                model,
                candidate_dataloader,
                device,
                int(cfg.reference_selection.kernel_block_size),
                clip_cache=candidate_clip_cache,
                normalize_deep_features=(
                    reference_mode == "deep_feature_topn"
                ),
                nsg_pool_size=nsg_pool_size,
                nsg_channel_reduction=nsg_channel_reduction,
                nsg_statistics=nsg_statistics,
            )
            logger.info(
                f"Reference candidate pool: requested={cfg.reference_selection.candidate_pool_size}, "
                f"effective={len(reference_pool.video_ids)}, top_n={cfg.reference_selection.top_n}, "
                f"split={cfg.data.ref_mode}, nsg_pool_size={nsg_pool_size}, "
                f"nsg_channel_reduction={nsg_channel_reduction}, "
                f"nsg_statistics={nsg_statistics}"
            )
    elif cfg.data.get("ref_models", None) is not None and cfg.data.get("ref_ratio", None) is not None:
        feature_ref, ref_data = get_ref_features_multi_source(
            model,
            ref_dataloaders,
            cfg.data.ref_ratio,
            cfg.data.ref_load_len,
        )
    else:
        feature_ref, ref_data = get_ref_features(
            model,
            ref_dataloader,
            original_reference_options["load_len"],
        )
    if not is_adaptive:
        feature_ref = feature_ref.cuda()
    regression_model = None

    if evaluation_mode == "real_only":
        all_selection_rows = []
        if is_adaptive:
            query_clip_cache = None
            if reference_mode in _CLIP_REFERENCE_MODES:
                query_clip_cache = _open_validated_clip_cache(
                    cfg,
                    "real",
                    real_model,
                    real_split,
                )
            real_scores, query_rows, all_selection_rows = _score_adaptive_query_loader(
                model,
                real_only_loader,
                reference_pool,
                reference_mode,
                cfg.reference_selection,
                query_label=0,
                generator_name=real_model,
                checkpoint_path=checkpoint_path,
                checkpoint_hash=checkpoint_hash,
                clip_cache=query_clip_cache,
                fixed_random_groups=fixed_random_groups,
                reference_groups_hash=reference_groups_hash,
                scoring_mode=scoring_mode,
                scoring_threshold=scoring_threshold,
            )
            real_metrics = _real_only_metrics(
                real_scores,
                regression_model,
                threshold=scoring_threshold,
            )
            real_metrics["mean_mmd_score"] = float(
                sum(row["mmd_score"] for row in query_rows) / len(query_rows)
            )
            real_metrics["mean_krq"] = float(
                sum(row["mean_krq"] for row in query_rows) / len(query_rows)
            )
        else:
            real_scores, query_rows, real_metrics = _score_original_real_query_loader(
                model,
                real_only_loader,
                feature_ref,
                ref_data,
                real_model,
                checkpoint_path,
                checkpoint_hash,
                regression_model,
                scoring_mode,
                scoring_threshold,
            )

        os.makedirs(cfg.log_path, exist_ok=True)
        summary_path = os.path.join(
            cfg.log_path,
            cfg.real_only.summary_output_file,
        )
        summary_row = {
            "dataset": real_model,
            "split": real_split,
            "start_idx": int(cfg.real_only.start_idx),
            "requested_load_len": int(cfg.real_only.load_len),
            "evaluated_real": real_metrics["num_real"],
            "true_negatives": real_metrics["true_negatives"],
            "false_positives": real_metrics["false_positives"],
            "real_accuracy_percent": 100 * real_metrics["real_accuracy"],
            "tnr_percent": 100 * real_metrics["tnr"],
            "fpr_percent": 100 * real_metrics["fpr"],
            "mean_mmd_score": real_metrics["mean_mmd_score"],
            "mean_krq": real_metrics["mean_krq"],
            "mean_decision_score": real_metrics["mean_decision_score"],
            "score_mode": scoring_mode,
            "threshold": scoring_threshold,
            "reference_mode": reference_mode,
            "reference_size": (
                int(cfg.reference_selection.group_size)
                if reference_mode == _FIXED_RANDOM_AVERAGE_MODE
                else (
                    int(cfg.reference_selection.top_n)
                    if is_adaptive else int(feature_ref.shape[0])
                )
            ),
            "checkpoint_path": checkpoint_path,
            "checkpoint_hash": checkpoint_hash,
        }
        if reference_mode == _FIXED_RANDOM_AVERAGE_MODE:
            summary_row.update({
                "group_num": len(fixed_random_groups),
                "group_size": len(fixed_random_groups[0].selections),
                "memory_efficient": bool(
                    cfg.reference_selection.get("memory_efficient", False)
                ),
                "reference_groups_hash": reference_groups_hash,
            })
        pd.DataFrame([summary_row]).to_csv(summary_path, index=False)

        query_score_path = os.path.join(
            cfg.log_path,
            cfg.reference_selection.query_score_output_file,
        )
        pd.DataFrame(query_rows).to_csv(query_score_path, index=False)
        if reference_mode == _FIXED_RANDOM_AVERAGE_MODE:
            _save_fixed_random_outputs(
                cfg,
                fixed_random_groups,
                reference_groups_hash,
                all_selection_rows,
            )
        elif is_adaptive:
            selection_path = os.path.join(
                cfg.log_path,
                cfg.reference_selection.selection_output_file,
            )
            pd.DataFrame(all_selection_rows).to_csv(selection_path, index=False)
            logger.success(f"Reference selections saved to {selection_path}")

        logger.info(
            f"Real-only result: dataset={real_model}/{real_split} | "
            f"N={real_metrics['num_real']} | TN={real_metrics['true_negatives']} | "
            f"FP={real_metrics['false_positives']} | "
            f"TNR={real_metrics['tnr']:.4f} | FPR={real_metrics['fpr']:.4f} | "
            f"Mean MMD={real_metrics['mean_mmd_score']:.6f} | "
            f"Mean decision score={real_metrics['mean_decision_score']:.6f}"
        )
        logger.success(f"Real-only summary saved to {summary_path}")
        logger.success(f"Query scores saved to {query_score_path}")
        return
        
    #  Evaluate Model
    results = []
    all_query_rows = []
    all_selection_rows = []
    logger.info("Starting evaluation...")
    with torch.no_grad():
        for name, test_loader in tqdm(test_dataloaders.items(), desc="Testing", unit="dataset"):
            if is_adaptive:
                real_clip_cache = None
                fake_clip_cache = None
                if reference_mode in _CLIP_REFERENCE_MODES:
                    real_clip_cache = _open_validated_clip_cache(
                        cfg,
                        "real",
                        cfg.data.test_real_model,
                        "test",
                    )
                    fake_clip_cache = _open_validated_clip_cache(
                        cfg,
                        "fake",
                        name,
                        "test",
                    )
                test_results, query_rows, selection_rows = test_adaptive_dMMD(
                    model,
                    test_loader,
                    reference_pool,
                    reference_mode,
                    cfg.reference_selection,
                    name,
                    checkpoint_path,
                    checkpoint_hash,
                    real_clip_cache=real_clip_cache,
                    fake_clip_cache=fake_clip_cache,
                    regression_model=regression_model,
                    scoring_mode=scoring_mode,
                    scoring_threshold=scoring_threshold,
                    fixed_random_groups=fixed_random_groups,
                    reference_groups_hash=reference_groups_hash,
                )
                all_query_rows.extend(query_rows)
                all_selection_rows.extend(selection_rows)
                real_count = sum(row["query_label"] == 0 for row in query_rows)
                fake_count = sum(row["query_label"] == 1 for row in query_rows)
                logger.info(
                    f"Dataset: {name} | evaluated real={real_count}, fake={fake_count}"
                )
            else:
                legacy_result = test_dMMD(
                    model,
                    test_loader,
                    feature_ref,
                    ref_data,
                    regression_model,
                    return_query_rows=record_original_scores,
                    generator_name=name,
                    checkpoint_path=checkpoint_path,
                    checkpoint_hash=checkpoint_hash,
                    scoring_mode=scoring_mode,
                    scoring_threshold=scoring_threshold,
                )
                if record_original_scores:
                    test_results, query_rows = legacy_result
                    all_query_rows.extend(query_rows)
                    real_count = sum(row["query_label"] == 0 for row in query_rows)
                    fake_count = sum(row["query_label"] == 1 for row in query_rows)
                    logger.info(
                        f"Dataset: {name} | recorded original scores "
                        f"real={real_count}, fake={fake_count}"
                    )
                else:
                    test_results = legacy_result
            results.append([name, 
                            test_results["recall"], 
                            test_results["accuracy"], 
                            test_results["f1"], 
                            test_results["auroc"],
                            test_results["precision"], 
                            ])
            logger.info(
                f"Dataset: {name} | Recall: {test_results['recall']:.4f} | F1: {test_results['f1']:.4f} | "
                f"Accuracy: {test_results['accuracy']:.4f} | Precision: {test_results['precision']:.4f} | "
                f"AUROC: {test_results['auroc']:.4f}"
            )
    # Save results to CSV
    headers = ["Dataset", "Recall", "Accuracy", "F1", "AUROC", "Precision"]
    # Calculate mean of all metrics
    mean_metrics = ["Avg."]
    ref_result = [cfg.data.ref_load_len]
    for i in range(1, len(headers)):
        mean_metrics.append(sum(result[i] for result in results) / len(results))
        ref_result.append(sum(result[i] for result in results) / len(results))
    results.append(mean_metrics)
    logger.info("\n" + tabulate(results, headers=headers, tablefmt="grid"))
    
    csv_path = os.path.join(cfg.log_path, cfg.save_csv_file)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    # Save results to CSV with four decimal places
    df = pd.DataFrame(results, columns=headers)
    df = df.applymap(lambda x: f"{100*x:.2f}" if isinstance(x, float) else x)
    df = df.transpose()  # Transpose the table
    df.to_csv(csv_path, index=True, header=False)
    logger.success(f"Test results saved to {csv_path}")

    if is_adaptive or record_original_scores:
        query_score_path = os.path.join(
            cfg.log_path,
            cfg.reference_selection.query_score_output_file,
        )
        pd.DataFrame(all_query_rows).to_csv(query_score_path, index=False)
        logger.success(f"Query scores saved to {query_score_path}")
    if reference_mode == _FIXED_RANDOM_AVERAGE_MODE:
        _save_fixed_random_outputs(
            cfg,
            fixed_random_groups,
            reference_groups_hash,
            all_selection_rows,
        )
    elif is_adaptive:
        selection_path = os.path.join(
            cfg.log_path,
            cfg.reference_selection.selection_output_file,
        )
        pd.DataFrame(all_selection_rows).to_csv(selection_path, index=False)
        logger.success(f"Reference selections saved to {selection_path}")

@torch.no_grad()
def test_dMMD(
        model,
        test_dataloader,
        feature_ref,
        ref_data,
        regression_model=None,
        *,
        return_query_rows=False,
        generator_name=None,
        checkpoint_path=None,
        checkpoint_hash=None,
        scoring_mode="mmd",
        scoring_threshold=1.0):
    model.eval()
    is_smooth = model.is_smooth
    sigma = model.sigma
    sigma0_u = model.sigma0_u
    ep = model.ep
    net = model.net    
    
    fake_dataloader = test_dataloader["fake"]
    real_dataloader = test_dataloader["real"]
    dt_clean = []
    dt_adv = []
    real_mean_krr = []
    real_mean_krq = []
    real_kqq = []
    fake_mean_krr = []
    fake_mean_krq = []
    fake_kqq = []
    real_ids = []
    fake_ids = []
    need_components = return_query_rows or scoring_mode == "krq_only"
    device = next(model.parameters()).device
    with torch.no_grad():
        for idx, (real_data, fake_data) in tqdm(enumerate(zip(real_dataloader, fake_dataloader)), total=len(real_dataloader), desc="Evaluating", leave=False):
            x_real = real_data[0].float().to(device)
            x_fake = fake_data[0].float().to(device)
            if return_query_rows:
                if len(real_data) < 3 or len(fake_data) < 3:
                    raise ValueError(
                        "return_query_rows=True requires ID-bearing real and fake batches"
                    )
                batch_real_ids = [str(video_id) for video_id in real_data[2]]
                batch_fake_ids = [str(video_id) for video_id in fake_data[2]]
                if len(batch_real_ids) != x_real.shape[0]:
                    raise RuntimeError("real video IDs and NSG features are misaligned")
                if len(batch_fake_ids) != x_fake.shape[0]:
                    raise RuntimeError("fake video IDs and NSG features are misaligned")
                real_ids.extend(batch_real_ids)
                fake_ids.extend(batch_fake_ids)
            
            _,feature_cln = net(x_real,out_feature=True)
            _,feature_adv = net(x_fake,out_feature=True)
            real_result = MMD_batch2(
                torch.cat([feature_ref,feature_cln],dim=0),
                feature_ref.shape[0],
                torch.cat([ref_data,x_real],dim=0).view(
                    ref_data.shape[0]+x_real.shape[0],-1),
                sigma,
                sigma0_u,
                ep,
                is_smooth=is_smooth,
                return_components=need_components,
            )
            fake_result = MMD_batch2(
                torch.cat([feature_ref,feature_adv],dim=0),
                feature_ref.shape[0],
                torch.cat([ref_data,x_fake],dim=0).view(
                    ref_data.shape[0]+x_fake.shape[0],-1),
                sigma,
                sigma0_u,
                ep,
                is_smooth=is_smooth,
                return_components=need_components,
            )
            if need_components:
                clean_scores, clean_krr, clean_krq, clean_kqq = real_result
                adv_scores, adv_krr, adv_krq, adv_kqq = fake_result
                real_mean_krr.append(clean_krr.cpu())
                real_mean_krq.append(clean_krq.cpu())
                real_kqq.append(clean_kqq.cpu())
                fake_mean_krr.append(adv_krr.cpu())
                fake_mean_krq.append(adv_krq.cpu())
                fake_kqq.append(adv_kqq.cpu())
            else:
                clean_scores = real_result
                adv_scores = fake_result
            dt_clean.append(clean_scores.cpu())
            dt_adv.append(adv_scores.cpu())

        dt_clean = torch.cat(dt_clean)
        dt_adv = torch.cat(dt_adv)
        if need_components:
            real_mean_krr = torch.cat(real_mean_krr)
            real_mean_krq = torch.cat(real_mean_krq)
            real_kqq = torch.cat(real_kqq)
            fake_mean_krr = torch.cat(fake_mean_krr)
            fake_mean_krq = torch.cat(fake_mean_krq)
            fake_kqq = torch.cat(fake_kqq)
        clean_decision_scores = _build_decision_scores(
            dt_clean,
            real_mean_krq if need_components else None,
            scoring_mode,
        )
        fake_decision_scores = _build_decision_scores(
            dt_adv,
            fake_mean_krq if need_components else None,
            scoring_mode,
        )
        raw_predict = torch.cat(
            [clean_decision_scores, fake_decision_scores],
            dim=0,
        )
        if regression_model is None:
            predict = (raw_predict > scoring_threshold).int()
        else:
            predict = regression_model.predict(raw_predict.reshape(-1,1).cpu())
        labels = torch.cat([torch.zeros(len(dt_clean)), torch.ones(len(dt_adv))], dim=0)
        try:
            auroc = roc_auc_score(labels.cpu(), raw_predict.cpu())
            precision = precision_score(labels, predict)
            recall = recall_score(labels, predict)
            f1 = f1_score(labels, predict)
            acc = accuracy_score(labels, predict)
            # auroc, info = plot_mi(dt_clean, dt_adv, plot=False)
        except ValueError as e:
            logger.error(f"DeepMMD testing failed due to {e}. Exiting the program.")
        
    metrics = {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": acc,
        "auroc": auroc,
    }
    if not return_query_rows:
        return metrics

    if generator_name is None:
        raise ValueError("generator_name is required when return_query_rows=True")
    if len(real_ids) != len(dt_clean) or len(fake_ids) != len(dt_adv):
        raise RuntimeError("recorded video IDs and original MMD scores are misaligned")

    predictions = torch.as_tensor(predict).reshape(-1).cpu()
    query_rows = []
    for (
            query_label,
            query_ids,
            query_mmd_scores,
            query_decision_scores,
            query_mean_krr,
            query_mean_krq,
            query_kqq,
            query_predictions,
    ) in (
            (
                0,
                real_ids,
                dt_clean,
                clean_decision_scores,
                real_mean_krr,
                real_mean_krq,
                real_kqq,
                predictions[:len(dt_clean)],
            ),
            (
                1,
                fake_ids,
                dt_adv,
                fake_decision_scores,
                fake_mean_krr,
                fake_mean_krq,
                fake_kqq,
                predictions[len(dt_clean):],
            )):
        for query_id, mmd_score, decision_score, mean_krr, mean_krq, kqq, prediction in zip(
                query_ids,
                query_mmd_scores,
                query_decision_scores,
                query_mean_krr,
                query_mean_krq,
                query_kqq,
                query_predictions):
            query_rows.append({
                "generator": generator_name,
                "query_id": query_id,
                "query_label": query_label,
                "mmd_score": float(mmd_score),
                "decision_score": float(decision_score),
                "score_mode": scoring_mode,
                "mean_krr": float(mean_krr),
                "mean_krq": float(mean_krq),
                "kqq": float(kqq),
                "prediction": int(prediction),
                "threshold": float(scoring_threshold),
                "reference_mode": "original",
                "top_n": int(feature_ref.shape[0]),
                "random_seed": None,
                "candidate_pool_size": int(feature_ref.shape[0]),
                "checkpoint_path": checkpoint_path,
                "checkpoint_hash": checkpoint_hash,
            })
    return metrics, query_rows


@torch.no_grad()
def test_adaptive_dMMD(
        model,
        test_dataloader,
        reference_pool,
        selection_mode,
        selection_cfg,
        generator_name,
        checkpoint_path,
        checkpoint_hash,
        real_clip_cache=None,
        fake_clip_cache=None,
        regression_model=None,
        scoring_mode="mmd",
        scoring_threshold=1.0,
        fixed_random_groups=None,
        reference_groups_hash=None):
    """Evaluate real and fake queries with one adaptive reference policy."""

    model.eval()
    real_scores, real_query_rows, real_selection_rows = _score_adaptive_query_loader(
        model,
        test_dataloader["real"],
        reference_pool,
        selection_mode,
        selection_cfg,
        query_label=0,
        generator_name=generator_name,
        checkpoint_path=checkpoint_path,
        checkpoint_hash=checkpoint_hash,
        clip_cache=real_clip_cache,
        fixed_random_groups=fixed_random_groups,
        reference_groups_hash=reference_groups_hash,
        scoring_mode=scoring_mode,
        scoring_threshold=scoring_threshold,
    )
    fake_scores, fake_query_rows, fake_selection_rows = _score_adaptive_query_loader(
        model,
        test_dataloader["fake"],
        reference_pool,
        selection_mode,
        selection_cfg,
        query_label=1,
        generator_name=generator_name,
        checkpoint_path=checkpoint_path,
        checkpoint_hash=checkpoint_hash,
        clip_cache=fake_clip_cache,
        fixed_random_groups=fixed_random_groups,
        reference_groups_hash=reference_groups_hash,
        scoring_mode=scoring_mode,
        scoring_threshold=scoring_threshold,
    )
    metrics = _classification_metrics(
        real_scores,
        fake_scores,
        regression_model,
        threshold=scoring_threshold,
    )
    return (
        metrics,
        real_query_rows + fake_query_rows,
        real_selection_rows + fake_selection_rows,
    )

if __name__ == "__main__":
    main()
