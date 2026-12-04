"""Orchestration helpers for query-adaptive reference evaluation."""

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import torch

from utils.adaptive_mmd import (
    composite_kernel_matrix,
    fast_adaptive_mmd_components,
)
from utils.reference_selection import (
    FixedRandomReferenceGroup,
    ReferenceSelection,
    normalize_video_id,
    select_clip_bottomn,
    select_clip_topn,
    select_deep_feature_topn,
    select_fixed_topn,
    select_nsg_pooled_topn,
    select_nsg_statistics_topn,
    select_random_topn,
    validate_reference_selection_mode,
)


SUPPORTED_NSG_STATISTICS = (
    "mean",
    "std",
    "mean_abs",
    "rms",
    "max_abs",
)


def normalize_nsg_statistics(statistics: Sequence[str]) -> Tuple[str, ...]:
    """Validate and normalize an ordered NSG-statistics specification."""

    if isinstance(statistics, (str, bytes)):
        raise ValueError("nsg_statistics must be a non-empty sequence of names")
    try:
        statistics = tuple(statistics)
    except TypeError as error:
        raise ValueError(
            "nsg_statistics must be a non-empty sequence of names"
        ) from error
    if not statistics:
        raise ValueError("nsg_statistics must be a non-empty sequence of names")
    if any(not isinstance(statistic, str) for statistic in statistics):
        raise ValueError("every nsg_statistics entry must be a string")
    normalized = tuple(statistic.strip().lower() for statistic in statistics)
    unsupported = tuple(
        statistic
        for statistic in normalized
        if statistic not in SUPPORTED_NSG_STATISTICS
    )
    if unsupported:
        raise ValueError(
            "unsupported nsg_statistics entries: "
            f"{unsupported}; supported: {SUPPORTED_NSG_STATISTICS}"
        )
    if len(set(normalized)) != len(normalized):
        raise ValueError("nsg_statistics entries must be unique")
    return normalized


def build_normalized_nsg_statistical_descriptors(
    raw_features: torch.Tensor,
    statistics: Sequence[str] = SUPPORTED_NSG_STATISTICS,
) -> torch.Tensor:
    """Return normalized per-video vectors of per-frame/channel statistics."""

    if not isinstance(raw_features, torch.Tensor):
        raise TypeError("raw_features must be a torch.Tensor")
    if raw_features.ndim not in {4, 5}:
        raise ValueError(
            "NSG statistics require raw features with shape "
            "[videos, frames, height, width] or "
            "[videos, frames, channels, height, width]"
        )
    if not raw_features.is_floating_point():
        raise TypeError("raw_features must use a floating-point dtype")
    if raw_features.shape[0] == 0:
        raise ValueError("raw_features must contain at least one video")
    statistics = normalize_nsg_statistics(statistics)
    features = raw_features.unsqueeze(2) if raw_features.ndim == 4 else raw_features
    spatial_dims = (-2, -1)
    statistic_values = {
        "mean": lambda: features.mean(dim=spatial_dims),
        "std": lambda: features.std(dim=spatial_dims, unbiased=False),
        "mean_abs": lambda: features.abs().mean(dim=spatial_dims),
        "rms": lambda: features.square().mean(dim=spatial_dims).sqrt(),
        "max_abs": lambda: features.abs().amax(dim=spatial_dims),
    }
    descriptors = torch.stack(
        [statistic_values[statistic]() for statistic in statistics],
        dim=-1,
    ).flatten(1)
    descriptor_norms = torch.linalg.vector_norm(descriptors, dim=1)
    near_zero = descriptor_norms <= torch.finfo(descriptors.dtype).eps
    if torch.any(near_zero):
        raise ValueError(
            "NSG statistical descriptors contain zero vectors: "
            f"count={int(near_zero.sum().item())}"
        )
    return torch.nn.functional.normalize(descriptors, p=2, dim=1)


def build_normalized_pooled_nsg_descriptors(
    raw_features: torch.Tensor,
    pool_size: int,
    channel_reduction: str = "mean",
) -> torch.Tensor:
    """Return L2-normalized per-video descriptors from raw NSG tensors.

    Cached NSG tensors are either ``[videos, frames, height, width]`` or
    ``[videos, frames, channels, height, width]``.  Multi-channel maps are
    either averaged within each frame (``channel_reduction="mean"``) or kept
    separate (``channel_reduction="none"``).  Each resulting map is then
    adaptively average-pooled, flattened, and L2-normalized for cosine
    retrieval.  The original raw tensor remains untouched for the downstream
    composite-kernel calculation.
    """

    if not isinstance(raw_features, torch.Tensor):
        raise TypeError("raw_features must be a torch.Tensor")
    if raw_features.ndim not in {4, 5}:
        raise ValueError(
            "pooled NSG matching requires raw features with shape "
            "[videos, frames, height, width] or "
            "[videos, frames, channels, height, width]"
        )
    if not raw_features.is_floating_point():
        raise TypeError("raw_features must use a floating-point dtype")
    if raw_features.shape[0] == 0:
        raise ValueError("raw_features must contain at least one video")
    if isinstance(pool_size, bool) or not isinstance(pool_size, int) or pool_size <= 0:
        raise ValueError("nsg_pool_size must be a positive integer")
    if not isinstance(channel_reduction, str):
        raise TypeError("nsg_channel_reduction must be a string")
    channel_reduction = channel_reduction.strip().lower()
    if channel_reduction not in {"mean", "none"}:
        raise ValueError("nsg_channel_reduction must be one of: mean, none")

    if raw_features.ndim == 5 and channel_reduction == "mean":
        frame_maps = raw_features.mean(dim=2)
    elif raw_features.ndim == 5:
        frame_maps = raw_features.flatten(1, 2)
    else:
        frame_maps = raw_features
    pooled = torch.nn.functional.adaptive_avg_pool2d(
        frame_maps,
        output_size=(pool_size, pool_size),
    )
    descriptors = pooled.flatten(1)
    descriptor_norms = torch.linalg.vector_norm(descriptors, dim=1)
    near_zero = descriptor_norms <= torch.finfo(descriptors.dtype).eps
    if torch.any(near_zero):
        raise ValueError(
            "pooled NSG descriptors contain zero vectors: "
            f"count={int(near_zero.sum().item())}"
        )
    return torch.nn.functional.normalize(descriptors, p=2, dim=1)


@dataclass(frozen=True)
class AdaptiveReferencePool:
    """Aligned candidate IDs, NSG tensors, deep features, and kernel matrix."""

    video_ids: Tuple[str, ...]
    raw_features: torch.Tensor
    deep_features: torch.Tensor
    kernel_matrix: torch.Tensor
    clip_embeddings: Optional[torch.Tensor] = None
    normalized_deep_features: Optional[torch.Tensor] = None
    normalized_pooled_nsg_features: Optional[torch.Tensor] = None
    nsg_pool_size: Optional[int] = None
    nsg_channel_reduction: str = "mean"
    normalized_nsg_statistical_features: Optional[torch.Tensor] = None
    nsg_statistics: Tuple[str, ...] = ()

    def __post_init__(self):
        candidate_count = len(self.video_ids)
        if candidate_count == 0:
            raise ValueError("reference pool must contain at least one candidate")
        if len(set(self.video_ids)) != candidate_count:
            raise ValueError("reference pool video IDs must be unique")
        if self.raw_features.shape[0] != candidate_count:
            raise ValueError("raw feature count does not match reference IDs")
        if self.deep_features.ndim != 2 or self.deep_features.shape[0] != candidate_count:
            raise ValueError("deep feature count does not match reference IDs")
        if tuple(self.kernel_matrix.shape) != (candidate_count, candidate_count):
            raise ValueError("kernel matrix shape does not match reference IDs")
        if self.normalized_deep_features is not None:
            if tuple(self.normalized_deep_features.shape) != tuple(
                    self.deep_features.shape):
                raise ValueError(
                    "normalized deep feature shape does not match deep features"
                )
            if self.normalized_deep_features.device != self.deep_features.device:
                raise ValueError(
                    "normalized deep features and deep features must share a device"
                )
            if self.normalized_deep_features.dtype != self.deep_features.dtype:
                raise ValueError(
                    "normalized deep features and deep features must share a dtype"
                )
            normalized_deep_norms = torch.linalg.vector_norm(
                self.normalized_deep_features,
                dim=1,
            )
            if not torch.allclose(
                    normalized_deep_norms,
                    torch.ones_like(normalized_deep_norms),
                    atol=1e-4,
                    rtol=1e-4):
                raise ValueError("normalized deep features must be L2-normalized")
        if (self.normalized_pooled_nsg_features is None) != (self.nsg_pool_size is None):
            raise ValueError(
                "normalized pooled NSG features and nsg_pool_size must be provided together"
            )
        if self.normalized_pooled_nsg_features is not None:
            if self.raw_features.ndim not in {4, 5}:
                raise ValueError(
                    "pooled NSG features require raw features with four or five dimensions"
                )
            if (
                isinstance(self.nsg_pool_size, bool)
                or not isinstance(self.nsg_pool_size, int)
                or self.nsg_pool_size <= 0
            ):
                raise ValueError("nsg_pool_size must be a positive integer")
            if self.nsg_channel_reduction not in {"mean", "none"}:
                raise ValueError(
                    "nsg_channel_reduction must be one of: mean, none"
                )
            channel_multiplier = (
                self.raw_features.shape[2]
                if self.raw_features.ndim == 5
                and self.nsg_channel_reduction == "none"
                else 1
            )
            expected_shape = (
                candidate_count,
                self.raw_features.shape[1]
                * channel_multiplier
                * self.nsg_pool_size
                * self.nsg_pool_size,
            )
            if tuple(self.normalized_pooled_nsg_features.shape) != expected_shape:
                raise ValueError(
                    "normalized pooled NSG feature shape does not match raw features "
                    "and nsg_pool_size"
                )
            if self.normalized_pooled_nsg_features.device != self.raw_features.device:
                raise ValueError(
                    "normalized pooled NSG features and raw features must share a device"
                )
            if self.normalized_pooled_nsg_features.dtype != self.raw_features.dtype:
                raise ValueError(
                    "normalized pooled NSG features and raw features must share a dtype"
                )
            pooled_nsg_norms = torch.linalg.vector_norm(
                self.normalized_pooled_nsg_features,
                dim=1,
            )
            if not torch.allclose(
                pooled_nsg_norms,
                torch.ones_like(pooled_nsg_norms),
                atol=1e-4,
                rtol=1e-4,
            ):
                raise ValueError("normalized pooled NSG features must be L2-normalized")
        if (self.normalized_nsg_statistical_features is None) != (
            len(self.nsg_statistics) == 0
        ):
            raise ValueError(
                "normalized NSG statistical features and nsg_statistics "
                "must be provided together"
            )
        if self.normalized_nsg_statistical_features is not None:
            statistics = normalize_nsg_statistics(self.nsg_statistics)
            channel_count = self.raw_features.shape[2] if self.raw_features.ndim == 5 else 1
            expected_shape = (
                candidate_count,
                self.raw_features.shape[1] * channel_count * len(statistics),
            )
            if tuple(self.normalized_nsg_statistical_features.shape) != expected_shape:
                raise ValueError(
                    "normalized NSG statistical feature shape does not match "
                    "raw features and nsg_statistics"
                )
            if self.normalized_nsg_statistical_features.device != self.raw_features.device:
                raise ValueError(
                    "normalized NSG statistical features and raw features "
                    "must share a device"
                )
            if self.normalized_nsg_statistical_features.dtype != self.raw_features.dtype:
                raise ValueError(
                    "normalized NSG statistical features and raw features "
                    "must share a dtype"
                )
            statistical_norms = torch.linalg.vector_norm(
                self.normalized_nsg_statistical_features,
                dim=1,
            )
            if not torch.allclose(
                statistical_norms,
                torch.ones_like(statistical_norms),
                atol=1e-4,
                rtol=1e-4,
            ):
                raise ValueError(
                    "normalized NSG statistical features must be L2-normalized"
                )
        if self.clip_embeddings is not None:
            if self.clip_embeddings.ndim != 2:
                raise ValueError("CLIP embeddings must be two-dimensional")
            if self.clip_embeddings.shape[0] != candidate_count:
                raise ValueError("CLIP embedding count does not match reference IDs")


@dataclass(frozen=True)
class CompactFixedRandomReferencePool:
    """Full candidate IDs with compact features for fixed random groups only.

    ``video_ids`` and ``candidate_to_compact`` preserve the exact candidate
    indexing used to generate and audit the random groups.  Raw/deep tensors
    contain only the union of references used by those groups, avoiding the
    full candidate-pool GPU allocation.  Reference/reference kernel means are
    precomputed once per group because fixed_random_average never needs the
    complete candidate/candidate kernel matrix.
    """

    video_ids: Tuple[str, ...]
    raw_features: torch.Tensor
    deep_features: torch.Tensor
    candidate_to_compact: Tuple[int, ...]
    group_numbers: Tuple[int, ...]
    group_mean_krr: torch.Tensor

    def __post_init__(self):
        candidate_count = len(self.video_ids)
        if candidate_count == 0:
            raise ValueError("reference pool must contain at least one candidate")
        if len(set(self.video_ids)) != candidate_count:
            raise ValueError("reference pool video IDs must be unique")
        if len(self.candidate_to_compact) != candidate_count:
            raise ValueError("candidate-to-compact mapping does not match reference IDs")

        compact_count = self.raw_features.shape[0]
        if compact_count == 0:
            raise ValueError("compact reference pool must contain at least one feature")
        if self.deep_features.ndim != 2 or self.deep_features.shape[0] != compact_count:
            raise ValueError("compact raw/deep feature counts do not match")
        if self.raw_features.device != self.deep_features.device:
            raise ValueError("compact raw/deep features must be on the same device")
        if self.raw_features.dtype != self.deep_features.dtype:
            raise ValueError("compact raw/deep features must use the same dtype")

        compact_indices = [index for index in self.candidate_to_compact if index >= 0]
        if sorted(compact_indices) != list(range(compact_count)):
            raise ValueError(
                "candidate-to-compact mapping must cover every compact feature exactly once"
            )
        if len(set(self.group_numbers)) != len(self.group_numbers):
            raise ValueError("fixed random group numbers must be unique")
        if tuple(self.group_mean_krr.shape) != (len(self.group_numbers),):
            raise ValueError("group KRR means do not match fixed random groups")
        if self.group_mean_krr.device != self.deep_features.device:
            raise ValueError("group KRR means and compact features must share a device")
        if self.group_mean_krr.dtype != self.deep_features.dtype:
            raise ValueError("group KRR means and compact features must share a dtype")
        if not torch.isfinite(self.group_mean_krr).all().item():
            raise ValueError("group KRR means contain NaN or infinity")


@dataclass(frozen=True)
class AdaptiveBatchResult:
    scores: torch.Tensor
    mean_krr: torch.Tensor
    mean_krq: torch.Tensor
    kqq: torch.Tensor
    selections: Tuple[Tuple[ReferenceSelection, ...], ...]


@dataclass(frozen=True)
class FixedRandomAverageBatchResult:
    """Averaged components and per-group details for shared random groups."""

    scores: torch.Tensor
    mean_krr: torch.Tensor
    mean_krq: torch.Tensor
    kqq: torch.Tensor
    mmd_score_std: torch.Tensor
    mmd_score_min: torch.Tensor
    mmd_score_max: torch.Tensor
    group_scores: torch.Tensor
    group_mean_krr: torch.Tensor
    group_mean_krq: torch.Tensor
    group_kqq: torch.Tensor


@torch.no_grad()
def select_and_score_adaptive_batch(
    reference_pool: AdaptiveReferencePool,
    query_ids: Sequence[str],
    query_raw_features: torch.Tensor,
    query_deep_features: torch.Tensor,
    mode: str,
    top_n: int,
    random_seed: int,
    sigma,
    sigma0,
    epsilon,
    is_smooth: bool,
    query_clip_embeddings: Optional[torch.Tensor] = None,
) -> AdaptiveBatchResult:
    """Select one reference set per query and compute its exact MMD score."""

    mode = validate_reference_selection_mode(mode)
    if mode == "original":
        raise ValueError(
            "adaptive batch scoring supports fixed_topn, random_topn, "
            "clip_topn, clip_bottomn, deep_feature_topn, nsg_pooled_topn, "
            "or nsg_statistics_topn"
        )
    if len(query_ids) != query_raw_features.shape[0]:
        raise ValueError("query ID count does not match raw query features")
    if len(query_ids) != query_deep_features.shape[0]:
        raise ValueError("query ID count does not match deep query features")

    if mode in {"clip_topn", "clip_bottomn"}:
        if reference_pool.clip_embeddings is None:
            raise ValueError(f"{mode} requires candidate CLIP embeddings")
        if query_clip_embeddings is None:
            raise ValueError(f"{mode} requires query CLIP embeddings")
        if query_clip_embeddings.ndim != 2:
            raise ValueError("query CLIP embeddings must be two-dimensional")
        if query_clip_embeddings.shape[0] != len(query_ids):
            raise ValueError("query CLIP embedding count does not match query IDs")

    normalized_query_deep = None
    if mode == "deep_feature_topn":
        if reference_pool.normalized_deep_features is None:
            raise ValueError(
                "deep_feature_topn requires normalized candidate deep features"
            )
        query_deep_norms = torch.linalg.vector_norm(query_deep_features, dim=1)
        if torch.any(query_deep_norms <= torch.finfo(query_deep_features.dtype).eps):
            raise ValueError(
                "deep_feature_topn requires non-zero query deep features"
            )
        normalized_query_deep = torch.nn.functional.normalize(
            query_deep_features,
            p=2,
            dim=1,
        )

    normalized_query_nsg = None
    if mode == "nsg_pooled_topn":
        if reference_pool.normalized_pooled_nsg_features is None:
            raise ValueError(
                "nsg_pooled_topn requires normalized candidate pooled NSG features"
            )
        normalized_query_nsg = build_normalized_pooled_nsg_descriptors(
            query_raw_features,
            reference_pool.nsg_pool_size,
            reference_pool.nsg_channel_reduction,
        )

    normalized_query_nsg_statistics = None
    if mode == "nsg_statistics_topn":
        if reference_pool.normalized_nsg_statistical_features is None:
            raise ValueError(
                "nsg_statistics_topn requires normalized candidate NSG "
                "statistical features"
            )
        normalized_query_nsg_statistics = (
            build_normalized_nsg_statistical_descriptors(
                query_raw_features,
                reference_pool.nsg_statistics,
            )
        )

    batch_selections = []
    for query_index, query_id in enumerate(query_ids):
        if mode == "fixed_topn":
            selections = select_fixed_topn(
                reference_pool.video_ids,
                top_n,
            )
        elif mode == "random_topn":
            selections = select_random_topn(
                reference_pool.video_ids,
                query_id,
                top_n,
                random_seed,
            )
        elif mode == "clip_topn":
            selections = select_clip_topn(
                reference_pool.video_ids,
                reference_pool.clip_embeddings,
                query_id,
                query_clip_embeddings[query_index],
                top_n,
            )
        elif mode == "clip_bottomn":
            selections = select_clip_bottomn(
                reference_pool.video_ids,
                reference_pool.clip_embeddings,
                query_id,
                query_clip_embeddings[query_index],
                top_n,
            )
        elif mode == "deep_feature_topn":
            selections = select_deep_feature_topn(
                reference_pool.video_ids,
                reference_pool.normalized_deep_features,
                query_id,
                normalized_query_deep[query_index],
                top_n,
            )
        elif mode == "nsg_pooled_topn":
            selections = select_nsg_pooled_topn(
                reference_pool.video_ids,
                reference_pool.normalized_pooled_nsg_features,
                query_id,
                normalized_query_nsg[query_index],
                top_n,
            )
        elif mode == "nsg_statistics_topn":
            selections = select_nsg_statistics_topn(
                reference_pool.video_ids,
                reference_pool.normalized_nsg_statistical_features,
                query_id,
                normalized_query_nsg_statistics[query_index],
                top_n,
            )
        else:
            raise ValueError(
                f"{mode} is not supported by adaptive per-query selection"
            )
        batch_selections.append(selections)

    selected_indices = torch.tensor(
        [
            [selection.candidate_index for selection in selections]
            for selections in batch_selections
        ],
        dtype=torch.long,
        device=query_deep_features.device,
    )
    mmd = fast_adaptive_mmd_components(
        reference_pool.deep_features,
        reference_pool.raw_features,
        query_deep_features,
        query_raw_features,
        selected_indices,
        reference_pool.kernel_matrix,
        sigma,
        sigma0,
        epsilon,
        is_smooth=is_smooth,
    )
    return AdaptiveBatchResult(
        scores=mmd.scores,
        mean_krr=mmd.mean_krr,
        mean_krq=mmd.mean_krq,
        kqq=mmd.kqq,
        selections=tuple(batch_selections),
    )


@torch.no_grad()
def score_fixed_random_average_batch(
    reference_pool,
    fixed_random_groups: Sequence[FixedRandomReferenceGroup],
    query_ids: Sequence[str],
    query_raw_features: torch.Tensor,
    query_deep_features: torch.Tensor,
    sigma,
    sigma0,
    epsilon,
    is_smooth: bool,
) -> FixedRandomAverageBatchResult:
    """Average exact MMD components over reference groups shared by all queries."""

    if not fixed_random_groups:
        raise ValueError("fixed_random_groups must not be empty")
    if len(query_ids) != query_raw_features.shape[0]:
        raise ValueError("query ID count does not match raw query features")
    if len(query_ids) != query_deep_features.shape[0]:
        raise ValueError("query ID count does not match deep query features")

    candidate_ids = {
        normalize_video_id(video_id) for video_id in reference_pool.video_ids
    }
    overlapping_query_ids = [
        query_id
        for query_id in query_ids
        if normalize_video_id(query_id) in candidate_ids
    ]
    if overlapping_query_ids:
        raise ValueError(
            "fixed_random_average requires disjoint query and reference pools; "
            f"overlapping query IDs: {overlapping_query_ids[:10]}"
        )

    compact_pool = isinstance(reference_pool, CompactFixedRandomReferencePool)
    if compact_pool:
        actual_group_numbers = tuple(group.group_number for group in fixed_random_groups)
        if actual_group_numbers != reference_pool.group_numbers:
            raise ValueError(
                "fixed random groups do not match compact reference-pool KRR means"
            )

    group_scores = []
    group_mean_krr = []
    group_mean_krq = []
    group_kqq = []
    batch_size = len(query_ids)
    for group_index, group in enumerate(fixed_random_groups):
        if not group.selections:
            raise ValueError(
                f"fixed random group {group.group_number} must not be empty"
            )
        for selection in group.selections:
            if not 0 <= selection.candidate_index < len(reference_pool.video_ids):
                raise IndexError(
                    f"group {group.group_number} contains an out-of-range candidate index"
                )
            expected_id = reference_pool.video_ids[selection.candidate_index]
            if selection.reference_id != expected_id:
                raise ValueError(
                    f"group {group.group_number} reference ID and candidate index are misaligned"
                )
        if compact_pool:
            compact_indices = [
                reference_pool.candidate_to_compact[selection.candidate_index]
                for selection in group.selections
            ]
            if any(index < 0 for index in compact_indices):
                raise ValueError(
                    f"group {group.group_number} is missing from compact reference features"
                )
            selected_indices = torch.tensor(
                compact_indices,
                dtype=torch.long,
                device=query_deep_features.device,
            )
            reference_deep = reference_pool.deep_features.index_select(
                0, selected_indices
            )
            reference_raw = reference_pool.raw_features.index_select(
                0, selected_indices
            )
            # Match fast_adaptive_mmd_components exactly: it evaluates one
            # query at a time, producing a [references, 1] kernel matrix.
            # Combining the query batch into one wider matrix changes float32
            # GEMM rounding for these very high-dimensional raw features.
            mean_krq = torch.stack([
                composite_kernel_matrix(
                    reference_deep,
                    query_deep_features[query_index : query_index + 1],
                    reference_raw,
                    query_raw_features[query_index : query_index + 1],
                    sigma,
                    sigma0,
                    epsilon,
                    is_smooth=is_smooth,
                ).mean()
                for query_index in range(batch_size)
            ])
            mean_krr = reference_pool.group_mean_krr[group_index].expand(
                batch_size
            )
            kqq = torch.ones_like(mean_krq)
            scores = mean_krr - 2 * mean_krq + kqq
            group_scores.append(scores)
            group_mean_krr.append(mean_krr)
            group_mean_krq.append(mean_krq)
            group_kqq.append(kqq)
        else:
            selected_indices = torch.tensor(
                [selection.candidate_index for selection in group.selections],
                dtype=torch.long,
                device=query_deep_features.device,
            ).unsqueeze(0).expand(batch_size, -1)
            components = fast_adaptive_mmd_components(
                reference_pool.deep_features,
                reference_pool.raw_features,
                query_deep_features,
                query_raw_features,
                selected_indices,
                reference_pool.kernel_matrix,
                sigma,
                sigma0,
                epsilon,
                is_smooth=is_smooth,
            )
            group_scores.append(components.scores)
            group_mean_krr.append(components.mean_krr)
            group_mean_krq.append(components.mean_krq)
            group_kqq.append(components.kqq)

    group_scores = torch.stack(group_scores)
    group_mean_krr = torch.stack(group_mean_krr)
    group_mean_krq = torch.stack(group_mean_krq)
    group_kqq = torch.stack(group_kqq)
    return FixedRandomAverageBatchResult(
        scores=group_scores.mean(dim=0),
        mean_krr=group_mean_krr.mean(dim=0),
        mean_krq=group_mean_krq.mean(dim=0),
        kqq=group_kqq.mean(dim=0),
        mmd_score_std=group_scores.std(dim=0, unbiased=False),
        mmd_score_min=group_scores.min(dim=0).values,
        mmd_score_max=group_scores.max(dim=0).values,
        group_scores=group_scores,
        group_mean_krr=group_mean_krr,
        group_mean_krq=group_mean_krq,
        group_kqq=group_kqq,
    )
