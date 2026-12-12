# v6 Table 1 evaluation adapter

This directory evaluates the portable `v6` inference packages on the existing
GenVideo test split without changing NSG-VD source code or checkpoint format.

The public entry point is `evaluate.py`. Its unchanged scoring implementations
are organized under `evaluation/fixed.py` and `evaluation/clip_topn.py`, in the
same main-entry/internal-module style used by NSG-VD.

Shared protocol:

- positive class: generated/fake video;
- nine generators: MSR-VTT `test_ids.txt` positions 201–700 and the first 500
  valid fake NSG caches;
- Sora: first 56 valid real MSR-VTT and all 51 valid fake NSG caches, matching
  the repository's original Table 1 loader;
- Recall/Accuracy/F1: primary v6 decision `p_block <= 0.20`;
- AUROC: continuous `D_obs`, never the p-value or binary prediction;
- supplementary table: `p_block <= 0.05`.

Reference choices:

- `--reference-source dataset` (default): select a fixed 100-video reference
  set from `Data/GenVideo` with `--reference-model`, `--reference-split` and
  `--reference-start-index`. With no overrides this is the first 100 valid
  MSR-VTT validation videos, matching NSG-VD's default original mode;
- `--reference-source msrvtt-val100`: explicit alias for the first 100 valid videos from
  `split/real/MSR-VTT/val_ids.txt`, matching the original NSG-VD reference
  split.

Fixed-reference evaluation always reads NSG features from `Data/GenVideo` and
does not use a package-local `references.json`. This changes only the reference
tensors; the portable v6 model and its exact block-permutation scoring remain
unchanged.

Sample intervals follow NSG-VD's loader order exactly: filter split entries to
`.mp4`, apply `start_index: start_index + count`, and only then discard videos
without exactly eight cached frames or an NSG feature file. Invalid videos are
not replaced with later IDs outside the requested interval, so an effective
query count may be smaller than the requested count.

Real-query choices are configured independently with `--real-model`,
`--real-split`, `--real-start-index` and `--real-count`. The defaults remain
MSR-VTT test positions 201–700. The current exact permutation implementation
requires `--reference-count 100`; other reference sizes are rejected instead
of silently changing the test statistic.

Run after switching to a GPU instance:

```bash
conda activate nsg-vd
cd /root/autodl-tmp/v6_evaluation

python evaluate.py \
  --reference-mode original \
  --package /root/autodl-tmp/v6 \
  --output /root/autodl-tmp/v6_evaluation/result/fixed-val100/v6/testMSRVTT-refMSRVTT \
  --device cuda:0 \
  --verify-files \
  2>&1 | tee /root/autodl-tmp/v6_evaluation/v6.log

python evaluate.py \
  --reference-mode original \
  --package /root/autodl-tmp/v6_J2w0p1 \
  --output /root/autodl-tmp/v6_evaluation/result/fixed-val100/v6_J2w0p1/testMSRVTT-refMSRVTT \
  --device cuda:0 \
  --verify-files \
  2>&1 | tee /root/autodl-tmp/v6_evaluation/v6_J2w0p1.log
```

The omitted reference arguments above use the default MSR-VTT val100 group.
Passing `--reference-source msrvtt-val100` selects the same group explicitly.

Generic example: Kinetics-400 val100 references with Kinetics-400 test
positions 201–700 as the real queries:

```bash
python evaluate.py \
  --reference-mode original \
  --package /root/autodl-tmp/v6 \
  --output /root/autodl-tmp/v6_evaluation/result/fixed-val100/v6/testK400-refK400 \
  --reference-source dataset \
  --reference-model Kinetics-400 \
  --reference-split val \
  --reference-start-index 0 \
  --reference-count 100 \
  --real-model Kinetics-400 \
  --real-split test \
  --real-start-index 200 \
  --real-count 500 \
  --device cuda:0 \
  --verify-files
```

Each query batch is appended to `score_cache/`, so rerunning the same command
continues from completed videos after an interruption.

Outputs per model:

- `table1_p020.csv`: primary Table 1 table;
- `table1_p005.csv`: strict-threshold supplementary table;
- `per_generator_metrics.csv`: counts and unrounded metrics;
- `query_scores.csv`: per-video score, p-value and predictions;
- `run_metadata.json`: checkpoint and protocol audit information.

## Per-query CLIP Top-100

`evaluate.py --reference-mode clip_topn` selects the adaptive-reference
backend through the same public entry point used by fixed-reference
evaluation. It preserves the fixed-reference evaluator and v6 model code. For
each query it reproduces NSG-VD's CLIP ranking exactly: L2-normalized video
embeddings, cosine similarity, self-ID exclusion, and deterministic ordering
by descending similarity, normalized ID, then candidate index.

The defaults use a 1,000-video validation candidate pool and select 100
references per query. The v6 candidate/candidate block-kernel matrix is cached
by checkpoint hash and ordered candidate pool under `clip_topn_kernel_cache/`.
`top_n` is intentionally fixed at 100 so the original 101-role permutation
test and p-value grid are unchanged.

Example: MSR-VTT test queries with MSR-VTT val1000 candidates:

```bash
conda activate nsg-vd
cd /root/autodl-tmp/v6_evaluation

python evaluate.py \
  --reference-mode clip_topn \
  --package /root/autodl-tmp/v6 \
  --output /root/autodl-tmp/v6_evaluation/result/clip-top100/v6/testMSRVTT-refMSRVTT \
  --candidate-model MSR-VTT \
  --candidate-split val \
  --candidate-start-index 0 \
  --candidate-pool-size 1000 \
  --top-n 100 \
  --real-model MSR-VTT \
  --real-split test \
  --real-start-index 200 \
  --real-count 500 \
  --device cuda:0 \
  --query-batch 2 \
  --verify-files
```

Additional outputs include `reference_selection.csv` with every selected
reference ID/rank/similarity and CLIP similarity summaries in
`query_scores.csv`. Use `--plan-only` without a GPU to audit data selection and
CLIP-cache coverage before starting an experiment.

Completed formal experiments are consolidated under `result/`. See
`result/README.md` for the directory convention and the distinction between
bundled fixed references, dataset-val fixed references, and CLIP Top-100.

## Regression tests

Run the unified fixed-reference, CLIP-selection, adaptive-score and entry-point
tests from the project root:

```bash
python -m unittest -v tests.test_evaluate
```

Automatic discovery is also supported:

```bash
python -m unittest discover -s tests -v
```
