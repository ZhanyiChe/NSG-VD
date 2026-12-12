# v6 Table 1 result archive

This directory is the single archive for completed formal evaluations of the
portable `v6` and `v6_J2w0p1` weights.

## Layout

```text
result/
├── bundled-fixed100/
│   ├── v6/testMSRVTT-refMSRVTT/
│   └── v6_J2w0p1/testMSRVTT-refMSRVTT/
├── fixed-val100/
│   ├── v6/<test-domain>-<reference-domain>/
│   └── v6_J2w0p1/<test-domain>-<reference-domain>/
├── clip-top100/
│   ├── v6/<test-domain>-<reference-domain>/
│   └── v6_J2w0p1/<test-domain>-<reference-domain>/
└── reports/
```

Reference strategies:

- `bundled-fixed100`: the 100 MSR-VTT references bundled with each portable
  inference package. Real queries that overlap those references are excluded.
- `fixed-val100`: the first 100 valid videos from the selected dataset's
  validation split, shared by every query.
- `clip-top100`: a 1,000-video validation candidate pool followed by
  query-specific CLIP cosine-similarity Top-100 retrieval.

Each formal experiment contains:

- `table1_p020.csv`: primary Table 1 metrics using `p_block <= 0.20`;
- `table1_p005.csv`: supplementary strict-threshold metrics;
- `per_generator_metrics.csv`: unrounded per-generator metrics and counts;
- `query_scores.csv`: per-query `D_obs`, p-value and predictions;
- `run_metadata.json`: checkpoint and protocol provenance;
- `score_cache/`: resumable per-dataset scores.

CLIP experiments additionally contain `reference_selection.csv`; experiments
with captured console output contain `run.log`.

All 18 archived experiments were validated after consolidation: each has
9,107 query rows, finite scores, both Table 1 files and 11 score-cache files.
Each of the eight CLIP runs has 910,700 reference-selection rows.

The reusable CLIP candidate feature/kernel cache remains outside this archive
at `../clip_topn_kernel_cache/`; it is computational cache, not an experiment
result.
