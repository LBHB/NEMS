# Smoke Validation Gates

## Default Gate
1. `overall_status` must be `passed`.
2. Backend `test_correlation` must be >= `0.05`.

## Recommended Runtime Settings
1. Use `--max-timebins 3000` for fast smoke runs.
2. Use `--max-timebins 6000` when fit stability is noisy.

## During Incremental Backend Rollout
1. Use `--allow-missing-backends` only when the requested backend is intentionally not implemented yet.
2. Treat `skipped` as blocked, not passed, in rehaul tracking docs.
