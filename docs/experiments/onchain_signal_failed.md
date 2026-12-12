# On-Chain Accumulation Signal — Failed Experiment

**Date:** 2026-05-13
**Verdict:** (c) No edge — with data-quality caveats
**Author:** apriedkalns

## Hypothesis

A composite z-score of normalized on-chain metrics (active addresses, transaction volume, NVT, hash rate, mempool pressure, fees) would identify BTC accumulation periods with predictive edge over a 14-day forward horizon.

## Methodology

Followed Phase 5.5 calibration template:
- Date-based splits: train 2019-09 → 2022-07, val 2022-07 → 2023-12, test 2023-12 → 2026-05
- Grid search over feature weights and thresholds (108 combinations) on train only
- Frozen params applied to val and test
- Forced-diversity counterfactual across years
- p-value gated against actual forward base rate, not 50%

## Result

| Split | n   | Accuracy | Baseline | Edge     | p vs baseline |
|-------|-----|----------|----------|----------|---------------|
| Train | 27  | 63.0%    | 53.5%    | +9.5pp   | —             |
| Val   | 31  | 77.4%    | 57.1%    | +20.3pp  | —             |
| Test  | 4   | 50.0%    | 54.5%    | -4.5pp   | 0.7524        |

Test set forced-diversity gap: -16.7pp (n=4, not meaningful)

## Why this fails

1. **Test set n=4.** The optimized threshold (±1.0) produced only 4 BUY signals across 2.5 years of test data. Any accuracy figure on n=4 is statistical noise.
2. **Train/val look strong but are suspect.** Val 77.4% accuracy is the in-sample winner of a 108-combination grid search applied to a slice immediately adjacent to train. Expected to inflate.
3. **Data sources degraded silently during the run:**
   - CoinMetrics community API returned 403 Forbidden — lost SOPR, NVTAdj, MVRV, exchange flows
   - `pycoingecko` was not installed — lost `btc_volume_cg` and dependent feature `price_to_volume_divergence_30d`
   - Grid search optimized weights for columns that were actually NaN

## Caveat

This is not a clean (c) — the feature set was unintentionally degraded. A retry with fixed data sources may produce a different result. However, the test-set sparsity (n=4) suggests the threshold logic itself is mis-tuned regardless of features.

## What carries forward

- The honest-baseline gate (p_vs_baseline instead of p_vs_50%) is the right methodology and stays in the calibration script
- The forced-diversity counterfactual remains the right safeguard against era-clustering
- Future on-chain experiments must verify all fetchers return non-empty data before running the grid search
- A pre-flight integrity check was added to `scripts/onchain_calibration.py` to abort early if required columns are missing/mostly-NaN

## Files involved

- `scripts/onchain_calibration.py`
- `src/features/onchain.py`
- `src/signals/onchain_signal.py`
- `src/data/onchain.py` (fetcher with the silent failures)
- `tests/test_onchain_features.py`

These files are kept in the repo as scaffolding for future on-chain experiments, not as production code.
