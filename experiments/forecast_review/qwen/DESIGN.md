# Can a local language model add value at both steps?

This is a development screen on reused dates. Keep all active models fixed.
Do not use trading outcomes. The classifier and the downstream tests below
are specified before scoring Qwen against reference labels or forecast errors.

## Extractor

Run [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
locally. It has Apache 2.0 weights and fits this 8 GiB GPU using NF4. Use the
[September 17, 2025 revision](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/commits/main)
as a conservative lower bound for article eligibility. This avoids assuming a
training cutoff or testing the newer model on the old 2024 benchmark.

* Use the 2026 Massive-description benchmark, with 72 development and 228
  evaluation documents. Preserve both partitions. The published FLAN-XL
  and Llama 3.1 results use this same sample. GPT silver labels used more
  text. They measure agreement with a reference, subject to that mismatch.
* Score each field separately in the two option orders. Average the two
  normalized letter score vectors, undoing the reversal first. Use argmax
  without tuning, a second model, a hierarchy or a rule overriding predictions.
  These are comparisons of whole extraction pipelines.
* Compare mean supported-class macro-F1 over the four coarse fields, and
  individual fields. Give paired 95% intervals from 2,000 document resamples.
  Keep the existing schema's per-field cutoffs. For the exact four-group
  forecast task, also compare to the saved W17 scores on exact shared
  headline and description excerpts and measure order agreement.

## Downstream test

Score every selected article from October 2025 through June 2026, once
per order, using just headline and up to 512 description characters. Keep
the frozen K16 assignments and weights. Both classifiers use identical
text and the same four event groups. No silver labels enter this test.

Use Q4 2025 to initialize. Predict January through June 2026 with monthly
expanding refits on previously matured errors from the saved active quant
forecasts. T2 ETF is primary, T1 ETF and both peer targets are diagnostics.
Each feature set gets standardized ridge regression with penalty 0.1 times
the training row count, fixed across arms. Use no intercept so that a change
in mean error cannot by itself look like stock selection.

* Primary features are recency-weighted event counts for explicit target
  mentions, log1p transformed by group then demeaned across the six stocks
  in the sector each day. Retain the fourth group. Compare Qwen with FLAN,
  a mention count, count plus earnings/preview cues and unadjusted quant.
  Rotate Qwen within the sector as a placebo.
* Separately test the three current common-minus-idiosyncratic contrasts
  as a sector forecast for both models. Omit innovations because the 63-day
  warm-up would use almost the entire initial training period. These are
  compact pilot models, separate from the locked v4 Elastic Net.
* Report reductions in Fisher-z MSE and paired whole-date ten-session
  moving-block intervals. Require positive lower bounds versus both the
  unadjusted baseline and simpler competitors before considering an expanded
  backtest. A single half-year cannot support promotion on its own.
