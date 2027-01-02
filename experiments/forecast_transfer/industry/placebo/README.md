# Splitting into equally sized groups across industries

This negative control asks how much of an industry model's performance could come from simply fitting fewer stocks together. The [assignment table](assignments.csv) fixes three stock partitions before fitting, using seeds 101, 202 and 303. Each partition contains five groups of six. Every group contains at least one stock from every industry, plus a second stock from one of them. Each industry has a different doubled group. Group membership is the same across folds, horizons and benchmarks.

The partition determines which observations train a model. All rolling features, sector and peer histories, ETF and leave-one-out target definitions, true industry identifiers and label cutoffs are preserved. Each file contains the raw local predictions for each partition. The code checks that all keys and outcomes exactly match the [real-industry forecasts](../base/README.md).

The one-session models share the previously frozen tree and Elastic Net settings. Each mixed group selects its own blend using only earlier validation dates. Each five-session model chooses a Lasso penalty independently on its validation block. All employ the same features, preprocessing, training periods and refit rules as the real-industry `separate` arm.

The 2022 H1 validation panel is sparse in four industries. Every mixed group has at least one semiconductor stock available for validation. A six-stock group supplies 194 or 304 usable one-session observations and 170 or 280 five-session observations during that first validation half. The different distribution of missing observations affects early calibration. Three fixed partitions are a diagnostic comparison and cannot establish a general random-partition significance test.

The [one-session ETF](t1_etf.csv), [one-session peers](t1_loo.csv), [five-session ETF](t2_etf.csv) and [five-session peers](t2_loo.csv) logs record membership-dependent counts and tuning choices. The [audit](audit.json) records file digests. After the real-industry fits, reproduce the [control](../../../../scripts/industry_placebo.py) from the project root.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.industry_placebo
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_industry_placebo.py'
```
