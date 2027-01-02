# 5A–5B. News audit and local extraction screen

Keep the [v1 quantitative reference](../selection/README.md) and every registry unchanged. No trading, 2027 outcomes or forecast fitting. Evaluate the current archive's evidence and model agreement as distinct problems.

## 5A

Reconcile raw news, deduplication, date cutoffs, chosen articles and entity evidence with the 30-stock reference. Inspect topic visibility around large errors, jumps and scheduled reports. Contrast broad cues with ordinary mornings and investigate headline/description conflicts. Check the provider mix and which labels are actually identifiable from short inputs. Provider publication timestamps cannot certify first receipt or historical text versions.

## 5B

Compare a fully open local challenger, AllenAI OLMo 3 7B Instruct, with the cached Apache-licensed Qwen3-4B-Instruct-2507, prior FLAN-T5-XL and Llama 3.1 results. Pin snapshots before the March–July 2026 article sample. Compare the existing multiple-choice prompt and a shorter task-specific version that distinguishes the main event from ticker mentions, separates opinion from fact, and explains peer direction. No article content is sent to a model API.

Use the same 300 Massive benchmark articles and 72 development / 228 evaluation split. Primary score is mean supported-class macro-F1 over scope, event family, status and direction against the existing full-text GPT reference. Keep flagged reference rows in the primary sample. Report per-field accuracy and F1, option-order stability and paired 95% resampling intervals grouped by UTC publication day. For the current four event groups use the 158 exact evaluation text matches with W17 and report multiclass Brier error as well as F1. Compare rare macro labels and common shocks separately.

Test direct local letter scores in both option orders, joint scope/direction consistency, a balanced logistic readout of the five tasks' scores learned on development articles, and a frozen representation classifier. Preserve a word TF-IDF control. Check results by publisher, reference flags and chronological separation (fit on pre-June development and test on June–July evaluation). Treat scoring and training variations as exploratory on a reused split. These labels and calibrations cannot be used retrospectively on older forecasts.

Favor reproducible improvements across fields and evidence for the actual four-group task. Retain the existing per-field thresholds of .70, .65, .70 and .65 for scope, family, status and direction. Classifier performance does not establish an improvement in forecasting. No automatic promotion or historical bulk extraction.
