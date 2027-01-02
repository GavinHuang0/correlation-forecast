# A free local alternative to FLAN

**Keep the active extractor unchanged.** The strongest use of Qwen in this
screen is as a source of scores for a small supervised classifier. The
improvement in mean agreement over FLAN remains uncertain. The forecast
experiment tests only the unsupervised four-group scores, so it can run
without any new labels in the historical period.

## Article classification

We ran [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
on the local RTX 3070 Ti with 4-bit NF4 weights. The model is available
under Apache 2.0 and requires no hosted inference fees. The pinned
[September 2025 snapshot](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/commit/cdbee75f17c01a7cc42f958dc650907174af0554)
predates every article tested. No provider text was sent to a model API.

The [design](DESIGN.md) separates agreement on four general extraction
tasks from the narrower event grouping actually used in the forecast.
The general benchmark contains 300 Massive descriptions from March–July
2026. We reproduced the earlier [FLAN and Llama evaluation](../../news_provider_fulltext/v1_0/README.md)
before comparing 228 evaluation articles. Only this article benchmark
uses July text. GPT silver labels used retrieved full text, so a short
description may lack the evidence for the assigned reference label.

| Macro-F1 | FLAN-XL v1.1 | Llama 3.1 8B | Qwen | Qwen + logistic¹ | Existing threshold |
|---|---:|---:|---:|---:|---:|
| Shock scope | .340 | .252 | .230 | .423 | .70 |
| Event family | .360 | .591 | .296 | .446 | .65 |
| Information status | .404 | .405 | .164 | .352 | .70 |
| Directional alignment | .319 | .216 | .259 | .368 | .65 |
| **Mean** | **.356** | **.366** | **.237** | **.397** | |

¹ Exploratory follow-up. The [initial run](benchmark.csv) showed a
failure to distinguish labels. Qwen selected mixed scope zero times
against 34 references, and unclear status 114 times against one reference.
Its mean macro-F1 trailed FLAN by .119 [−.175, −.076] and Llama by
.129 [−.185, −.088]. These are comparisons of entire pipelines. Prompts,
option rotations, calibration and gating differ. The two existing
pipelines each abstained on 12 evaluation documents.

For the [follow-up](followup.csv) we fit one class-balanced logistic
regression per field on just the 72 development articles. Each model
uses the concatenated log scores of all five questions, floored at a
relative weight of 1e−8 before taking logs, averaged over order and
standardized on the 72 articles. A word TF-IDF logistic classifier
trained on those same 72 descriptions and headlines gives mean .338.
The Qwen classifier gains .041 [−.008, .091] over FLAN and .031
[−.016, .077] over Llama. It misses every existing field threshold.
The follow-up was chosen after seeing the initial results. The split
is by article rather than time and some labels are very rare. These
classifiers are excluded from all forecasting runs.

### Four event groups

The active forecast uses a different FLAN pass called W17-Lite. It
uses a four-way choice without the general extractor's calibration.
We joined the two article archives only on unique, exactly equal headline
and bounded description pairs. That gave 158 evaluation and 50 development
matches. The four reference groups collapse earnings, products and supply
into operating/financial, and legal and corporate events into policy/corporate.
Macro/market and other remain separate.

| On the 158 evaluation matches | FLAN W17 | Qwen |
|---|---:|---:|
| Four-group macro-F1 | .388 | .467 |
| Accuracy | 55.7% | 61.4% |
| Agreement across option orders | 77.2% | 72.2% |
| Multiclass Brier score, lower is better | .605 | .646 |
| Correct policy/corporate | 1/47 | 19/47 |
| Correct macro/market | 42/52 | 32/52 |

Qwen's F1 difference of +.079 has a 95% paired interval of
[−.007, .156]. Its soft weights score worse on squared probability
error. Only four examples are in the other class. The [confusion
matrices](benchmark.json) show why overall accuracy hides these tradeoffs.
In a follow-up on these same IDs, mapping the seven-way label of the
cached Llama pipeline to four groups gives .572 macro-F1, versus .522
for the supervised Qwen pipeline. Those pipelines see target metadata
and may use longer descriptions. Llama is a useful comparator, with
[separate access terms](../../llama_3_1/README.md).

All F1 scores average classes with support in the reference, treating
missing predictions as errors. Intervals resample the same article IDs
for each pipeline 2,000 times with seed 4385. They condition on this
two-publisher benchmark and the fitted classifiers. They do not account
for related stories or the search over models.

## Post-release forecast test

**The new event scores did not improve the five-session ETF forecast.**
On 3,570 matched rows the stock-specific correction raised Fisher-z RMSE
from 0.215861 to 0.216011. Compared directly with simple mention,
earnings and preview cues, Qwen lost 0.299% in MSE [0.008%, 0.590%].
It won just one of the six months against that control. Compared with
rotating Qwen features to a different stock in the sector, its gain was
0.073% [−0.180%, +0.361%].

The [paired results](pilot.csv) show percent reductions in Fisher-z MSE.
The first three columns compare each stock-specific model with the active
quant forecast. The final column compares Qwen with FLAN directly.

| Target | Qwen | FLAN | Keywords | Qwen vs FLAN [95% interval] |
|---|---:|---:|---:|---:|
| T1 ETF | −0.099% | −0.038% | −0.049% | −0.061% [−0.190, +0.050] |
| T1 LOO | −0.097% | −0.048% | +0.031% | −0.050% [−0.153, +0.066] |
| T2 ETF | −0.138% | −0.059% | +0.160% | −0.079% [−0.280, +0.110] |
| T2 LOO | +0.089% | +0.067% | +0.115% | +0.022% [−0.143, +0.235] |

Qwen's T2 ETF interval against quant alone was [−0.390%, +0.090%].
Using the sector contrasts instead of the centered company counts raised
T2 ETF MSE by 1.424% for Qwen and 0.601% for FLAN. Neither Qwen variant
cleared the screen. We would retain the cheaper baselines and require
better evidence of actual event timing and company attribution before
reprocessing a larger archive.

Across the [8,001 article scores](pilot.json), Qwen's two option orders
agreed 72.0% of the time versus 73.5% for FLAN. Its average normalized
entropy was much lower (.180 vs .830), yet the two orders disagreed more
often. Policy/corporate was Qwen's top class on 1,425 stories versus
71 for FLAN. Sharper scores alone are a poor selection criterion.
Of 69,210 assignments, 5,897 had visible direct evidence across 4,635
articles. The longest paired prompt had 295 tokens. Extraction took about
14 minutes for the forecast queue plus 3.4 minutes for the benchmark,
excluding model loading and download. Peak PyTorch allocation was
3,246 MiB.

### Construction

The [forecast pilot](../../../scripts/forecast_qwen_pilot.py) reads the
8,001 articles selected for 187 sessions from October 2025 through June
2026. Each model receives the same headline and at most 512 description
characters. It assigns relative weights to four event groups without
stock metadata. We then recover stock identity using the existing
direct-mention rule on the text available to the model. One article can
mention multiple stocks.

* **Stock features** sum recency-weighted group scores over each stock's
  visible direct mentions, take log(1 + sum) per group and subtract the
  six-stock sector mean on that date. This preserves differences between
  companies. A placebo rotates these four inputs to the alphabetically
  next stock. Identically centered mention counts and the three [news
  keyword features](../news/README.md) serve as cheaper controls.
* **Sector features** use the three current common minus target minus peer
  contrasts. The pilot checks the reconstructed FLAN values against the
  saved v4 daily panel to absolute tolerance 1e−12. The initial history
  is too short to warm up the 63-session innovations and still fit a useful
  model. This is a comparison under a shared shorter protocol.
* **Forecasts** add ridge corrections with no intercept to each active
  quantitative route. At each month start, standardize and fit on earlier
  out-of-sample errors from October onward whose target ends precede that
  month. The penalty is 0.1 times training rows with no tuning. January
  through June 2026 supply 119 five-session and 123 one-session test
  dates. The half-year has continuous test predictions across monthly
  refits. Intervals resample 2,000 paired ten-session blocks within this
  half-year, with seed 724. They quantify variation over these dates
  conditional on the fits. They cannot establish stability across years.

## Reproduction

Use the existing ignored benchmark, silver labels, FLAN and Llama outputs,
v3 K16 ledger, v4 daily features and registered quant predictions.
[Weight hashes](weights.json) and [input hashes](benchmark.json) identify
the run. Extraction used Python 3.11.9, torch 2.11.0+cu128 and the existing
[local GPU dependencies](../../../requirements-llama-3-1.txt). Scoring used
Python 3.12.13, NumPy 2.5.1, pandas 3.0.5 and scikit-learn 1.9.0.

Run these PowerShell commands from the project root. Skip the download
when the pinned files are already present. The download fetches about
8.1 GB of unquantized weights and tokenizer files. The ledger and weights
remain under the ignored outputs directory.

~~~powershell
$gpu = '.\.venv-llama31\Scripts\python.exe'
$cpu = '.\.venv-training\Scripts\python.exe'
$env:HF_HUB_DISABLE_XET = '1'
$env:HF_HUB_DOWNLOAD_TIMEOUT = '90'
& $gpu -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-4B-Instruct-2507', revision='cdbee75f17c01a7cc42f958dc650907174af0554', token=False, local_dir='outputs/forecast_review/Qwen3-4B-Instruct-2507', allow_patterns=['*.safetensors','*.json','merges.txt','LICENSE'], max_workers=4)"
$env:HF_HUB_OFFLINE = '1'
& $cpu -c "import json; from scripts.forecast_qwen_extract import WEIGHTS; from scripts.forecast_qwen_benchmark import REPORT, digest; m=json.loads((REPORT/'weights.json').read_text()); assert all(digest(WEIGHTS/k)==v for k,v in m['sha256'].items())"
& $gpu scripts/forecast_qwen_extract.py both
& $cpu -m scripts.forecast_qwen_benchmark
& $cpu -m scripts.forecast_qwen_pilot
& $cpu -m unittest tests.test_forecast_qwen -v
~~~

The [extractor](../../../scripts/forecast_qwen_extract.py) uses the local chat
template, one-token candidate letters, canonical and reversed options,
eight articles per batch and BF16 compute. The relative scores are
softmax weights among the candidate letters, averaged after restoring
label order. No free-form generation, external calls or tokenizer
truncation are needed. The maximum general benchmark input was 474
tokens. The [scorer](../../../scripts/forecast_qwen_benchmark.py) checks
article identity, target, split and completeness. Running extraction
again replaces the selected Qwen ledger. The optional --smoke flag
writes separate files for 32 articles per queue.
