# 5D supplement. Can the excerpt supply a first release?

**Four excerpts on four dates contained five verified readings.** Three excerpts had no observed conflict. Only one numerical excerpt bore a publication time before 08:45 Eastern, and its description still anticipated the result. Eight other articles compared a reading with expectations without giving a comparable numerical first print. These examples support keeping the official release feed and labeling headlines and descriptions separately.

| Release date | Strict matches in the excerpt | Qualification |
|---|---|---|
| 2025-02-12 | January CPI +0.5% monthly | Annual CPI measures a different interval. |
| 2026-03-06 | February payrolls −92,000 | Headline reports the change. Description gives forecasts. |
| 2026-04-10 | March CPI +0.9% monthly | The core figure of +0.2% matches only if the same monthly basis is assumed. |
| 2026-06-05 | May payrolls +172,000 and unemployment 4.3% | Both are in the headline. |

The [19 cases](cases.csv) span 17 release dates. They are a known-case check kept separate from the new 5D sample. We reread every non-Fed candidate from the [5A screen](../../events/release_articles.csv) using [5C](../../routing/README.md) headline and bounded description pairs. Seven release headlines accompanied a preview and one story gave opposing market directions. The May 8 jobs item recovered by 5C describes a positive surprise while the description still awaits the release. Two other items were previews alone and one mentioned a general trend.

The [claim checks](claims.csv) match indicator, reference month, unit and numerical value to the [dated first-release ledger](../../../macro/enhanced/matched.csv). CPI and PPI use monthly changes, payrolls use changes in thousands and unemployment uses the rate. We exclude annual figures, historical rankings, implied periods and forecasts from strict matches. The December 18, 2025 CPI release lacks a [monthly comparison](../../../macro/README.md). The release date identifies the scheduled report, even when a headline omits its reference month.

An article's survey source and timing can differ from the dated expectation. On March 6 the preview projected +55,000 jobs while the March 2 snapshot projected +60,000. On April 10 one headline described CPI as expected without specifying the basis or survey, while monthly CPI was 0.1 percentage point below the April 6 estimate. These differences alone cannot establish an erroneous release value.

Run `python -m scripts.news5_anchors` with the local 5C article cache and `python -m unittest tests.test_news5_anchors` in the training environment. The [script](../../../../../scripts/news5_anchors.py) pins all reviewed ID and excerpt pairs and checks publication at or after 08:30 on release day and before 09:00 on the assigned forecast day. The [audit](audit.json) measures archived evidence. First receipt, historical versions and which story arrived first remain unknown. No price outcomes enter this check.
