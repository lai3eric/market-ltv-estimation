# Market C | Recommended cumulative value per user

Market C has limited history. I compared three approaches to estimating cumulative Value to Date (VTD) per user across eight acquisition segments and 17 horizons through day 360.

## Executive recommendation

I recommend the **evidence-based approach (V2)**. It preserves Market C’s observed gains and losses and uses Market A’s growth only where the evidence supports extending the curve.

> **Dune is the only segment with a recommended D360 forecast, at 44.38 per user.**
>
> Extend aurora through D240. Keep only observations through D150 for borealis and cobalt. Withhold estimates for the four smaller segments.

## Why V2?

- [**V1 · Production-style baseline**](market_c.ipynb#baseline) applies a running maximum that raises 14 observed means and turns six losses positive.
- [**V2 · Evidence-based recommendation**](market_c.ipynb#recommendation) weighs each segment’s backtests, sensitivity to individual users and available reference observations.
- [**V3 · Extended scenarios**](market_c.ipynb#scenarios) expands coverage through additional growth assumptions and external comparisons without a reliable local starting point.

**The recommendation reflects the strength of the available evidence.** Long-term predictive superiority remains unproven. No segment has enough D360 observations to rank the approaches by accuracy.

### V2 coverage · 50 of 136 positions

- **43 observations.** Use mean VTD when [at least 500 users reach that day](market_c.ipynb#foundation).
- **7 forecasts.** Add Market A’s observed gain to C’s last supported mean, assuming comparable gains over the same interval despite different starting values.

![V2 adds five dune forecasts and two aurora forecasts.](results/recommended_vtd.png)

**The 86 blanks indicate insufficient evidence. Never count them as zero.**

[Interactive dashboard](https://lai3eric.github.io/market-ltv-estimation/) · [Worked examples](market_c.ipynb#recommended-matrix) · [Recommendation matrix (CSV)](results/recommended_vtd.csv)

## Recommendations by segment

| Segment | Recommended curve | Key evidence and risk |
|---|---|---|
| **Dune** | Observed through D210. Forecast 44.17 at D240–D330 and **44.38 at D360**. | Transferring A’s gains gave lower mean absolute error than B’s (2.55 vs 10.49). Only two historical comparisons spanned 150 days. |
| **Aurora** | Observed through D180. Forecast 36.17 at D210 and **42.98 at D240**. | A’s 60-day gain of 12.27 exceeds gains in comparable backtests, where a flat forecast performed similarly. A’s supported history ends at D240. |
| **Borealis** | Stop at D150 (−3.73). | Omitting one user raises the mean to +22.35. Adding A’s gains performed worse than holding the historical peak flat. |
| **Cobalt** | Stop at D150 (−37.85). | Omitting one user raises the mean to +7.29. A’s supported history ends at D60 and B lacks this segment. |
| **Ember** | Withhold all horizons. | C’s 393 users cannot reliably distinguish between A’s 23.15 and B’s 31.38 at D360. |
| **Fjord** | Withhold all horizons. | C has 361 users. The only qualifying reference, B, jumps from 67.96 to 147.19 in the final month. |
| **Grove** | Withhold all horizons. | C has 71 users and neither reference meets the support threshold. |
| **Harbor** | Withhold all horizons. | Only 19 users. One omission can reverse each observed mean. B’s support ends at D270. |

[Method evaluation](market_c.ipynb#method-evaluation) · [Segment decisions](market_c.ipynb#segment-decisions) · [All 136 decisions (CSV)](results/comparison.csv)

## What to check next

> **Recheck dune at D240 first.** The 477 eligible users average 36.20 against a forecast of 44.17. Reassess when 500 qualify and check individual influence.

**How sensitive is dune’s D360 forecast to one user?** The **44.38 forecast** ranges from **33.52 to 47.64** when we omit each of the 643 eligible D210 users in turn and hold Market A’s gain fixed. This [sensitivity range](population.ipynb#sensitivity) excludes uncertainty about whether A’s gain transfers to C.

Only 116 users have reached D360. Their **observed mean** falls from 71.93 to 11.59 when we omit one influential user. Even above 500 users, [early entrants may differ from later ones](population.ipynb#composition). [Backtests](validation.ipynb#ranking) reuse overlapping groups and targets from one snapshot.

---

## How the methods compare

V1 covers 68 positions. Of its 25 extrapolations, V2 replaces seven with Market A increments and withholds 18.

V3 fills those 18 gaps by applying A’s projected gains to aurora (49.76 at D360) and holding borealis and cobalt flat. Dune’s 58.35 is a separate rapid-growth scenario. Each view shows 116 positions. **Exclude the 48 external comparisons from Market C totals.**

[**Planning**](market_c.ipynb#planning) imposes a non-decreasing curve. Keep signed values visible when assessing losses.

![V1–V3 methods by segment and horizon. Orange indicates external comparisons.](results/method_comparison.png)

[Final comparison](market_c.ipynb#comparison) · [Main notebook](market_c.ipynb) · [AI collaboration](prompts.md)
