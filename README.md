# Market C | Estimating cumulative value through D360

[![Public verification](https://github.com/lai3eric/market-ltv-estimation/actions/workflows/verification.yml/badge.svg?branch=main)](https://github.com/lai3eric/market-ltv-estimation/actions/workflows/verification.yml)

Market C launched recently, so few users have reached day 360. How far can we reliably estimate cumulative Value to Date (VTD) per user for each of its eight acquisition segments? We compare Market C’s user-level observations with segment curves from two established markets, A and B.

**Only dune has a recommended day-360 estimate, at 44.38 per user.** Aurora reaches day 240. For borealis and cobalt, keep the observed losses through day 150. The four smaller segments lack a reliable starting value.

[Read the decision summary](delivery/summary.md) · [Open the analysis](delivery/market_c.ipynb) · [Download the recommended curves](delivery/results/recommended_vtd.csv)

## Key findings

Across 17 horizons from D7 to D360, each average includes only users who have reached that day. We retain losses and require at least 500 eligible users for an observation to qualify.

![Recommended coverage across eight segments and 17 horizons. Market C supports 43 observations. Market A adds two aurora and five dune forecasts.](delivery/results/recommended_vtd.png)

**V2 recommends 50 of 136 positions.** For aurora and dune, add Market A’s observed change over the same interval to Market C’s last supported mean. This assumes comparable gains across markets. The 86 blanks represent insufficient evidence. Treating them as zero would understate uncertainty.

| View | Positions | Interpretation |
|---|---:|---|
| [V1 · Baseline](delivery/market_c.ipynb#baseline) | 68 | Reproduce the production rules. A running maximum turns six negative observations positive. |
| [V2 · Recommendation](delivery/market_c.ipynb#recommendation) | 50 | Keep 43 signed observations and seven conditional forecasts. |
| [V3 · Scenarios](delivery/market_c.ipynb#scenarios) | 116 | Add 18 model extensions and 48 external comparisons. Exclude the external values from Market C totals. |
| [Planning](delivery/market_c.ipynb#planning) | Unchanged | Apply a running maximum to V2 or V3. Keep the signed curve available to assess losses. |

No segment has 500 eligible users at D360. **Recheck dune at D240 first.** The 477 eligible users average 36.20 against a forecast of 44.17. Reassess once 500 users qualify.

## Reading guide

The notebooks include saved outputs. You can review all findings without the private input files. If a viewer opens a notebook at the top, use its table of contents.

| Question | Start here |
|---|---|
| What should we use for each segment? | [Decision summary](delivery/summary.md) and [all 136 decisions](delivery/results/comparison.csv) |
| How was 44.38 calculated? | [Main analysis · V2.4 worked examples](delivery/market_c.ipynb#recommended-matrix) |
| Who qualifies, and how much can one user change the result? | [Population appendix · Coverage](delivery/population.ipynb#coverage) and [sensitivity](delivery/population.ipynb#sensitivity) |
| Why do different methods win different backtests? | [Validation appendix · Section 4](delivery/validation.ipynb#ranking) and [validation conclusions](delivery/validation.ipynb#conclusions) |
| What did the analyst challenge and verify? | [Ten AI collaboration cases](delivery/prompts.md) and [verification](#verification) |

## Reproduce the analysis

### 1. Install dependencies

Use Python 3.12 and uv. From the repository root, install the locked dependencies.

```sh
uv sync --locked --group dev
```

For full verification and reproduction, place both supplied files beside this README. Without the extracts, you can still run the published-file and synthetic checks in step 2.

| Input | Content |
|---|---|
| `market_c_user_level.parquet` | User segment, observed days and cumulative VTD at each horizon |
| `markets_ab_reference_curves.parquet` | A/B segment curves, counts and observed or extrapolated status |

<a id="verification"></a>

### 2. Verify the published results

On pull requests to `main` and pushes to `main`, [GitHub Actions](.github/workflows/verification.yml) runs the six public tests and checks all three notebooks for valid structure, execution counts and saved errors. The badge reflects these checks. The other eight tests require the supplied extracts to rebuild the curves.

Run the [pytest suite](tests/test_verification.py) **before running the notebook** so it checks the CSVs exactly as published.

```sh
uv run --locked pytest -v
```

| Inputs available | Expected outcome |
|---|---|
| Neither extract | 6 passed, 8 skipped. Synthetic cases check maturity, signed means and reference eligibility. Export checks compare the published matrices and detect a changed CSV. |
| Both extracts | 14 passed. The additional tests rebuild the results and check that the verifier identifies each of seven injected calculation errors. |

Supplying only one extract raises an error. The [Case 10 fault injections](delivery/prompts.md#case-10) change only in-memory copies or temporary files. Resolve any failures before proceeding.

### 3. Rebuild the results

With both extracts in place, launch JupyterLab from the repository root.

```sh
uv run --locked jupyter lab delivery/market_c.ipynb
```

Select the project’s Python kernel and run all cells. The final section verifies the estimates and **overwrites eight CSVs and two figures** in [delivery/results](delivery/results/). The two appendices run independently with the same inputs.

The notebooks read [segment decisions](delivery/policy.csv). [curves.py](delivery/curves.py) builds the curves and plots. [evidence.py](delivery/evidence.py) runs backtests and checks the calculations and exports.

### 4. Verify the regenerated results

Run the same suite again from the repository root.

```sh
uv run --locked pytest -v
```

Expect **14 passed**. The checks compare the regenerated CSVs with a fresh calculation. Forecast accuracy at D360 still requires mature observations.

## Reading the exports

Start with `recommended_vtd` for Market C decisions. A blank means the analysis withholds a value. The [ember A](delivery/results/extended_ember_A.csv) and [ember B](delivery/results/extended_ember_B.csv) matrices differ only in ember’s external source. Neither source is preferred. Exclude rows labelled `External only` from C totals.

| Fields in [comparison.csv](delivery/results/comparison.csv) | Interpretation |
|---|---|
| `recommended_vtd`, `source`, `reason` | V2 value, origin and rationale. `Unavailable` here can coexist with a V3 scenario. |
| `extended_vtd`, `extended_method`, `evidence` | V3 value, method and evidence category for the ember A view. |
| `extended_ember_A`, `extended_ember_B` | Parallel V3 views. Choose one to avoid counting ember twice. |
| `alternative_method`, `alternative_vtd` | Read together. For aurora the alternative changes from a multiplier at D240 to holding D240 flat thereafter. |
| `bridge_factor_vtd`, `factor_path` | Aurora’s plotted multiplier starts at the V2 D240 estimate (54.43 at D360). The separate full path starts at D180 (75.07 at D360). |
| `local_slope_vtd`, `local_recent4_vtd` | Aurora’s slope from the full signed history, applied from D240, and dune’s four-point alternative (58.35 at D360). Both matrices keep dune at 44.38. |
| `planning_vtd`, `extended_plan_A`, `extended_plan_B` | Running maxima of V2 and the two V3 views, respectively. Gaps remain blank. |
