# AI collaboration and research decisions

I used ChatGPT Codex to explore the data, write Python, compare forecasts and draft the report. I decided which assumptions to challenge, which estimates to recommend and where the evidence justified leaving a gap.

**How to read this record.** The ten cases follow the notebook. Blockquotes are my prompts, translated from Chinese and edited for clarity. Some condense several exchanges. I summarise Codex’s responses in my own words and distinguish the checks we ran from the decisions I made.

## How I validated AI-assisted work

| What I checked | How I checked it | Cases |
|---|---|---|
| Did the code use the right people? | Mask immature values and compare the same users over time. | [1 · Eligibility](#case-1) · [2 · Representation](#case-2) |
| Could the analysis hide a mistake? | Separate observed outcomes from projections and test how preprocessing changes results. | [3 · Forecast targets](#case-3) · [4 · Cummax](#case-4) · [5 · Extreme users](#case-5) |
| How robust was each recommendation? | Vary cutoffs and targets, check reference quality and separate scenarios from recommendations. | [6 · Cutoffs](#case-6) · [7 · References](#case-7) · [8 · Dune](#case-8) · [9 · Coverage](#case-9) |
| Could the verifier miss a wrong value? | Inject errors, recompute expected values independently and read back exported files. | [10 · Verification](#case-10) |

## Shared Foundation

<a id="case-1"></a>

### Case 1 — How did I check that immature values stayed out of the calculation?

*Related analysis · [Observation rules](market_c.ipynb#foundation) · [Automated checks](market_c.ipynb#export)*

**Background**

Market C contains values for days some users have yet to reach. A check for missing values alone would include those users.

**My Prompt**

> How should we reconstruct observed VTD and the eligible user count for each segment and horizon? What happens if we include users who haven’t reached that day?

**Validation**

Codex compared both calculations. For dune at D210, all 913 users had values, but only 643 had reached day 210. Applying the age requirement changed the mean from 35.02 to 42.55.

To check the implementation, Codex masked every value beyond each user’s observation window and recalculated the grid. All 136 counts and means stayed unchanged.

**My Decision**

I kept the user records and applied the eligibility rule separately at each horizon. A user can contribute to D60 while still being ineligible for D210.

<a id="case-2"></a>

### Case 2 — Are 500 users enough to represent a segment?

*Related analysis · [Sample support](market_c.ipynb#foundation) · [Population and cohort checks](population.ipynb#composition)*

**Background**

The baseline requires at least 500 eligible users at each horizon. I wanted to know whose experience those observations captured.

**My Prompt**

> Even if 500 users have reached a given day, how do we know they represent the rest of the segment?

**AI Response**

Codex compared the eligible count with the size of each segment. At D180, aurora qualified with just 615 of 6,227 users (9.88%). At D7, ember covered all 393 users and still fell below the threshold.

**Validation**

Codex then held user identities fixed. Aurora’s reported mean fell from 31.90 at D120 to 27.44 at D150. Yet the 1,444 users who reached D150 averaged 24.63 at D120. Their mean **rose by 2.81** over the same interval.

**My Decision**

I kept the 500-user rule for sample support. I reported coverage separately and used fixed groups to check whether changes in who qualified could reverse the apparent trend. Neither count nor coverage alone establishes representativeness.

## V1 · Production-style baseline

<a id="case-3"></a>

### Case 3 — Can a forecast validate another forecast?

*Related analysis · [Baseline reconstruction](market_c.ipynb#baseline) · [Regression checks](validation.ipynb#baseline-tests)*

**Background**

Markets A and B contain both observed and extrapolated values. A close match to a supplied D360 figure could mean that we reproduced a model’s assumptions. I wanted to know how well the model predicted actual outcomes.

**My Prompt**

> Can we reproduce the existing A/B extrapolations? Please document the regression setup so we can use it as the baseline for Market C.

**AI Response**

Codex tested two time axes because the horizons are unevenly spaced. Using elapsed days reproduced all 25 supplied projections within 0.01. Using horizon positions missed that tolerance in 22 cases.

**My Follow-up**

> Are all the D360 values actually observed? Could we train up to an earlier day and compare the forecasts with later observations instead?

**Validation**

Codex fitted the model using only observations through each cutoff, then scored it against later supported observations. For example, a fit through D90 could be checked at D120 even when D360 was available only as a projection. This also let me compare errors by forecast distance.

**My Decision**

I used elapsed days for V1. I treated reproduction as a check on the implementation and reserved observed outcomes for evaluating predictive accuracy.

<a id="case-4"></a>

### Case 4 — What can a running maximum conceal?

*Related analysis · [Historical constraints](market_c.ipynb#baseline) · [Signed observations](market_c.ipynb#recommendation)*

**Background**

One cobalt user’s cumulative VTD went from +2,251.60 at D30 to −29,014.11 at D150. V1 applies a running maximum (cummax) to the segment mean, carrying each peak forward until a higher value appears.

**My Prompt**

> What happens if a user contributes a large positive amount early on and a large loss later? How would cummax affect the trend the regression learns?

**AI Response**

Codex explained that an early peak can persist long after the underlying mean falls. A regression fitted to the adjusted series can learn a flat or rising trend even when the original series declines.

**Validation**

For cobalt, the mean peaked at 14.08 on D60 and fell to −37.85 by D150. Cummax kept D150 at 14.08. Across segments, it raised 14 of 43 supported means and turned six negative values positive.

**My Decision**

I kept cummax as an explicit implementation assumption for V1 and preserved the original signed observations in V2. I showed the effect of imposing the constraint separately in the planning view. A smoother curve alone cannot tell me whether the underlying loss was an error.

## V2 · Evidence-based recommendation

<a id="case-5"></a>

### Case 5 — Should extreme users be removed?

*Related analysis · [Shared Foundation](market_c.ipynb#foundation) · [Method evaluation](market_c.ipynb#method-evaluation) · [Sensitivity tests](validation.ipynb#treatments)*

**Background**

Removing one user changed cobalt’s D150 mean from −37.85 to +7.29. Codex initially suggested retaining eligible users because extreme outcomes could reflect genuine user value.

**My Prompt**

> If one user can reverse the sign of the average, why keep them? Since we have individual records for Market C, couldn’t we remove that user and reassess the estimate?

**AI Response**

Codex separated two questions. Removing a known user shows how much that person affected a past average. To find out whether exclusion improves forecasts, we need a rule we could apply before seeing the outcome.

**My Follow-up**

> Let’s test whether removing extreme users improves forecasts. I’d also like to understand what information we might lose.

**Validation**

Codex compared single-user exclusion, trimming and winsorisation against unchanged future averages for all eligible users. For the exclusion test, Codex identified the user farthest from the mean at each training cutoff and removed that user’s training history.

Aurora showed why the forecast method mattered. Lower mean absolute error (MAE) indicates a more accurate forecast.

| Aurora forecast | MAE with all users | MAE after one omission |
|---|---:|---:|
| Local baseline regression | 8.67 | 5.06 |
| Market A increment | 7.60 | 10.49 |

**My Decision**

I retained all eligible users and reported sensitivity separately. Exclusion helped local regression but hurt the transfer method I selected for aurora.

I also raised a comparability concern. A and B provide only aggregate data, so I could not apply the same user-level treatment across all three markets.

<a id="case-6"></a>

### Case 6 — Which backtests resemble the forecast I need?

*Related analysis · [Method evaluation](market_c.ipynb#method-evaluation) · [Backtest details](validation.ipynb#ranking)*

**Background**

For aurora, applying Market A’s percentage growth had the lowest overall MAE among the three methods below. Yet the recommendation favoured adding A’s absolute gain.

**My Prompt**

> Are we pooling results across segments? If we’re choosing a method for aurora, shouldn’t we evaluate it on aurora alone?

**AI Response**

Codex traced all 15 comparisons to aurora. Several training cutoffs could predict the same target. For example, both D30 and D60 could predict D180. The 15 pairs shared just five distinct target days.

**My Follow-up**

> Why look at later cutoffs separately? Should I expect them to be more accurate, or do they tell us something different?

**Validation**

Codex narrowed the comparison to later starting points, then to the 30–60 day forecast distances needed from D180. Joined Hold keeps the constrained starting value flat.

| Aurora backtests | Pairs | A Growth Factor MAE | A Increment MAE | Joined Hold MAE |
|---|---:|---:|---:|---:|
| All cutoffs | 15 | 5.45 | 7.60 | 11.33 |
| Cutoffs from D90 | 6 | 5.44 | 3.15 | 3.78 |
| From D90, 30–60 days ahead | 5 | 5.50 | 3.40 | 3.34 |

**My Decision**

I used the later cutoffs to check how the ranking changed under conditions closer to the intended forecast. Applying A’s percentage growth would nearly double C’s D180 value by D240. I chose the smaller absolute gain conditionally. Over the five closest comparisons, holding flat was just as plausible.

<a id="case-7"></a>

### Case 7 — Why withhold four forecasts with matching references?

*Related analysis · [Segment decisions](market_c.ipynb#segment-decisions) · [Recommended matrix](market_c.ipynb#recommended-matrix)*

**Background**

Eleven gaps had a supported C starting value and a qualifying observation in the same external market and segment at both the starting and target days.

**My Prompt**

> Does a match mean A or B has enough observed data? If so, why are we withholding four forecasts for borealis?

**Validation**

Codex checked both the reference and the local starting value. Market A qualified for all four borealis targets, but transferring its increment produced higher historical MAE than Joined Hold (10.96 vs 7.99). Removing one user could also reverse the sign of C’s starting mean.

**My Decision**

I withheld all four borealis forecasts from V2. I accepted seven conditional extensions using Market A increments, two for aurora and five for dune.

<a id="case-8"></a>

### Case 8 — Why choose the model with higher backtest error for dune?

*Related analysis · [Segment decisions](market_c.ipynb#segment-decisions) · [Backtest sensitivity](validation.ipynb#ranking) · [D210 user contributions](population.ipynb#tails)*

**Background**

Dune’s VTD rose sharply at D210. Local Recent 4, a regression on the last four supported observations, had lower MAE than Market A Increment in the late-cutoff backtests.

**My Prompt**

> How much does the jump at D210 affect the recent trend? Could that explain why the two D360 estimates are so far apart?

**AI Response**

Codex traced the forecasts to different growth assumptions. Recent 4 extends a line fitted to C’s four cummax values from D120 through D210. Increment starts at C’s observed D210 mean of 42.55 and adds A’s subsequent gain.

**My Follow-up**

> If the jump continues, the recent trend might be plausible. What evidence supports choosing Increment while keeping that faster-growth scenario?

**Validation**

Codex checked how much the ranking depended on one target day. Four of the ten late-cutoff forecasts were scored against the same D210 observation.

| Dune evaluation | Pairs | Recent 4 MAE | A Increment MAE |
|---|---:|---:|---:|
| All late cutoffs | 10 | **2.31** | 3.07 |
| Excluding forecasts targeting D210 | 6 | 1.37 | **0.86** |

The ranking reversed. Among users observed at both D180 and D210, one person accounted for 73.62% of the net gain. This made the persistence of that growth uncertain.

**My Decision**

I kept D210 as the starting value and recommended A Increment conditionally (**44.38 at D360**). I retained Recent 4 (**58.35**) as the scenario where rapid growth continues. Excluding one target tested the ranking’s sensitivity. It could not establish which forecast would be more accurate at D360.

## V3 · Extended scenarios and planning

<a id="case-9"></a>

### Case 9 — Can we show more without overstating the evidence?

*Related analysis · [Extended scenarios](market_c.ipynb#scenarios) · [Planning impact](market_c.ipynb#planning)*

**Background**

V2 covered 50 of 136 positions (36.8%). I wanted to preserve that recommendation while exploring what a planning team could use beyond those horizons.

**My Prompt**

> Can we keep the 36.8% version and also try extending the curves? For aurora, what could we do after D240, and how would we flag the extra uncertainty?

**AI Response**

Codex proposed separating forecasts anchored in C from values borrowed entirely from another market. For aurora, continuing with A’s projected growth would introduce a second model’s assumptions after D240.

**Validation**

Adding 18 C-based extensions and 48 external comparisons brought display coverage to 116 positions. Of the 66 additions, only the 18 extensions used a local starting value.

A further check showed that applying the planning constraint turned all 14 negative Signed Hold extensions positive.

**My Decision**

I kept V2 intact and excluded external comparisons from C totals. I kept the signed values visible alongside the planning view so readers could see which losses the constraint concealed.

## Verification and export

<a id="case-10"></a>

### Case 10 — Would the checks catch a wrong result?

*Related analysis · [Automated checks and exported files](market_c.ipynb#export)*

**Background**

During development, Codex introduced seven errors in separate temporary copies of the results. The original verifier caught only three. Raising aurora’s D360 baseline by one unit, for example, left the number of populated cells unchanged and passed the original checks.

**My Prompt**

> How do I know the AI-generated code is correct? Would rerunning it be enough? How can we automatically catch important calculation errors and show readers what we verified?

**AI Response**

Codex proposed recalculating expected values from the inputs and checking the exported files after writing them. For V1, the verifier fits a separate regression using SciPy and compares the resulting curve with the baseline.

**My Follow-up**

> Can we include these checks in the notebook so readers can run them too?

**Validation**

Codex replayed the same seven tests after strengthening the verifier. Each test changed one result or a set of related fields by one unit.

| Development test | Original checks | Revised checks |
|---|---:|---:|
| Dune user count, dune recommendation and cobalt planning value | 3/3 | 3/3 |
| Aurora baseline and growth factor, borealis extension and ember scenario | 0/4 | 4/4 |
| **Errors detected** | **3/7** | **7/7** |

A separate read-back test caught a one-unit change to dune’s D360 recommendation in a temporary CSV.

**My Decision**

I included the calculation and export checks in the notebook. I kept the deliberate changes in [separate tests](../tests/test_verification.py). [Run the checks](../README.md#verification) to replay them without modifying the published results. The seven tests show which errors the verifier caught. Long-term forecast accuracy remains open because no Market C segment has 500 eligible users at D360.
