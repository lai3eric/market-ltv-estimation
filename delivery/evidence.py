"""Checks for the supplied snapshots. No historical model outputs are read."""
import numpy as np
import pandas as pd
from scipy.stats import linregress
from curves import HORIZONS, line, observations, validate_inputs


def qualified(ab):
    """Select observed A/B rows with a recorded value and at least 500 FTDs."""
    return ab.loc[ab.value_type.eq("observed") & ab.ftd_count.ge(500) & ab.vtd.notna()]


def axis_predictions(ab):
    """Reconstruct supplied A/B projections on two axes using identical supported histories."""
    dates = sorted(ab.horizon_days.unique())
    index = dict(zip(dates, range(1, len(dates)+1)))
    rows = []
    for (market, segment), group in ab.sort_values("horizon_days").groupby(["market", "segment"]):
        y = qualified(group).set_index("horizon_days").vtd
        tail = group.loc[group.value_type.eq("extrapolated")].set_index("horizon_days").vtd
        if tail.empty:
            continue
        assert len(y) >= 4 and y.index.max() < tail.index.min()
        assert y.is_monotonic_increasing  # A/B history is already processed.
        result = pd.DataFrame({"Market": market, "Segment": segment, "History": len(y),
                               "Supplied": tail})
        for label, x, future in [("Days", y.index, tail.index),
                                 ("Index", y.index.map(index), tail.index.map(index))]:
            slope, intercept = linregress(x, y)[:2]
            raw = intercept + slope * future.to_numpy()
            result[label] = np.maximum.accumulate(np.maximum(raw, max(0, y.max())))
        rows.append(result.reset_index())
    return pd.concat(rows, ignore_index=True)


def axes(ab):
    """Summarise reconstruction errors across all supplied A/B projections."""
    pred = axis_predictions(ab)
    error = pred[["Days", "Index"]].sub(pred.Supplied, axis=0).abs()
    return pd.DataFrame({"N": error.count(), "MAE": error.mean(), "Maximum": error.max(),
                         "above_001": error.gt(.01).sum()}).rename_axis("Axis")


def plot_baseline(history, baseline, raw_fit, constrained_fit):
    """Contrast the two unconstrained OLS lines with the actual joined V1 curve."""
    from IPython.display import display
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.5, 4.4), layout="constrained")
    end = history.index.max()
    days = baseline.index.to_numpy()
    ax.axvspan(end, days[-1], color="#eef3f8")
    ax.axvline(end, color="#7c8ea1", linestyle=":", lw=1.3)
    ax.axhline(0, color="#a0aeba", lw=.85)
    ax.plot(history.index, history, "o-", color="#ad4933", label="Observed mean", ms=5)
    ax.plot(days, baseline, color="#155776", lw=2.7, label="V1 curve", marker="o", ms=3)
    # Raw values and fitted trends are diagnostic. Only the joined curve is exported as V1.
    for fit, colour, label in [(raw_fit, "#ad4933", "Raw OLS"),
                               (constrained_fit, "#168069", "OLS after Cummax")]:
        ax.plot(days, np.polyval(fit, days), "--", color=colour, lw=1.6,
                label=f"{label} ({fit[0]:+.3f}/day)")
    ax.text(end + 8, -82, "Forecast region", color="#48617b", fontsize=10)
    ax.annotate(f"D{end} observed  {history.iloc[-1]:.2f}", (end, history.iloc[-1]),
                xytext=(-7, -17), textcoords="offset points", ha="right", color="#903725")
    ax.annotate(f"V1 D360  {baseline.iloc[-1]:.2f}", (days[-1], baseline.iloc[-1]),
                xytext=(-3, 9), textcoords="offset points", ha="right", color="#155776", weight="bold")
    ax.set(xlim=(0, 365), ylim=(-88, 44), ylabel="Cumulative VTD per user")
    ticks = [7, 60, 90, 120, 150, 180, 240, 300, 360]
    ax.set_xticks(ticks, [f"D{t}" for t in ticks])
    ax.grid(axis="y", alpha=.25)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5)
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1), frameon=False)
    display(fig)
    plt.close(fig)


def reference_tests(ab):
    """Return errors at later qualified A/B observations and flag curves supported at D360."""
    rows = []
    for (m,s),g in qualified(ab).groupby(["market","segment"]):
        y = g.set_index("horizon_days").vtd.sort_index()
        for h in [30,60,90,180]:
            past = y.loc[:h]
            if h not in past or len(past)<4:
                continue
            alpha,beta = line(past)
            peak = max(past.max(),0)
            for t in y.index[y.index>h]:
                peak = max(peak,alpha+beta*t)
                rows.append((m,s,h,t,360 in y,abs(peak-y[t])))
    return pd.DataFrame(rows,columns=["market","segment","cutoff","target","fixed8","loss"])


def levels(users,segment,days):
    """Summarise eligible users, median, signed mean and per-user gains and losses by day."""
    rows=[]
    g=users[users.segment=="segment_"+segment]
    for t in days:
        x=g.loc[g.days_observed>=t,f"vtd_d{t}"]
        rows.append((f"D{t}",len(x),100*x.gt(0).mean(),x.median(),x.clip(lower=0).mean(),
                     x.clip(upper=0).mean(),x.mean()))
    return pd.DataFrame(rows,columns=["Day","Users","Positive %","Median","Gains / n","Losses / n","Mean"]).set_index("Day")


def plot_contributions(levels):
    """Plot signed contributions and the resulting mean for equally spaced horizons."""
    import matplotlib.pyplot as plt
    from IPython.display import display

    fig, ax = plt.subplots(figsize=(9, 4.1), layout="constrained")
    x = np.arange(len(levels))
    gains = ax.bar(x, levels["Gains / n"], width=.46, color="#72c4ac", label="Gains per user")
    losses = ax.bar(x, levels["Losses / n"], width=.46, color="#ed9986", label="Losses per user")
    ax.axhline(0, color="#445566", lw=1)
    median, = ax.plot(x, levels.Median, "--", color="#526372", lw=1.6, label="Median")
    mean, = ax.plot(x, levels.Mean, "o-", color="#133964", lw=2.4, label="Mean")
    for i, value in enumerate(levels.Mean):
        ax.annotate(f"{value:.2f}", (i, value), xytext=(0, 10 if value > 0 else -18),
                    textcoords="offset points", ha="center", weight="bold", color="#133964",
                    bbox=dict(boxstyle="round,pad=.15", fc="white", ec="none", alpha=.93))
    ax.set_xticks(x, [f"{day}\nn = {n:,}" for day, n in levels.Users.items()])
    ax.set_ylabel("VTD per eligible user")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e3e9ef")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5)
    ax.margins(y=.13)
    ax.legend(handles=[gains, losses, mean, median], ncol=4, loc="lower left",
              bbox_to_anchor=(0, 1), frameon=False)
    display(fig)
    plt.close(fig)


def thresholds(obs,ab):
    """Vary only the C support threshold and retain the 500-user rule for A.

    Return signed and peak-constrained D360 values for borealis hold and
    dune increment. Threshold changes can also change the anchor day."""
    a=qualified(ab).query("market=='A'").set_index(["segment","horizon_days"]).vtd
    rows=[]
    for name in ["borealis","dune"]:
        s="segment_"+name
        for k in [500,490,450]:
            g=obs[(obs.segment==s)&(obs.ftd_count>=k)].sort_values("horizon_days")
            last=g.iloc[-1]
            raw=last.observed_vtd
            if name=="dune":
                raw+=a[s,360]-a[s,last.horizon_days]
            rows.append((name,k,last.horizon_days,last.ftd_count,last.observed_vtd,raw,
                         max(0,raw,g.observed_vtd.max())))
    return pd.DataFrame(rows,columns=["Segment","FTD rule","Day","Users","Anchor","D360 raw","D360 joined"])


def panel(d):
    """Align qualified A/B values with supported C means and original counts by segment and day."""
    g=d[["segment","horizon_days","A_vtd","B_vtd","ftd_count"]].copy()
    g.columns=["segment","horizon_days","A","B","C_n"]
    g["C"]=d.observed_vtd.where(d.supported)
    return g


def decision_flow(d, support):
    """Trace every position through the reviewed policy, counting each target once."""
    from IPython.display import display
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    keys = ["segment", "horizon_days"]
    rows = d.merge(support[keys + ["transfer_candidate", "A_transfer"]], on=keys,
                   validate="one_to_one")
    assert len(rows) == len(d) == len(support)
    history = rows.supported
    forecast = ~history & rows.baseline_vtd.notna()
    unanchored = ~rows.groupby("segment").supported.transform("any")
    matched = rows.transfer_candidate
    chosen = rows.source.eq("A increment")
    withheld = rows.recommended_vtd.isna()
    assert (forecast == (~history & ~unanchored)).all()
    assert (matched <= forecast).all() and (chosen <= rows.A_transfer).all()
    assert (withheld == ~(history | chosen)).all()
    missed = matched & withheld
    unmatched = forecast & ~matched
    external = unanchored & (rows.A_eligible | rows.B_eligible)

    def split(mask):
        """Show how the positions in this branch split across segments."""
        counts = rows.loc[mask].groupby("segment").size()
        return " · ".join(f"{s[8:].title()} {n}" for s, n in counts.items())

    fig, ax = plt.subplots(figsize=(12, 5.6))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 12), ylim=(0, 5.6))
    ax.axis("off")
    ink, line = "#16364f", "#8195a7"
    neutral, green, sand = "#e9f0f7", "#d9efe7", "#fbead4"

    def box(left, right, top, bottom, title, note="", fill=neutral, text=ink):
        """Place a labelled stage above its child groups."""
        x, y = (left + right) / 2, (top + bottom) / 2
        ax.add_patch(FancyBboxPatch((left, bottom), right-left, top-bottom,
                     boxstyle="round,pad=0,rounding_size=.07", lw=0, fc=fill))
        ax.text(x, y + (.14 if note else 0), title, ha="center", va="center",
                fontsize=11.5, weight="bold", color=text)
        if note:
            ax.text(x, y-.15, note, ha="center", va="center", fontsize=9.7, color=text)

    def down(x, start, end):
        ax.annotate("", xy=(x, end), xytext=(x, start),
                    arrowprops=dict(arrowstyle="-|>", color=line, lw=1.2, shrinkA=1, shrinkB=1))

    box(.08, 11.92, 5.54, 5.04, f"{len(rows)} positions across Market C", fill=ink, text="white")
    for x in (1.21, 7.2):
        down(x, 5.04, 4.79)
    box(.08, 2.34, 4.79, 4.23, f"{history.sum()} supported in C", fill=green)
    box(2.46, 11.92, 4.79, 4.23, f"{(~history).sum()} below 500 eligible users")
    for x in (5.79, 10.58):
        down(x, 4.23, 3.97)
    box(2.46, 9.12, 3.97, 3.39, f"{forecast.sum()} V1 forecasts with a supported C anchor")
    box(9.24, 11.92, 3.97, 3.39, f"{unanchored.sum()} without a C anchor")
    for x in (4.55, 8.05, 10.58):
        down(x, 3.39, 3.12)
    box(2.46, 6.84, 3.12, 2.45, f"{matched.sum()} matched targets", "Same reference at both endpoints")
    box(6.96, 9.12, 3.12, 2.45, f"{unmatched.sum()} unmatched", "No matching A or B")
    box(9.24, 11.92, 3.12, 2.45, f"{external.sum()} with eligible A or B",
        f"{(unanchored & ~external).sum()} with neither")
    for x in (3.55, 5.79, 8.05, 10.58):
        down(x, 2.45, 2.19)
    down(1.21, 4.23, 2.19)
    box(.08, 2.34, 2.19, 1.21, f"{history.sum()} retained", "Signed C means", green)
    box(2.46, 4.66, 2.19, 1.21, f"{chosen.sum()} A increments", split(chosen), green)
    box(4.78, 6.84, 2.19, 1.21, f"{missed.sum()} withheld", "Borealis · weak transfer", sand)
    box(6.96, 9.12, 2.19, 1.21, f"{unmatched.sum()} withheld", "Weak local evidence", sand)
    box(9.24, 11.92, 2.19, 1.21, f"{unanchored.sum()} withheld", "No local calibration", sand)
    for x in (1.21, 3.55, 5.79, 8.05, 10.58):
        down(x, 1.21, .94)
    box(.08, 4.66, .94, .08, f"{(~withheld).sum()} recommended in V2",
        f"{history.sum()} observed + {chosen.sum()} forecasts", "#166452", "white")
    box(4.78, 11.92, .94, .08, f"{withheld.sum()} withheld in V2",
        f"{(forecast & withheld).sum()} V1 forecasts + {unanchored.sum()} positions without a supported C anchor",
        "#795027", "white")
    display(fig)
    plt.close(fig)


def decisions(d):
    """Pair observed and recommended endpoints with the rationale for each reviewed policy."""
    reasons = {
        "aurora": "A vs B increment MAE 7.60 vs 26.04. B stops at D210.",
        "borealis": "A trails Joined Hold (10.96 vs 7.99). B never qualifies.",
        "cobalt": "A stops at D60. B lacks this segment. One user drives 66.66% of D150 losses.",
        "dune": "A vs B increment MAE 2.55 vs 10.49. Recent growth is concentrated.",
        "ember": "393 users. A and B differ at D360 (23.15 vs 31.38).",
        "fjord": "361 users. Only B qualifies. Its final month jumps from 67.96 to 147.19.",
        "grove": "71 users. No market meets the threshold.",
        "harbor": "19 users. Every mean can flip sign with one omission. Only B qualifies, to D270.",
    }
    rows = []
    for segment, group in d.groupby("segment"):
        name = segment.removeprefix("segment_")
        history = group.loc[group.supported, "horizon_days"]
        end = group.loc[group.recommended_vtd.notna(), "horizon_days"]
        strategy = "Observed only" if len(history) else "Withhold"
        if len(end) > len(history):
            strategy = group.loc[~group.supported & group.recommended_vtd.notna(), "source"].unique().item()
        rows.append((name, f"D{history.max()}" if len(history) else "—", strategy,
                     f"D{end.max()}" if len(end) else "—", reasons[name]))
    return pd.DataFrame(rows, columns=["Segment", "C through", "V2 strategy", "V2 through",
                                       "Key evidence"]).set_index("Segment")


def scenario_coverage(d):
    """Count each segment and horizon once across the two parallel ember views."""
    views = d[["extended_ember_A", "extended_ember_B"]]
    kept = d.recommended_vtd.notna()
    assert not d.duplicated(["segment", "horizon_days"]).any()
    assert views.notna().all(axis=1).equals(views.notna().any(axis=1))
    for values in views.values.T:
        np.testing.assert_allclose(values[kept], d.loc[kept, "recommended_vtd"])
    other = d.segment.ne("segment_ember")
    assert views.iloc[:, 0][other].equals(views.iloc[:, 1][other])

    # Extensions use a C starting value. External levels have no local calibration.
    coverage = pd.DataFrame({
        "V2 kept": kept,
        "Extensions": d.evidence.eq("Model extension"),
        "External only": d.evidence.eq("External only"),
        "Withheld": views.isna().all(axis=1),
    })
    assert coverage.sum(axis=1).eq(1).all()
    coverage["V3 shown"] = views.notna().all(axis=1)
    table = coverage.groupby(d.segment).sum()
    table.index = table.index.str.removeprefix("segment_").rename("Segment")
    table.loc["Total"] = table.sum()
    table["Scenario assumption"] = pd.Series({
        "aurora": "Add A’s projected gains after D240.",
        "borealis": "Hold the signed D150 mean through D360.",
        "cobalt": "Hold the signed D150 mean through D360.",
        "dune": "Keep V2 through D360. Compare other paths separately.",
        "ember": "Show A and B in separate views through D360.",
        "fjord": "Show B through D360.",
        "grove": "No market qualifies at any horizon.",
        "harbor": "Show B through D270. Leave D300–360 blank.",
        "Total": "V3 shown = V2 kept + extensions + external only",
    })
    assert table.notna().all().all()
    return table


def _check_series(frame, field, expected):
    """Report the first differing segment, day and value, including misplaced blanks."""
    expected = pd.Series(expected, index=frame.index, dtype=float)
    actual = frame[field].astype(float)
    bad = ~np.isclose(actual, expected, rtol=1e-10, atol=1e-9, equal_nan=True)
    if bad.any():
        key = frame.index[np.flatnonzero(bad)[0]]
        segment, day = key if isinstance(key, tuple) else (frame.segment.iloc[0], key)
        raise AssertionError(f"{field} | {segment} D{day} | expected {expected.at[key]}, "
                             f"got {actual.at[key]}")


def _check_observations(grid, users):
    """Mask every immature field and reconstruct means from signed totals, including zeros."""
    masked = users.copy()
    for t in HORIZONS:
        col = f"vtd_d{t}"
        masked.loc[users.days_observed < t, col] = np.nan
        values = masked[col]
        groups = masked.segment
        n = values.groupby(groups).count()
        gains = values.clip(lower=0).groupby(groups).sum()
        losses = values.clip(upper=0).groupby(groups).sum()
        means = (gains + losses) / n.where(n > 0)
        rows = grid.loc[grid.index.get_level_values("horizon_days") == t]
        _check_series(rows, "ftd_count", rows.index.get_level_values(0).map(n))
        _check_series(rows, "observed_vtd", rows.index.get_level_values(0).map(means))
        _check_series(rows, "supported", rows.ftd_count.ge(500))
    # Re-run the actual estimator with the excluded fields erased.
    masked_obs = observations(masked).set_index(["segment", "horizon_days"])
    for field in ["ftd_count", "observed_vtd"]:
        _check_series(grid, field, masked_obs[field])


def _check_curves(segment, g, refs, projected):
    """Reconstruct this snapshot's approved rules without calling the production estimators."""
    name = segment.removeprefix("segment_")
    y = g.loc[g.ftd_count.ge(500), "observed_vtd"]
    dates = g.index
    def empty():
        return pd.Series(np.nan, index=dates)

    baseline, recommendation = empty(), y.reindex(dates)
    growth, bridge, slope, recent, alternative, hold = [empty() for _ in range(6)]
    if len(y) >= 4:
        # scipy regression cross-checks the least-squares design used by V1.
        hist = y.expanding().max()
        fit = linregress(hist.index, hist)
        future = dates[dates > y.index[-1]]
        baseline.loc[y.index] = hist
        baseline.loc[future] = np.maximum(hist.max(), np.maximum(0, fit.intercept + fit.slope * future))
    _check_series(g, "baseline_vtd", baseline)

    if name in ("aurora", "dune"):
        h, end = (180, 240) if name == "aurora" else (210, 360)
        ref = refs.loc["A", segment]
        targets = dates[(dates > h) & (dates <= end)]
        gain = ref.loc[targets] - ref.at[h]
        recommendation.loc[targets] = (y.at[h] + gain).clip(lower=max(0, y.max())).cummax()
        alternative.loc[targets] = y.at[h] * ref.loc[targets] / ref.at[h]
    _check_series(g, "recommended_vtd", recommendation)

    extended = recommendation.copy()
    if name == "aurora":
        tail = dates[dates > end]
        start = recommendation.at[end]
        projected_a = projected.loc["A", segment].loc[tail]
        extended.loc[tail] = start + (projected_a - ref.at[end])
        alternative.loc[tail] = start
        bridge.loc[tail] = start * projected_a / ref.at[end]
        slope.loc[tail] = start + linregress(y.index, y).slope * (tail - end)
        growth.loc[targets] = alternative.loc[targets]
        growth.loc[tail] = y.at[h] * projected_a / ref.at[h]
    elif name == "dune":
        fit = linregress(hist.tail(4).index, hist.tail(4))
        recent.loc[targets] = np.maximum(y.max(), fit.intercept + fit.slope * targets)
    elif name in ("borealis", "cobalt"):
        hold.loc[dates > 150] = y.at[150]
        extended = recommendation.combine_first(hold)
    elif name in ("ember", "fjord", "harbor"):
        market = "A" if name == "ember" else "B"
        extended = refs.loc[market, segment].reindex(dates)
        if name == "ember":
            alternative = refs.loc["B", segment].reindex(dates)

    other = alternative if name == "ember" else extended
    for field, values in {
        "extended_vtd": extended, "extended_ember_A": extended, "extended_ember_B": other,
        "raw_hold_vtd": hold, "alternative_vtd": alternative, "factor_path": growth,
        "bridge_factor_vtd": bridge, "local_slope_vtd": slope, "local_recent4_vtd": recent,
    }.items():
        _check_series(g, field, values)
    for field, values in [("planning_vtd", recommendation), ("extended_plan_A", extended),
                          ("extended_plan_B", other), ("extended_planning_vtd", extended)]:
        _check_series(g, field, values.expanding().max().where(values.notna()))


def verify(d, users, ab):
    """Fail before export on a discrepancy and report checks for the supplied snapshot."""
    validate_inputs(users, ab)
    assert len(users) == 15338 and users.segment.nunique() == 8
    assert np.isfinite(users[[f"vtd_d{t}" for t in HORIZONS]]).all().all()
    grid = d.set_index(["segment", "horizon_days"]).sort_index()
    assert grid.index.is_unique, "Duplicate segment and horizon"
    expected = pd.MultiIndex.from_product([sorted(users.segment.unique()), HORIZONS])
    assert grid.index.equals(expected), "Unexpected segment or horizon"
    assert d.reason.fillna("").str.strip().ne("").all()
    _check_observations(grid, users)
    key = ["market", "segment", "horizon_days"]
    valid = ab.loc[np.isfinite(ab.vtd)].set_index(key).sort_index()
    refs = valid.loc[valid.value_type.eq("observed") & valid.ftd_count.ge(500), "vtd"]
    projected = valid.loc[valid.value_type.eq("extrapolated"), "vtd"]
    for segment in grid.index.unique("segment"):
        g = grid.loc[segment].assign(segment=segment)
        _check_curves(segment, g, refs, projected)

    totals = scenario_coverage(d).loc["Total"]
    assert totals.iloc[:5].tolist() == [50, 18, 48, 20, 116]
    assert d.baseline_vtd.count() == 68 and d.supported.sum() == 43
    last = grid.xs(360, level="horizon_days")
    assert last.recommended_vtd.dropna().round(2).to_dict() == {"segment_dune": 44.38}
    assert round(last.at["segment_aurora", "extended_vtd"], 2) == 49.76
    assert round(last.at["segment_dune", "local_recent4_vtd"], 2) == 58.35
    checks = {
        "Input integrity": f"{len(users):,} unique C users and complete reference keys",
        "Observation eligibility": f"{len(grid)} positions, masked inputs and signed totals",
        "V1 baseline": "68 values from a separate regression implementation",
        "V2 recommendations": "43 signed means and 7 observed increments",
        "V3 extensions": "4 projected increments and 14 signed holds",
        "External comparisons": "48 positions across both ember views",
        "Alternative scenarios": "Multipliers, flat continuation and local trends",
        "Planning": "3 running-maximum matrices with gaps preserved",
    }
    return pd.Series(checks, name="Scope").rename_axis("Check").to_frame().assign(Status="PASS")


MATRIX_FIELDS = ("baseline_vtd", "recommended_vtd", "planning_vtd", "extended_ember_A",
                 "extended_ember_B", "extended_plan_A", "extended_plan_B")


def verify_exports(d, folder):
    """Read every CSV back and compare its keys, blanks and contents with the decision table."""
    saved = pd.read_csv(folder / "comparison.csv")
    # CSV represents empty text and missing text as the same blank field.
    expected = d.reset_index(drop=True).replace("", np.nan)
    pd.testing.assert_frame_equal(saved, expected, check_dtype=False, check_exact=True,
                                  obj="comparison.csv")
    for field in MATRIX_FIELDS:
        path = folder / f"{field}.csv"
        matrix = pd.read_csv(path, index_col="segment")
        wide = saved.set_index(["segment", "horizon_days"])[field].unstack().add_prefix("D")
        pd.testing.assert_frame_equal(matrix, wide, check_names=False, check_exact=True, obj=path.name)
    return f"PASS — Read back all {1 + len(MATRIX_FIELDS)} CSV files. The decision table and seven matrices agree."


STAGES = ["projection", "joined", "max_anchor", "max_joined"]
KEY = ["segment","cutoff","target"]


def fold(c, refs, targets):
    """Predict one C training prefix across later targets, recording unavailable methods and reasons."""
    h = c.index[-1]
    anchor, peak = c.at[h], c.max()
    assert c.notna().all() and len(c)>=4 and targets[0]>h
    rows = []
    for t in targets:
        def add(name, raw=np.nan, alt=None, reason="ok", ref_end=None):
            rows.append(dict(cutoff=h,target=t,lead=t-h,model=name,reason=reason,
                             slope_last_day=ref_end,anchor=anchor,peak=peak,
                             projection=raw,max_anchor=raw if alt is None else alt))

        # Diagnostic no-growth benchmark, always available on the same grid.
        add("Hold",anchor,peak)
        for suffix,n in [("",len(c)),(" 4",4)]:
            for name,y in [("Raw",c),("Cummax",c.cummax())]:
                a,b = line(y.tail(n))
                add("Local "+name+suffix,a+b*t)
        for m in "AB":
            hist = refs.loc[:h,m].dropna()
            for suffix,n in [("",len(hist)),(" 4",4)]:
                name = m+" Slope"+suffix
                if len(hist)<4:
                    add(name,reason="under_4_ref_points")
                else:
                    # Stale histories are identifiable, never supplemented by projections.
                    _,b = line(hist.tail(n))
                    add(name,anchor+b*(t-h),peak+b*(t-h),ref_end=hist.index[-1])
            start,end = refs.at[h,m],refs.at[t,m]
            if pd.isna(end):
                for method in ("Direct","Increment","Factor"):
                    add(m+" "+method,reason="no_ref_target")
                continue
            add(m+" Direct",end)
            if pd.isna(start):
                for method in ("Increment","Factor"):
                    add(m+" "+method,reason="no_ref_anchor")
                continue
            add(m+" Increment",anchor+end-start,peak+end-start)
            if min(start,end)<=0:
                add(m+" Factor",reason="nonpositive_ref")
            elif anchor<=0:
                # Only the max-anchor sensitivity is defined here.
                add(m+" Factor",alt=peak*end/start if peak>0 else np.nan,reason="nonpositive_C")
            else:
                add(m+" Factor",anchor*end/start,peak*end/start)
    f = pd.DataFrame(rows)
    for source,dest in zip(STAGES[::2],STAGES[1::2]):
        f[dest] = f[source].clip(lower=max(0,peak)).groupby(f.model).cummax()
    return f


def evaluate(d):
    """Combine monthly folds and attach actual outcomes only after computing each forecast."""
    rows = []
    for seg,g in d.groupby("segment"):
        g = g.set_index("horizon_days").sort_index()
        days = [k for k in g.C.dropna().index if k%30==0]
        for i,h in enumerate(days[:-1]):
            x = fold(g.C.loc[:h].dropna(),g[["A","B"]],days[i+1:])
            rows.append(x.assign(segment=seg,actual=x.target.map(g.C),ftd=x.target.map(g.C_n)))
    s = pd.concat(rows,ignore_index=True)
    assert not s.duplicated(KEY+["model"]).any() and s.ftd.ge(500).all()
    assert s.projection.notna().equals(s.reason.eq("ok"))
    return s


def method_losses(panel_data):
    """Return absolute errors on a common segment, cutoff and target grid.

    The pre-join Hold forecast is the signed C anchor. All other columns
    use the joined forecast. Missing reference pairs stay missing.
    """
    folds = evaluate(panel_data)
    losses = folds.assign(error=(folds.joined - folds.actual).abs()).pivot(
        index=KEY, columns="model", values="error")
    hold = folds.loc[folds.model.eq("Hold")].set_index(KEY)
    losses["Signed Hold"] = (hold.anchor - hold.actual).abs()
    return losses.rename(columns={
        "Hold": "Joined Hold", "Local Cummax": "V1 Baseline",
        "Local Cummax 4": "Recent 4", "A Factor": "A Growth Factor",
        "B Factor": "B Growth Factor",
    })


def overall_mae(losses):
    """Compare only complete grids, labelling partial coverage with its pair count."""
    methods = ["V1 Baseline", "Recent 4", "Signed Hold", "Joined Hold",
               "A Growth Factor", "A Increment", "B Increment"]
    columns = {}
    for segment, group in losses[methods].groupby(level="segment"):
        total = len(group)
        scores = {"Backtest pairs": str(total)}
        for name, values in group.items():
            count = values.count()
            if count == total:
                scores[name] = f"{values.mean():.2f}"
            elif count:
                scores[name] = f"Limited ({count}/{total})"
            else:
                scores[name] = "—"
        columns[segment.removeprefix("segment_")] = scores
    return pd.DataFrame(columns)


MODELS = ["B0", "C hold", "Bridge hold", "C slope", "A extrapolation"]


def factor_bridge(c, a, targets):
    """Simulate a ratio bridge by refitting A before its cutoff and projecting to later targets."""
    h, r = c.index[-1], a.index[-1]
    assert h < r < targets[0] and min(c.at[h],a.at[h])>0
    assert a.is_monotonic_increasing and c.notna().all()
    assert c.index.equals(a.loc[:h].index)
    intercept,b = line(c.cummax())
    _,slope = line(c)
    alpha,beta = line(a)
    bridge = c.at[h]*a.at[r]/a.at[h]
    assert bridge >= c.at[h]
    peaks = dict.fromkeys(MODELS,c.max())
    for name in MODELS[2:]:
        peaks[name] = max(peaks[name],bridge)
    ref = a.at[r]
    for t in targets:
        ref = max(ref,0,alpha+beta*t)
        predictions = [intercept+b*t,c.at[h],bridge,bridge+slope*(t-r),bridge*ref/a.at[r]]
        for name,p in zip(MODELS,predictions,strict=True):
            peaks[name]=max(peaks[name],0,p)
            yield dict(cutoff=h,ref_end=r,gap=r-h,target=t,extension=t-r,model=name,
                       anchor=c.at[h],bridge=bridge,c_slope=slope,ref_prediction=ref,
                       projection=p,joined=peaks[name])


def bridge_tests(d):
    """Score historical aurora ratio bridges for 30- and 60-day reference advantages."""
    rows=[]
    for gap in [60,30]:
        for h in range(30,180-gap,30):
            r=h+gap
            rows.extend(factor_bridge(d.loc[:h,"C"],d.loc[:r,"A"],list(range(r+30,181,30))))
    # Score only after all forecasts are frozen. Include intermediate error diagnostics.
    s=pd.DataFrame(rows)
    s["actual"]=s.target.map(d.C)
    s["bridge_actual"]=s.ref_end.map(d.C)
    s["bridge_error"]=s.bridge-s.bridge_actual
    s["ref_actual"]=s.target.map(d.A)
    for stage in ["projection","joined"]:
        s[stage+"_error"]=s[stage]-s.actual
    s["change_error"]=s.projection_error-s.bridge_error
    s.loc[s.model.isin(MODELS[:2]),"change_error"]=np.nan
    return s


SIZES = [20,50,100,200,300]
REPS = 1000
SEED = 20261220


def simulate(seg,u,g):
    """Yield transfer errors for subsamples of a supported C anchor without replacement.

    Reuse the same seeded draws for each later target and reference market.
    These unjoined estimates isolate sampling noise, not cohort differences."""
    # One set of draws per cutoff and size, shared by all later targets and both references.
    days = [k for k in g.C.dropna().index if k%30==0]
    for i,h in enumerate(days[:-1]):
        x = u.loc[u.days_observed>=h,f"vtd_d{h}"].to_numpy()
        for n in SIZES:
            rng = np.random.default_rng([SEED,int(u.index.size),h,n])
            draws = np.array([rng.choice(x,n,replace=False).mean() for _ in range(REPS)])
            stats = dict(segment=seg,cutoff=h,n=n,N=len(x),anchor=x.mean(),
                         se=x.std(ddof=1)*np.sqrt(1/n-1/len(x)),sim_sd=draws.std(ddof=1),
                         mean_draw=draws.mean(),sign_flip=np.mean(draws*x.mean()<0))
            # Monte Carlo uncertainty: later targets share the same cutoff draws.
            mc = {}
            for m in "AB":
                losses = [abs(draws+g.at[t,m]-g.at[h,m]-g.at[t,"C"])
                          for t in days[i+1:] if np.isfinite([g.at[t,m],g.at[h,m]]).all()]
                if losses:
                    mc[m] = np.sum(losses,axis=0).var(ddof=1)/REPS
            for t in days[i+1:]:
                real = g.at[t,"C"]
                hold = abs(draws-real)
                yield dict(**stats,target=t,model="Hold",valid=REPS,mae=hold.mean(),
                           full_ae=abs(x.mean()-real),p90_ae=np.quantile(hold,.9))
                for m in "AB":
                    a,b = g.at[h,m],g.at[t,m]
                    if not np.isfinite([a,b]).all():
                        continue
                    # Factor comparisons are conditional on positive sampled anchors.
                    for method in ["Increment","Factor"]:
                        inc = method=="Increment"
                        v = draws if inc else draws[draws>0]
                        assert min(a,b)>0
                        err = abs((v+(b-a) if inc else v*b/a)-real)
                        full = x.mean()+(b-a) if inc else x.mean()*b/a if x.mean()>0 else np.nan
                        yield dict(**stats,target=t,model=m+" "+method,valid=len(v),mc_var_sum=mc[m] if inc else np.nan,
                                   mae=err.mean() if len(v) else np.nan,full_ae=abs(full-real),
                                   p90_ae=np.quantile(err,.9) if len(v) else np.nan,
                                   direct_ae=abs(b-real),paired_hold=abs(v-real).mean() if len(v) else np.nan)


def composition(users,obs):
    """Split adjacent mean changes into membership effects and growth among users at both days."""
    rows=[]
    for s,g in obs[obs.ftd_count>=500].groupby("segment"):
        y=g.set_index("horizon_days").observed_vtd
        for h,t in zip(y.index,y.index[1:]):
            same=users.loc[(users.segment==s)&(users.days_observed>=t)]
            earlier=same[f"vtd_d{h}"].mean()
            mix=earlier-y[h]
            growth=y[t]-earlier
            rows.append((s,h,t,mix,growth,y[t]-y[h],growth*(y[t]-y[h])<0))
    return pd.DataFrame(rows,columns=["segment","start","end","mix","growth","change","opposite"])


def history_cases(users,obs):
    """Compare original, fixed-cohort and retrospective sign-changing user exclusions at D360."""
    rows=[]
    for s,g in obs[obs.ftd_count>=500].groupby("segment"):
        last=g.horizon_days.max()
        u=users[users.segment==s]
        x=pd.DataFrame({t:u[f"vtd_d{t}"].where(u.days_observed>=t) for t in g.horizon_days})
        cases={"All":x,"Fixed IDs":x.loc[u.days_observed>=last]}
        if s=="segment_cobalt":
            # Identify users capable of reversing a supported mean on their own.
            omitted=(x.sum()-x)/(x.count()-1)
            cases["Omit sign changers"]=x.loc[~omitted.mul(x.mean()).lt(0).any(axis=1)]
        for case,frame in cases.items():
            assert frame.count().min()>=500
            y=frame.mean()
            a,b=line(y)
            m,n=line(y.cummax())
            rows.append((s,case,b,n,a+b*360,m+n*360,max(y.max(),0,a+b*360),max(y.max(),0,m+n*360)))
    return pd.DataFrame(rows,columns=["segment","history","slope","max slope","raw","cummax","raw joined","max joined"])


def rollback(users,obs):
    """Move observed ages back 30 days and score users newly mature at the next horizon."""
    rows=[]
    for s,g in users.groupby("segment"):
        past_age=g.days_observed-30
        for h in [30,60,90]:
            if (past_age>=h).sum()<500:
                continue
            target=g.loc[past_age.between(h,h+29),f"vtd_d{h+30}"]
            if target.empty:
                continue
            days=sorted(obs.loc[obs.horizon_days<=h,"horizon_days"].unique())
            for fixed in (False,True):
                y=pd.Series({t:g.loc[past_age>=(h if fixed else t),f"vtd_d{t}"].mean() for t in days})
                for method,x in [("Raw",y),("Cummax",y.cummax())]:
                    a,b=line(x)
                    pred=a+b*(h+30)
                    rows.append((s,h,len(target),"Fixed" if fixed else "Dynamic",method,
                                 abs(pred-target.mean()),abs(max(0,x.max(),pred)-target.mean())))
    return pd.DataFrame(rows,columns=["segment","cutoff","n","cohort","input","linear","joined"])


def gains(d):
    """Compare proposed A increments with earlier observed changes at the same forecast distance."""
    rows=[]
    for s,g in d[d.source=="A increment"].groupby("segment"):
        ref=d[d.segment==s].set_index("horizon_days").A_vtd
        days=d.loc[(d.segment==s)&d.supported&(d.horizon_days%30==0),"horizon_days"]
        for r in g.itertuples():
            lead=int(r.horizon_days-r.anchor_day)
            prior=[ref[t+lead]-ref[t] for t in days if t+lead in days.values]
            inc=ref[r.horizon_days]-ref[r.anchor_day]
            rows.append((s,r.horizon_days,lead,len(prior),min(prior),max(prior),inc,not min(prior)<=inc<=max(prior)))
    return pd.DataFrame(rows,columns=["segment","target","lead","pairs","min","max","A gain","outside"])
