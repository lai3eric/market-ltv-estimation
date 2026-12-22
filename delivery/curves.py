"""Market C analysis. Reads only the two supplied extracts and the reviewed decision table."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap
from IPython.display import display

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
KEY = ["segment","cutoff","target","model"]
TRANSFER = ["segment_aurora","segment_dune"]


HORIZONS = (7, 14, 20, 30, 40, 50, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360)


def validate_inputs(users, ab):
    """Check the supplied schema and row grain before counting eligible users."""
    types = pd.api.types
    for frame, labels in [(users, ["user_id", "segment"]), (ab, ["market", "segment"])]:
        for col in labels:
            if frame[col].isna().any() or not types.is_string_dtype(frame[col]):
                raise ValueError(f"Expected complete string identifiers in {col}")
    if not users.user_id.is_unique:
        raise ValueError("Duplicate Market C user IDs")
    days = users.days_observed
    if not types.is_integer_dtype(days) or days.isna().any() or days.lt(0).any():
        raise ValueError("days_observed must contain non-negative integers")

    expected = {f"vtd_d{day}" for day in HORIZONS}
    if not users.columns.is_unique or set(users.filter(regex="^vtd_d")) != expected:
        raise ValueError("Market C must contain each of the 17 specified horizons once")
    for frame, cols in [(users, expected), (ab, ["vtd", "ftd_count"])]:
        for col in cols:
            if not types.is_numeric_dtype(frame[col]) or types.is_bool_dtype(frame[col]):
                raise ValueError(f"Expected a numeric column for {col}")

    # Missing reference outcomes are allowed. The corresponding keys must still exist.
    if not types.is_integer_dtype(ab.horizon_days) or ab.horizon_days.isna().any():
        raise ValueError("Reference horizons must be complete integer days")
    if set(ab.market) != {"A", "B"} or not ab.groupby("market").segment.nunique().eq(8).all():
        raise ValueError("Expected eight segments per reference market")
    for key, group in ab.groupby(["market", "segment"]):
        if sorted(group.horizon_days) != list(HORIZONS):
            raise ValueError(f"Missing, duplicate or unexpected reference horizon for {key}")
    if not ab.value_type.dropna().isin(["observed", "extrapolated"]).all() or not ab.vtd.isna().equals(ab.value_type.isna()):
        raise ValueError("Reference VTD and value_type must be present or missing together")


def load_inputs():
    """Read the two supplied Parquet extracts and check their primary keys.

    Returns
    -------
    users, ab : tuple of pandas.DataFrame
        One row per C user and one per supplied A/B market, segment and day.
        Reference support and C maturity are evaluated separately."""
    users = pd.read_parquet(ROOT/"market_c_user_level.parquet")
    ab = pd.read_parquet(ROOT/"markets_ab_reference_curves.parquet")
    validate_inputs(users, ab)
    return users, ab


def observations(users):
    """Reconstruct signed Market C means and FTD counts for every segment and day.

    Parameters
    ----------
    users : pandas.DataFrame
        Unique user records with segment, days_observed and vtd_dN fields.

    Returns
    -------
    pandas.DataFrame
        One row per segment and horizon. Only users observed for at least N
        days contribute to DN. Retain zeros and losses. An empty group has
        count zero and a missing mean. Apply the 500-user rule downstream."""
    assert users.user_id.is_unique and users.days_observed.notna().all()
    days = sorted(int(c[5:]) for c in users if c.startswith("vtd_d"))
    rows = []
    for segment, group in users.groupby("segment"):
        for day in days:
            x = group.loc[group.days_observed >= day, f"vtd_d{day}"]
            assert np.isfinite(x).all()
            rows.append((segment, day, len(x), x.mean()))
    obs = pd.DataFrame(rows, columns=["segment","horizon_days","ftd_count","observed_vtd"])

    return obs

def estimate(group, method):
    """Fit an equal-weight linear trend to supported history for one C segment.

    Parameters
    ----------
    group : pandas.DataFrame
        Observations for a single segment, including unsupported horizons.
    method : str
        A uses signed history. B fits the running maximum of that history.

    Returns
    -------
    tuple
        A per-day table of intermediate and joined values and a fit summary.
        At least four days with 500 or more users are required. Only projected
        values receive a zero floor before the final running maximum."""
    t = group.sort_values("horizon_days").reset_index(drop=True).copy()
    t["method"] = method
    ok = t.ftd_count >= 500
    n = int(ok.sum())
    assert ok.equals(pd.Series(np.arange(len(t)) < n))
    t["supported"] = ok
    t["fit_input"] = t.observed_vtd.where(ok)
    if method == "B":
        t["fit_input"] = t.fit_input.cummax()
    t["history_delta"] = t.fit_input - t.observed_vtd
    for col in ["ols_line","projection","after_floor","floor_delta","joined","join_delta"]:
        t[col] = np.nan
    record = dict(segment=t.segment.iloc[0], method=method, points=n,
                  status="fit" if n >= 4 else "insufficient_history")
    if n < 4:
        return t,record
    x = t.loc[ok,"horizon_days"].to_numpy(float)
    y = t.loc[ok,"fit_input"].to_numpy(float)
    # Equal weight per horizon. Actual days, not the ordinal positions.
    design = np.column_stack([np.ones(n), x])
    intercept, slope = np.linalg.lstsq(design, y, rcond=None)[0]
    t["ols_line"] = intercept + slope*t.horizon_days
    t["projection"] = t.ols_line.where(~ok)
    t["after_floor"] = t.projection.clip(lower=0)
    t["floor_delta"] = t.after_floor - t.projection
    # Apply the same final constraint to both arms to isolate pre-fit treatment.
    combined = t.fit_input.where(ok,t.after_floor)
    t["joined"] = combined.cummax()
    t["join_delta"] = t.joined - combined
    assert t.joined.is_monotonic_increasing and (t.joined[~ok] >= 0).all()
    assert t.loc[ok,"projection"].isna().all() and t.loc[~ok,"fit_input"].isna().all()
    if method == "B":
        assert slope >= -1e-12
    end = t.iloc[-1]
    record.update(last_day=int(x[-1]), slope=slope, intercept=intercept,
                  forecast_days=len(t)-n, floored_days=int((t.floor_delta>0).sum()),
                  lifted_tail_days=int((t.join_delta[~ok]>0).sum()),
                  **{f"{c}_360":end[c] for c in ["projection","after_floor","joined"]})
    return t,record

def eligible(r):
    """Check that a reference value is finite, observed and supported by at least 500 users."""
    return r.value_type=="observed" and pd.notna(r.ftd_count) and r.ftd_count>=500 and np.isfinite(r.vtd)


def decide(group, rule, refs, users):
    """Apply one segment’s policy to C observations and eligible A/B references.

    Return signed recommendations, baseline and planning values, source
    labels and leave-one-user-out ranges. Hold the rule fixed for omissions.
    Unsupported positions outside the transfer window remain blank."""
    tab,_ = estimate(group,"B")
    history = tab[tab.supported]
    h = history.horizon_days.max()
    assert (pd.isna(h) and pd.isna(rule.last_supported)) or h==rule.last_supported
    if rule.method!="none":
        assert len(history)>=4 and rule.reference=="A" and rule.method in ("factor","increment")
        a = history.observed_vtd.iloc[-1]
        r0 = refs.loc[(rule.reference,int(h))]
        assert eligible(r0) and (rule.method!="factor" or min(a,r0.vtd)>0)

    # Apply each omission to the complete signed history before recomputing peaks.
    paths=[]
    for day in history.horizon_days:
        x=users[f"vtd_d{day}"].where(users.days_observed>=day)
        n=x.count()-x.notna().to_numpy(dtype=int)
        assert n.min()>=500
        paths.append((x.sum()-x.fillna(0).to_numpy())/n)
    if paths:
        prior=np.maximum.reduce(paths)
    peak=-np.inf
    stopped=False
    rows=[]
    for k,row in enumerate(tab.itertuples()):
        t=row.horizon_days
        rec=dict(segment=row.segment,horizon_days=t,ftd_count=row.ftd_count,
                 observed_vtd=row.observed_vtd,supported=row.supported,
                 baseline_vtd=row.joined,recommended_vtd=np.nan,planning_vtd=np.nan,
                 source="Unavailable",reason=rule.unavailable_reason)
        # The realized mean and the forecast have different populations at low support.
        if row.ftd_count>1:
            y=users.loc[users.days_observed>=t,f"vtd_d{t}"]
            rec.update(observed_loo_min=(y.sum()-y.max())/(len(y)-1),
                       observed_loo_max=(y.sum()-y.min())/(len(y)-1))
        if row.segment=="segment_harbor" and t<=270:
            rec["reason"]="Only 19 C users; one deletion can flip the mean and B is uncalibrated"
        for market in "AB":
            if (market,t) in refs.index:
                r=refs.loc[(market,t)]
                rec[market+"_eligible"]=eligible(r)
                rec[market+"_vtd"]=r.vtd if eligible(r) else np.nan
            else:
                rec[market+"_eligible"]=False
                rec[market+"_vtd"]=np.nan
        if row.supported:
            value=row.observed_vtd
            loo=paths[k]
            rec.update(source="C observed",reason="Mature C users, FTD >= 500")
        elif rule.method!="none" and t<=rule.through_day:
            if stopped or not rec["A_eligible"]:
                stopped=True
                rec.update(reason="Missing eligible reference within transfer window")
                rows.append(rec)
                continue
            r=rec["A_vtd"]
            if rule.method=="factor":
                raw,alt=a*r/r0.vtd,paths[-1]*r/r0.vtd
                reason="A growth factor from D180; late acceleration, low confidence"
            else:
                raw,alt=a+(r-r0.vtd),paths[-1]+(r-r0.vtd)
                reason="A increment from last supported C horizon"
            value=max(peak,0,raw)
            prior=np.maximum(prior,np.maximum(0,alt))
            loo=prior
            rec.update(source="A "+rule.method,reason=reason,anchor_day=h,
                       anchor_vtd=a,ref_anchor_vtd=r0.vtd,unconstrained_vtd=raw)
        else:
            rows.append(rec)
            continue
        peak=max(peak,value)
        rec.update(recommended_vtd=value,planning_vtd=peak,recommended_loo_min=loo.min(),recommended_loo_max=loo.max())
        rows.append(rec)
    return pd.DataFrame(rows)

def extend(g, a):
    """Fill scenario columns for one segment without changing its recommendation.

    Use projected increments for aurora, signed holds for borealis and cobalt,
    and qualified external levels where allowed. Keep alternatives separate."""
    g = g.set_index("horizon_days").sort_index().copy()
    name = g.segment.iloc[0].removeprefix("segment_")
    y = g.loc[g.supported,"observed_vtd"]
    g["extended_vtd"] = g.recommended_vtd
    g["evidence"] = g.source.map({"C observed":"C observed","A factor":"A observed transfer",
                                   "A increment":"A observed transfer","Unavailable":"Unavailable"})
    g["extended_method"] = g.source
    g["limitation"] = g.reason
    g["alternative_method"] = ""
    for col in ["alternative_vtd","local_slope_vtd","ref_extrapolated_vtd","raw_hold_vtd"]:
        g[col] = np.nan
    if name=="aurora":
        # Published A projections are scenario inputs only, never validation labels.
        end = 240
        b = g.at[end,"recommended_vtd"]
        future = g.index[g.index>end]
        ref = a.loc[future]
        assert ref.value_type.eq("extrapolated").all() and np.isfinite(ref.vtd).all()
        assert g.at[end,"A_eligible"] and g.at[end,"A_vtd"]>0
        beta = np.polyfit(y.index,y,1)[0]
        g.loc[future,"ref_extrapolated_vtd"] = ref.vtd
        g.loc[future,"bridge_factor_vtd"] = b*ref.vtd/g.at[end,"A_vtd"]
        g.loc[future,"extended_vtd"] = b+(ref.vtd-g.at[end,"A_vtd"])
        g.loc[future,"extended_method"] = "A extrapolated increment"
        g.loc[future,"evidence"] = "Model extension"
        g.loc[future,"alternative_method"] = "Bridge hold"
        g.loc[future,"alternative_vtd"] = b
        g.loc[future,"local_slope_vtd"] = b+beta*(future-end)
        g.loc[future,"limitation"] = "Projected A increments after D240; no full-length validation"
    elif name in ("borealis","cobalt"):
        tail = ~g.supported
        g.loc[tail,"raw_hold_vtd"] = y.iloc[-1]
        g.loc[tail,"extended_vtd"] = y.iloc[-1]
        g.loc[tail,"extended_method"] = "Signed hold"
        g.loc[tail,"evidence"] = "Model extension"
        g.loc[tail,"limitation"] = "One deletion flips the anchor; planning constraint reverses the sign"
    elif name=="dune":
        h = y.index[-1]
        future = g.index[g.index>h]
        g.loc[future,"alternative_method"] = "A factor"
        g.loc[future,"alternative_vtd"] = y.iloc[-1]*g.loc[future,"A_vtd"]/g.at[h,"A_vtd"]
        # Last four points of the full running maximum, consistent with E05.
        fit = y.cummax().tail(4)
        g.loc[future,"local_recent4_vtd"] = np.maximum(y.max(),np.polyval(np.polyfit(fit.index,fit,1),future))
    elif name in ("ember","fjord","harbor"):
        # Ember's A and B are parallel views. The order is for display only.
        market = "A" if name=="ember" else "B"
        mask = g[market+"_eligible"]
        g.loc[mask,"extended_vtd"] = g.loc[mask,market+"_vtd"]
        g.loc[mask,"extended_method"] = market+" direct"
        g.loc[mask,"evidence"] = "External only"
        g.loc[mask,"limitation"] = {
            "ember":"A and B uncalibrated; neither preferred",
            "fjord":"No calibration; B jumps at D360",
            "harbor":"Only 19 users; B uncalibrated; no supported reference after D270"}[name]
        if name=="ember":
            assert g.B_eligible.all()
            g["alternative_method"] = "B direct"
            g["alternative_vtd"] = g.B_vtd
    else:
        assert name=="grove" and not (g.A_eligible | g.B_eligible).any()
    # Planning is a view, never a source. Preserve missing cells and signed external history.
    g["extended_planning_vtd"] = g.extended_vtd.cummax()
    g["planning_adjustment"] = g.extended_planning_vtd-g.extended_vtd
    g["scenario_only"] = g.recommended_vtd.isna() & g.extended_vtd.notna()
    return g.reset_index()

def build(users, ab, observed=None):
    """Construct the comparison table using the reviewed rules in policy.csv.

    Parameters
    ----------
    users, ab : pandas.DataFrame
        Market C user history and the supplied A/B curves.
    observed : pandas.DataFrame, optional
        Unmodified output of observations(users) for the same snapshot.

    Returns
    -------
    pandas.DataFrame
        Baseline, recommendation, scenarios, planning adjustments and reasons
        for every segment and day. The policy records analytical decisions
        already made, so this function does not select models by refitting."""
    policy = pd.read_csv(BASE/"policy.csv").set_index("segment")
    groups = []
    if observed is None:
        observed = observations(users)
    for s,g in observed.groupby("segment"):
        refs = ab[ab.segment==s].set_index(["market","horizon_days"])
        rule = policy.loc[s]
        assert refs.index.is_unique
        d = decide(g,rule,refs,users[users.segment==s])
        # Name the uncertainty specific to each transfer.
        transfer = d.source.eq("A increment")
        if transfer.any():
            msg = {"segment_aurora":"A increment from D180; rapid A growth exceeds past matched gains",
                   "segment_dune":"A increment from D210; plateau transfer uncertain; two 150-day pairs"}[s]
            d.loc[transfer,"reason"] = msg
        ref = refs.loc["A"] if "A" in refs.index.get_level_values(0) else None
        z = extend(d,ref)
        if s=="segment_aurora":
            # Show the alternative of using a factor throughout.
            t = z.horizon_days
            tail = t>180
            hist = z.loc[z.supported,"observed_vtd"]
            prior = hist.iloc[-1]*ref.vtd.reindex(t[tail]).to_numpy()/ref.at[180,"vtd"]
            z.loc[tail,"factor_path"] = prior
            z.loc[tail & (t<=240),"alternative_method"] = "A factor"
            z.loc[tail & (t<=240),"alternative_vtd"] = z.factor_path
        groups.append(z)
    d = pd.concat(groups,ignore_index=True)
    d["observed_status"]=np.select([d.supported,d.ftd_count.gt(0)],["supported","low support"],"no mature users")
    d["extended_ember_A"]=d.extended_vtd
    d["extended_ember_B"]=d.extended_vtd.mask(d.segment.eq("segment_ember"),d.alternative_vtd)
    d["extended_plan_A"]=d.extended_planning_vtd
    d["extended_plan_B"]=d.groupby("segment").extended_ember_B.cummax()
    d["observed_sign_sensitive"] = (d.observed_loo_min*d.observed_vtd<0)|(d.observed_loo_max*d.observed_vtd<0)
    return d

def line(y):
    """Return the OLS intercept and daily slope for at least four day-indexed values."""
    assert y.notna().all() and len(y) >= 4
    x = np.column_stack([np.ones(len(y)), y.index])
    return np.linalg.lstsq(x, y, rcond=None)[0]

def training(frame):
    """Yield raw, omitted, clipped and trimmed training means and counts up to the cutoff."""
    last = frame.iloc[:,-1]
    uid = (last-last.mean()).abs().idxmax()
    yield "Raw",frame.mean(),frame.count(),frame.count()*0
    less = frame.drop(uid)
    yield "Omit one",less.mean(),less.count(),frame.count()-less.count()
    for p in [1,.5,5]:
        win,trim,changed,removed = {},{},{},{}
        for t in frame:
            v = np.sort(frame[t].dropna().to_numpy())
            k = int(len(v)*p/100)
            center = v[k:len(v)-k]
            clipped = np.clip(v,center[0],center[-1])
            win[t],trim[t] = clipped.mean(),center.mean()
            changed[t],removed[t] = (clipped!=v).sum(),2*k
        yield f"Winsor {p}%",pd.Series(win),frame.count(),pd.Series(changed)
        yield f"Trim {p}%",pd.Series(trim),frame.count()-pd.Series(removed),pd.Series(removed)


def predict(y,targets,a):
    """Yield forecasts before and after joining to the historical peak, preserving signed hold."""
    h = y.index[-1]
    assert len(y)>=4 and y.notna().all()
    all_fit = line(y.cummax())
    recent = line(y.cummax().tail(4))
    peaks = {}
    for t in targets:
        values = {"Signed Hold":y[h],"Joined Hold":y[h],
                  "Full OLS":all_fit[0]+t*all_fit[1],"Recent 4":recent[0]+t*recent[1]}
        if a is not None:
            assert min(y[h],a[h],a[t])>0
            values.update({"A Increment":y[h]+(a[t]-a[h]),"A Factor":y[h]*a[t]/a[h]})
        for m,v in values.items():
            peaks[m] = max(0,peaks.get(m,y.max()),v)
            yield t,m,v,v if m=="Signed Hold" else peaks[m]


def summarize(d):
    """Yield matched error, bias and sensitivity metrics by segment, method and treatment."""
    ref = d[d.arm=="Raw"].set_index(KEY).loss.rename("raw_loss")
    z = d.join(ref,on=KEY,validate="many_to_one")
    for (s,m,arm),g in z.groupby(["segment","model","arm"],sort=False):
        t = g.target
        yield dict(segment=s,model=m,arm=arm,pairs=len(g),targets=t.nunique(),mae=g.loss.mean(),
                   change=(g.loss-g.raw_loss).mean(),bias=g.error.mean(),
                   wins=(g.loss<g.raw_loss-1e-9).sum(),ties=((g.loss-g.raw_loss).abs()<1e-9).sum(),
                   equal_target=g.groupby("target").loss.mean().mean(),
                   without_last=g.loc[t<t.max(),"loss"].mean(),late=g.loc[g.cutoff>=90,"loss"].mean())

def validate(users,ab):
    """Run monthly horizon holdouts on C users with optional Market A transfers.

    Return per-pair forecasts and grouped metrics. Use only the training
    prefix to select users for omission. Each target is the unmodified
    signed mean of all mature users with at least 500 observations.
    Overlapping cutoff and target pairs are not independent trials."""
    a=ab.query("market=='A' and value_type=='observed' and ftd_count>=500").set_index(["segment","horizon_days"]).vtd
    days=sorted(int(k[5:]) for k in users if k.startswith("vtd_d"))
    pred,history=[],[]
    for s,u in users.groupby("segment"):
        u=u.set_index("user_id")
        x=pd.DataFrame({t:u[f"vtd_d{t}"].where(u.days_observed>=t) for t in days})
        assert (x.count().values==[(u.days_observed>=t).sum() for t in days]).all()
        schedule=[t for t in days if t%30==0 and x[t].count()>=500]
        for i,h in enumerate(schedule[:-1]):
            visible=x.loc[:,:h]
            for arm,y,n,affected in training(visible):
                assert n.min()>=500
                for k in y.index:
                    history.append((s,h,arm,k,visible[k].count(),n[k],affected[k],y[k]))
                for t,m,v,f in predict(y,schedule[i+1:],a.loc[s] if s in TRANSFER else None):
                    pred.append((s,h,t,m,arm,v,f))
    d=pd.DataFrame(pred,columns=KEY+["arm","pre_join","forecast"])
    # Outcomes never enter training. Reuse the original signed evidence table only for scoring.
    obs=observations(users).rename(columns={"horizon_days":"target","observed_vtd":"actual"})
    d=d.merge(obs[["segment","target","ftd_count","actual"]],on=["segment","target"],how="left",validate="many_to_one")
    assert d.ftd_count.ge(500).all() and d.actual.notna().all()
    d["error"]=d.forecast-d.actual
    d["loss"]=d.error.abs()
    h=pd.DataFrame(history,columns=["segment","cutoff","arm","day","eligible","used","affected","mean"])
    summary=pd.DataFrame(summarize(d))

    return d,summary

def growth_scenarios(d):
    """Plot the exported increment path and two alternatives from each V2 starting value.

    The aurora factor starts at the D240 bridge. The dune local fit predicts
    levels directly, so its first plotted forecast is D240, after the D210 mean.
    """
    specs = [
        ("Aurora", 240, "V2 estimate", "bridge_factor_vtd", "local_slope_vtd"),
        ("Dune", 210, "C observation", "alternative_vtd", "local_recent4_vtd"),
    ]
    styles = [
        ("Increment · V3 matrix", "#145487", "-", "o"),
        ("Growth Factor", "#ad4b12", "--", "s"),
        ("Local trend", "#6c479a", "-.", "^"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.065, right=.986, top=.73, bottom=.12, wspace=.09)
    endpoints = []
    for ax, (name, h, source, factor, local) in zip(axes, specs):
        g = d.loc[d.segment.eq("segment_" + name.lower())].set_index("horizon_days").sort_index()
        start = g.at[h, "recommended_vtd"]
        future = g.loc[g.index > h, ["extended_vtd", factor, local]]
        assert future.notna().all().all() and future.index[-1] == 360
        # Connect all three paths to the same starting value, never to an earlier alternative.
        x = np.r_[h, future.index]
        for col, (label, color, line, marker) in zip(future, styles):
            y = np.r_[start, future[col]]
            ax.plot(x, y, color=color, label=label, linestyle=line, lw=2.3,
                    marker=marker, ms=5, markerfacecolor="white", markeredgewidth=1.5)
            # Separate the nearly identical dune endpoints without moving the data.
            shift = (1.1 if col == factor else -1.1) if name == "Dune" and col != local else 0
            ax.plot([360, 365], [y[-1], y[-1]+shift], color=color, lw=.9)
            ax.text(367, y[-1]+shift, f"{y[-1]:.2f}", color=color, weight="bold", va="center")
        ax.scatter(h, start, color="#17374d", s=45, zorder=5)
        ax.set_title(f"{name}   |   D{h} {source}  {start:.2f}", loc="left",
                     fontsize=12, color="#17374d", weight="bold", pad=12)
        ax.set(xlim=(205, 390), ylim=(39.5, 68))
        days = np.arange(210, 361, 30)
        ax.set_xticks(days, [f"D{t}" for t in days])
        ax.grid(axis="y", color="#dfe6ec", lw=.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors="#42596a")
        endpoints.append([name, g.at[360, "recommended_vtd"], *future.loc[360]])
    axes[0].set_ylabel("Cumulative VTD per user")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
               frameon=False, fontsize=11, handlelength=3.5, bbox_to_anchor=(.5, .99))
    display(fig)
    plt.close(fig)
    return pd.DataFrame(endpoints, columns=["Segment", "V2 recommendation", "V3 increment",
                                            "Growth Factor", "Local trend"]).set_index("Segment")


def extended_heatmap(d):
    """Show both V3 exports on one grid, counting each ember horizon only once."""
    grid = d.set_index(["segment", "horizon_days"]).sort_index()
    a = grid.extended_ember_A.unstack()
    b = grid.extended_ember_B.unstack()
    evidence = grid.evidence.unstack()
    paired = "segment_ember"
    assert a.drop(paired).equals(b.drop(paired))
    assert a.isna().equals(b.isna()) and a.isna().equals(evidence.eq("Unavailable"))
    assert evidence.loc[paired].eq("External only").all()

    # The first two colours match V2. The legend counts positions, not unique values.
    palette = {
        "C observed": ("C observed", "#d3eee7", "#143f40"),
        "A observed transfer": ("V2 forecast", "#275889", "white"),
        "Model extension": ("V3 extension", "#76549a", "white"),
        "External only": ("External only", "#ffe1bb", "#703708"),
        "Unavailable": ("Withheld", "#eef1f5", "#62768b"),
    }
    fig, ax = plt.subplots(figsize=(15, 6.1))
    fig.subplots_adjust(left=.095, right=.98, top=.74, bottom=.11)
    colors = [style[1] for style in palette.values()]
    keys = list(palette)
    ax.imshow(evidence.map(keys.index), cmap=ListedColormap(colors),
              vmin=0, vmax=len(keys)-1, aspect="auto")
    ax.set_xticks(range(len(a.columns)), [f"D{t}" for t in a.columns])
    ax.set_yticks(range(len(a)), [s.removeprefix("segment_").title() for s in a.index])
    ax.set_xticks(np.arange(len(a.columns))-.5, minor=True)
    ax.set_yticks(np.arange(len(a))-.5, minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0, top=True, labeltop=True, bottom=False,
                   labelbottom=False, pad=7)
    ax.spines[:].set_visible(False)
    for i, j in np.ndindex(a.shape):
        value = a.iat[i, j]
        kind = evidence.iat[i, j]
        if a.index[i] == paired:
            label = f"A  {value:.2f}\nB  {b.iat[i, j]:.2f}"
        elif kind == "External only":
            label = f"B  {value:.2f}"
        else:
            label = "—" if pd.isna(value) else f"{value:.2f}"
        ax.text(j, i, label, ha="center", va="center", fontsize=9,
                linespacing=1.32, color=palette[kind][2])
    handles = [Patch(color=bg, label=f"{name} ({d.evidence.eq(key).sum()})")
               for key, (name, bg, _) in palette.items()]
    fig.text(.035, .92, "V3   |   Market C scenarios and external comparisons",
             fontsize=18, weight="bold", color="#16364f")
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.03, .9),
               ncol=5, frameon=False, fontsize=11)
    fig.text(.035, .035, "Cumulative VTD per user. Orange cells show the named market’s own values. "
             "Exclude them from Market C totals. Each ember cell counts once.", fontsize=10)
    display(fig)
    plt.close(fig)


def planning_impact(d, raw, plan):
    """Count each available horizon once and measure the largest increase per user."""
    rows = d.loc[d[raw].notna()].copy()
    source = rows.evidence.where(rows.evidence.ne("Model extension"), rows.extended_method)
    labels = {"C observed": "Supported C observations", "A observed transfer": "V2 forecasts",
              "A extrapolated increment": "Aurora projected increments",
              "Signed hold": "Borealis and cobalt signed holds",
              "External only": "External comparisons"}
    assert source.isin(labels).all() and d[plan].isna().equals(d[raw].isna())
    delta = rows[plan] - rows[raw]
    # Only negative-to-positive changes count as reversals.
    flags = pd.DataFrame({"Positions": 1, "Raised": delta.gt(1e-9),
                          "Negative to positive": rows[raw].lt(0) & rows[plan].gt(0),
                          "Max increase": delta})
    rules = {"Positions": "sum", "Raised": "sum", "Negative to positive": "sum",
             "Max increase": "max"}
    table = flags.groupby(source).agg(rules).loc[list(labels)].rename(index=labels)
    table.loc["Total"] = flags.agg(rules)
    return table.rename_axis("V3 source").astype({k: int for k in list(rules)[:3]})


def plot_planning(d):
    """Contrast supported means and signed holds with their running maxima."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharex=True)
    fig.subplots_adjust(left=.064, right=.982, top=.75, bottom=.13, wspace=.17)
    navy, purple, orange = "#174f7b", "#704194", "#bc510c"
    for ax, name in zip(axes, ["borealis", "cobalt"]):
        g = d.loc[d.segment.eq("segment_" + name)].sort_values("horizon_days")
        x = g.horizon_days.to_numpy()
        y = g.extended_ember_A.to_numpy()
        plan = g.extended_plan_A.to_numpy()
        end = np.flatnonzero(g.supported)[-1]
        peak = np.argmax(y[:end+1])
        ax.fill_between(x, y, plan, color="#fae6cf", alpha=.85)
        ax.axhline(0, color="#657783", lw=1)
        ax.axvline(x[end], color="#64788a", ls=":", lw=1.4)
        ax.plot(x, plan, color=orange, lw=2.6, label="Planning maximum")
        ax.plot(x[:end+1], y[:end+1], color=navy, marker="o", ms=4, lw=1.9,
                label="Signed C observation")
        ax.plot(x[end:], y[end:], color=purple, ls="--", lw=2.3, label="Signed Hold")
        ax.annotate(f"D{x[peak]} peak  {plan[-1]:.2f}", (x[peak], plan[peak]),
                    xytext=(0, 10), textcoords="offset points", color=orange, weight="bold")
        ax.annotate(f"{y[-1]:.2f}", (360, y[-1]), xytext=(0, -16),
                    textcoords="offset points", ha="right", color=purple, weight="bold")
        ax.annotate("", xy=(272, plan[-1]), xytext=(272, y[-1]),
                    arrowprops=dict(arrowstyle="<->", color="#4a3d36", lw=1.3))
        ax.text(280, (plan[-1]+y[-1])/2, f"+{plan[-1]-y[-1]:.2f}", va="center",
                color="#503c31", weight="bold", bbox=dict(fc="#fae6cf", ec="none", pad=2))
        ax.set_title(name.title(), loc="left", fontsize=13, weight="bold", color="#17374d")
        days = [30, 90, 150, 210, 270, 360]
        ax.set_xticks(days, [f"D{t}" for t in days])
        ax.margins(x=.02, y=.21)
        ax.grid(axis="y", color="#dce4ea", lw=.75)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors="#42596a")
    axes[0].set_ylabel("Cumulative VTD per user")
    handles, names = axes[0].get_legend_handles_labels()
    order = [1, 2, 0]
    fig.legend([handles[i] for i in order] + [Patch(color="#fae6cf")],
               [names[i] for i in order] + ["Upward adjustment"], loc="upper center",
               ncol=4, frameon=False, fontsize=11)
    display(fig)
    plt.close(fig)


# Follow the decision summary from longest V2 coverage to fully withheld segments.
SUMMARY_ORDER = ["segment_" + name for name in
                 ("dune", "aurora", "borealis", "cobalt", "ember", "fjord", "grove", "harbor")]


def _render_matrix(fig, path):
    """Show a matrix inline or export the same figure for the written summary."""
    try:
        if path is None:
            display(fig)
        else:
            fig.savefig(path, dpi=160, facecolor="white")
    finally:
        plt.close(fig)


def plot(d, path=None):
    """Colour each V2 recommendation by its source, keeping losses and gaps distinct."""
    grid = d.set_index(["segment", "horizon_days"])
    values = grid.recommended_vtd.unstack().loc[SUMMARY_ORDER, list(HORIZONS)]
    sources = grid.source.unstack().loc[values.index, values.columns]
    labels = ["C observed", "A increment", "Unavailable"]
    colors = ["#d3eee7", "#245988", "#eef1f5"]
    assert values.isna().equals(sources.eq("Unavailable"))

    fig, ax = plt.subplots(figsize=(14.5, 4.9))
    fig.subplots_adjust(left=.09, right=.99, top=.715, bottom=.135)
    ax.imshow(sources.map(labels.index), cmap=ListedColormap(colors), vmin=0, vmax=2, aspect="auto")
    ax.set_xticks(range(len(values.columns)), [f"D{t}" for t in values.columns])
    ax.set_yticks(range(len(values)), values.index.str.removeprefix("segment_").str.title())
    ax.set_xticks(np.arange(len(values.columns)) - .5, minor=True)
    ax.set_yticks(np.arange(len(values)) - .5, minor=True)
    ax.grid(which="minor", color="white", lw=1.6)
    ax.tick_params(which="both", length=0, top=True, labeltop=True, bottom=False,
                   labelbottom=False, pad=6, labelcolor="#16364f")
    ax.spines[:].set_visible(False)
    for i, j in np.ndindex(values.shape):
        v = values.iat[i, j]
        kind = labels.index(sources.iat[i, j])
        ax.text(j, i, "–" if pd.isna(v) else f"{v:.2f}".replace("-", "−"),
                ha="center", va="center", fontsize=10.3, weight="bold" if kind == 1 else "normal",
                color=["#143f40", "white", "#62768b"][kind])

    fig.text(.018, .88, "V2   /   Recommended cumulative VTD per user",
             fontsize=19, weight="bold", color="#16364f")
    names = ["Market C observed", "Market A increment", "Withheld"]
    fig.legend(handles=[Patch(color=color, label=f"{name}  ({d.source.eq(source).sum()})")
                        for color, source, name in zip(colors, labels, names)],
               loc="upper left", bbox_to_anchor=(.01, .85), ncol=3, frameon=False, fontsize=11)
    fig.text(.018, .045, "D = days since FTD. A dash means insufficient evidence for a recommendation. Negative values are retained.",
             fontsize=10.7, color="#16364f")
    _render_matrix(fig, path)


def method_map(d, path=None):
    """Compare the source of each V1, V2 and V3 value, grouping versions by segment."""
    # V1 uses the same historical positions as V2 but applies a running maximum.
    v1 = np.where(d.supported, "C", np.where(d.baseline_vtd.notna(), "LR", "–"))
    codes = {"C observed": "C", "A increment": "ΔA", "Unavailable": "–",
             "A extrapolated increment": "P", "Signed hold": "H",
             "A direct": "A", "B direct": "B"}
    methods = d[["segment", "horizon_days"]].assign(
        V1=v1, V2=d.source.map(codes), V3=d.extended_method.map(codes))
    # Ember has two separate comparison views, never an average of A and B.
    ember = d.segment.eq("segment_ember")
    assert methods.loc[ember, "V3"].eq("A").all()
    methods.loc[ember, "V3"] = "A/B"
    for version, field in [("V1", "baseline_vtd"), ("V2", "recommended_vtd"),
                           ("V3", "extended_ember_A"), ("V3", "extended_ember_B")]:
        assert methods[version].eq("–").equals(d[field].isna())
    matrix = methods.set_index(["segment", "horizon_days"]).unstack()
    matrix = matrix.loc[SUMMARY_ORDER].to_numpy().reshape(len(SUMMARY_ORDER), 3, len(HORIZONS))

    navy = "#16364f"
    palette = {"C": "#d3eee7", "LR": "#436579", "ΔA": "#245988", "P": "#755198",
               "H": "#eedcf7", "A/B": "#ffdfb3", "B": "#ffdfb3", "–": "#eef1f5"}
    legend = {"C": "C history", "LR": "V1 regression", "ΔA": "A observed gain",
              "P": "A projected gain", "H": "Signed hold", "A/B": "External only", "–": "Withheld"}
    fig, ax = plt.subplots(figsize=(14.5, 8.5))
    fig.subplots_adjust(left=.12, right=.992, bottom=.112, top=.814)
    ax.axis("off")
    ax.set(xlim=(0, len(HORIZONS)), ylim=(len(SUMMARY_ORDER)*3, 0))
    fig.text(.018, .935, "Market C   /   Where each version uses data or a model",
             fontsize=19, color=navy, weight="bold")
    fig.legend(handles=[Patch(color=palette[k], label=v) for k, v in legend.items()],
               ncol=len(legend), loc="upper left", bbox_to_anchor=(.01, .91),
               frameon=False, fontsize=10.5, columnspacing=1.35, handlelength=1.4)
    for j, day in enumerate(HORIZONS):
        ax.text(j+.5, -.59, f"D{day}", ha="center", va="center", fontsize=10.5, color=navy, weight="bold")
    for i, segment in enumerate(SUMMARY_ORDER):
        ax.text(-1.02, i*3+1.5, segment.removeprefix("segment_").title(),
                ha="right", va="center", color=navy, fontsize=11.5, weight="bold")
        for k, row in enumerate(matrix[i]):
            y = i*3 + k
            ax.text(-.47, y+.5, f"V{k+1}", ha="center", va="center", color=navy,
                    fontsize=10, weight="bold" if k == 1 else "normal")
            for j, code in enumerate(row):
                ax.add_patch(plt.Rectangle((j, y), 1, 1, facecolor=palette[code], ec="white", lw=1.1))
                ink = "white" if code in {"ΔA", "LR", "P"} else navy
                ax.text(j+.5, y+.5, code, ha="center", va="center", color=ink,
                        fontsize=9.3, weight="bold" if code == "ΔA" else "normal")
        ax.axhline((i+1)*3, color="white", lw=3.5)
    fig.text(.018, .066, "C = supported history (V1 applies a running maximum)     LR = regression     ΔA = observed gain     P = projected gain     H = hold",
             color=navy, fontsize=10.7)
    fig.text(.018, .029, "Orange cells show external values only. Ember has two separate reference scenarios, A and B. A dash indicates no value.",
             color=navy, fontsize=10.7)
    _render_matrix(fig, path)


def differences(summary):
    """Plot the MAE change for each treatment relative to its own untreated model."""
    fig,axes=plt.subplots(2,2,figsize=(12.5,8.7),gridspec_kw={"height_ratios":[6,4]})
    fig.subplots_adjust(top=.81,bottom=.08,left=.115,right=.97,wspace=.37,hspace=.48)
    for ax,name in zip(axes.flat,["aurora","dune","borealis","cobalt"]):
        table = summary[summary.segment=="segment_"+name].pivot(index="model",columns="arm",values="change")
        table=table[["Omit one","Winsor 0.5%","Winsor 1%","Winsor 5%","Trim 0.5%","Trim 1%","Trim 5%"]]
        ax.imshow(table,cmap="RdBu_r",vmin=-10,vmax=10,aspect="auto")
        ax.set_title(name.title(),weight="bold",loc="left",color="#16364f")
        ax.set_xticks(range(7),["Omit 1","W 0.5","W 1","W 5","T 0.5","T 1","T 5"])
        ax.set_yticks(range(len(table)),table.index)
        ax.tick_params(length=0,labeltop=True,labelbottom=False,pad=6)
        ax.spines[:].set_visible(False)
        for i,j in np.ndindex(table.shape):
            v=table.iloc[i,j]
            ax.text(j,i,f"{v:+.2f}",ha="center",va="center",color="white" if abs(v)>5.8 else "#12344e",fontsize=9)
    fig.text(.035,.94,"Change in MAE relative to the same model on raw means",fontsize=17,weight="bold",color="#16364f")
    fig.text(.035,.895,"Blue = lower error.  Red = higher error.  W = winsorized, T = trimmed.  Numbers in column labels are percentages per tail.")
    fig.text(.035,.025,"Omit 1 drops the most influential user at each cutoff.  Colors saturate at ±10.  Targets always use the full eligible population.",fontsize=10)
    display(fig)
    plt.close(fig)

def reference_support(obs, ab):
    """Check observed reference endpoints without consulting the recommendation policy.

    Each row is a C segment and target day. For an increment, the same market
    must qualify at the last supported C day and at the later target.
    """
    d = obs.copy()
    d["supported"] = d.ftd_count.ge(500) & np.isfinite(d.observed_vtd)
    d["anchor_day"] = d.horizon_days.where(d.supported).groupby(d.segment).transform("max")
    targets = pd.MultiIndex.from_frame(d[["segment", "horizon_days"]])
    anchors = pd.MultiIndex.from_arrays([d.segment, d.anchor_day])
    valid = ab.value_type.eq("observed") & ab.ftd_count.ge(500) & np.isfinite(ab.vtd)
    for market in ("A", "B"):
        ref = ab.loc[valid & ab.market.eq(market)].set_index(["segment", "horizon_days"]).vtd
        d[market + "_vtd"] = ref.reindex(targets).to_numpy()
        d[market + "_eligible"] = targets.isin(ref.index)
        d[market + "_transfer"] = (d[market + "_eligible"] & anchors.isin(ref.index)
                                   & d.horizon_days.gt(d.anchor_day))
    projections = ab.loc[ab.value_type.eq("extrapolated") & np.isfinite(ab.vtd)]
    d["projected"] = targets.isin(projections.set_index(["segment", "horizon_days"]).index)
    d["transfer_candidate"] = d.A_transfer | d.B_transfer
    return d


def availability(d, ab, population=False):
    """Plot mature user counts or available sources, giving qualified C evidence priority."""
    fig, ax = plt.subplots(figsize=(15,4.6))
    groups = sorted(d.segment.unique())
    days = sorted(d.horizon_days.unique())
    modeled = set()
    if not population:
        modeled = set(ab.loc[ab.value_type.eq("extrapolated") & ab.vtd.notna(),
                             ["segment","horizon_days"]].itertuples(index=False,name=None))
    colors = {"C":"#23598b","AB":"#167762","A":"#c2e6cb","B":"#c2e6cb","E":"#ffd695","–":"#edf0f4"}
    for row in d.itertuples():
        i,j = groups.index(row.segment),days.index(row.horizon_days)
        if population:
            tag = "AB" if row.ftd_count >= 500 else "E" if row.ftd_count else "–"
        else:
            tag = "C" if row.supported else ("A"*row.A_eligible+"B"*row.B_eligible)
            tag = tag or ("E" if (row.segment,row.horizon_days) in modeled else "–")
        ax.add_patch(plt.Rectangle((j-.49,i-.48),.98,.96,color=colors[tag],lw=0))
        ax.text(j,i,f"{row.ftd_count:,}" if population else tag,ha="center",va="center",
                color="white" if tag in ("C","AB") else "#16364f",fontsize=9)
    ax.set(xlim=(-.5,16.5),ylim=(7.5,-.5))
    ax.set_xticks(range(17),[f"D{t}" for t in days])
    ax.set_yticks(range(8),[s[8:].title() for s in groups])
    ax.tick_params(length=0,top=True,labeltop=True,bottom=False,labelbottom=False,pad=6)
    ax.spines[:].set_visible(False)
    ax.set_title("Mature C users by horizon" if population else "Available evidence by horizon",
                 loc="left",pad=38,fontsize=16,weight="bold",color="#16364f")
    labels = {"AB":"500 or more","E":"1–499","–":"None"} if population else {
        "C":"C qualifies","AB":"Both references","A":"A or B only","E":"Projection available","–":"No eligible source"}
    ax.legend(handles=[Patch(color=colors[k],label=v) for k,v in labels.items()],
              loc="upper left",bbox_to_anchor=(0,-.04),ncol=5,frameon=False)
    fig.tight_layout()
    display(fig)
    plt.close(fig)


def comparison(d,ab):
    """Compare joined increments from each eligible reference on matched C cutoff and target days."""
    ref = ab.query("value_type=='observed' and ftd_count>=500").dropna(subset=["vtd"])
    rows=[]
    for s,g in d[d.supported].groupby("segment"):
        y=g.set_index("horizon_days").observed_vtd
        schedule=[t for t in y.index if t%30==0]
        for m,a in ref[ref.segment==s].groupby("market"):
            a=a.set_index("horizon_days").vtd
            for h in schedule:
                for t in schedule:
                    if t<=h or h not in a or t not in a:
                        continue
                    pred=max(0,y.loc[:h].max(),y[h]+a[t]-a[h])
                    rows.append((s,m,h,t,abs(pred-y[t])))
    return pd.DataFrame(rows,columns=["segment","market","cutoff","target","loss"])
