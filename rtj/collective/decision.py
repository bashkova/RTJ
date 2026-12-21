"""Apply the preregistered rules separately by series, before aggregation."""
import numpy as np
import pandas as pd


def trend(v):
    ok = v.dropna()
    if len(ok) < 3 or ok.nunique() == 1:
        return np.nan
    return ok.rank().corr(pd.Series(ok.index, index=ok.index).rank())


def assess(values, controls, protocol, out):
    eligible = protocol["decision"]["eligible"]
    pooled = controls.set_index("N")
    comparisons, report = [], []
    for (p, sub), frame in values.groupby(["param","subgroup"], sort=False):
        label = f"{p}.{sub}"
        v = frame.pivot(index="N", columns="series", values="value").sort_index()
        corr = [trend(v[k]) for k in (1, 2, 3)]
        common = v.dropna()
        summary = dict(param=p, subgroup=sub,
                       **{f"rho_{k+1}": r for k, r in enumerate(corr)},
                       same_trend=all(r > 0 for r in corr) or all(r < 0 for r in corr))
        if len(common) >= 2:
            a, b = common.iloc[0], common.iloc[-1]
            summary.update(first_N=common.index[0], last_N=common.index[-1],
                           abs_median_change=abs(b.median()-a.median()),
                           max_endpoint_range=max(a.max()-a.min(), b.max()-b.min()))
        hit = []
        if label in eligible:
            for n, rows in frame.groupby("N"):
                signs = []
                for item in rows.sort_values("series").itertuples():
                    sign = int(item.lo > item.null_hi) - int(item.hi < item.null_lo)
                    if p == "P1" and sign:
                        guard = pooled.loc[n, sub.replace("peak", "pooled")]
                        if not sign * (item.value-guard) > 0:
                            sign = 0
                    signs.append(sign)
                agree = len(signs) == 3 and abs(sum(signs)) == 3
                if agree:
                    hit.append(str(n))
                comparisons.append(dict(param=p, subgroup=sub, N=n, **{
                    f"direction_{k}": s for k,s in zip(sorted(rows.series), signs)
                }, all_three=agree))
        summary.update(has_null=label in eligible, matching_N=" ".join(hit),
                       candidate=bool(hit), K1=bool(hit) and summary["same_trend"])
        report.append(summary)
    for name, items in (("comparisons", comparisons), ("trends", report)):
        pd.DataFrame(items).to_csv(out/(name+".csv"), index=False, float_format="%.12g",
                                   lineterminator="\n")
    pd.DataFrame(report).query("candidate").to_csv(
        out/"candidate_targets.csv", index=False, float_format="%.12g", lineterminator="\n")
