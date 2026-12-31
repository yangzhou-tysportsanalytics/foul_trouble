"""Risk ratios from the grouped-time model for all recorded opportunities (Tables D2-D5; Supplement A.1, A.2, D.2-D.5).

Writes all_opportunities.json. For each season: the original model and the six criteria of Table D3, the same model on other
samples, a more flexible baseline, the history of four-foul records (Table D4), first decisions at lower foul counts, and
starters against non-starters (Table D5). Running time: about 10 minutes; 4 GB of memory."""

import gc

import numpy as np
import pandas as pd
from scipy import stats

import grouped_time_model as G
import sequences as Q
from estimate import clean
from paths import DATA, save

D = 0.15  # margin for "small" effects on the log scale
VALIDATION = ("2022-23", "2024-25")
TESTED = ("2 fouls, Q1", "3 fouls, Q1-Q2", "4 fouls, Q3", "4 fouls, Q4OT", "5 fouls, all", "1 foul, all")


# ---------------------------------------------------------------- Table D3
def quantities(m):
    """The twelve log risk ratios and differences on which the six criteria of Table D3 rest."""
    r = m.readings()
    r.update(
        {k: m.log_ratio(f, (p,)) for k, f, p in (("1 foul, Q1", 1, 0), ("3 fouls, Q2", 3, 1), ("3 fouls, Q3", 3, 2))}
    )
    one, two, q3, late, half, five = (
        "1 foul, all",
        "2 fouls, Q1",
        "4 fouls, Q3",
        "4 fouls, Q4OT",
        "3 fouls, Q1-Q2",
        "5 fouls, all",
    )
    out = {k: r[k] for k in (one, two, late, five)}
    for a, b in (
        (two, "2 fouls, Q2"),
        (half, q3),
        (half, two),
        (half, five),
        (q3, late),
        (two, "1 foul, Q1"),
        ("3 fouls, Q2", "2 fouls, Q2"),
        (q3, "3 fouls, Q3"),
    ):
        out[f"{a} minus {b}"] = G.minus(r[a], r[b])
    return out


def criteria(m, V):
    """Margins of the six criteria: distance of the relevant interval end from its boundary, the smallest if there are several."""
    ends = {k: G.interval(x, V)["interval"] for k, x in quantities(m).items()}
    low = {k: v[0] for k, v in ends.items()}
    margin = {
        "criterion 1": min(low["1 foul, all"] + D, D - ends["1 foul, all"][1]),
        "criterion 2": min(low["2 fouls, Q1"] - np.log(1.5), low["2 fouls, Q1 minus 2 fouls, Q2"]),
        "criterion 3": min(low[f"3 fouls, Q1-Q2 minus {x}"] for x in ("4 fouls, Q3", "2 fouls, Q1", "5 fouls, all")),
        "criterion 4": min(low["4 fouls, Q3 minus 4 fouls, Q4OT"], D - ends["4 fouls, Q4OT"][1]),
        "criterion 5": low["5 fouls, all"] - np.log(1.25),
        "criterion 6": min(
            low[x]
            for x in ("2 fouls, Q1 minus 1 foul, Q1", "3 fouls, Q2 minus 2 fouls, Q2", "4 fouls, Q3 minus 3 fouls, Q3")
        ),
    }
    return {"margins": margin, "all_hold": all(v > 0 for v in margin.values())}


def results(m, V=None):
    """Risk ratios of Table D2, the difference between the period classes at four fouls, and the criteria."""
    V = m.covariance() if V is None else V
    r = m.readings()
    return {
        "rows": len(m.d),
        "fitted_rows": m.fitted_rows,
        "risk_ratios": {k: G.risk_ratio(x, V) for k, x in r.items()},
        "log_difference_Q3_Q4OT": G.interval(G.minus(r["4 fouls, Q3"], r["4 fouls, Q4OT"]), V),
        **criteria(m, V),
    }


def region_log_ratios(m):
    """Log risk ratio of every pooled region, standardised to the records of its period classes and margin bands."""
    out = {}
    for name in m.column:
        f = int(name[0])
        out[name] = m.log_ratio(f, (), rows=m.label[f] == name)[0]
    return out


# ---------------------------------------------------------------- baselines
def usable(d, columns, used):
    y = d.substituted.to_numpy()
    return {k: x for k, x in columns.items() if not G.thin(np.sum(x[used] > 0), y[used & (x > 0)].sum())}


def finer_clock(d):
    """Two-minute bands in each quarter and separate overtime terms, added to the original intercepts."""
    left, p = d.clock_sec.to_numpy(), d.period.to_numpy()
    band = np.select([left > 600, left > 480, left > 360, left > 240, left > 120], [0, 1, 2, 3, 4], 5)
    c = {
        f"clock {q + 1}-{b}": (d.period_class.to_numpy() == q) & (p <= 4) & (band == b)
        for q in range(4)
        for b in (1, 2, 4, 5)
    }
    for h in (0, 1):
        c[f"overtime half {h}"] = (p > 4) & (d.period_half.to_numpy() == h)
    c["overtime last two minutes"] = (p > 4) & (left <= 120)
    return {k: v.astype(float) for k, v in c.items()}


def late_game_terms(d):
    """Margin bands in the last six minutes and overtime, and very short and very long stints."""
    late = (d.period_class.to_numpy() == 3) & ((d.period.to_numpy() > 4) | (d.clock_sec.to_numpy() <= 360))
    c = {f"late margin {b}": late & (d.margin_band.to_numpy() == b) for b in range(1, 6)}
    c["stint under 1 minute"], c["stint of 10 minutes or more"] = (
        d.stint_sec.to_numpy() < 60,
        d.stint_sec.to_numpy() >= 600,
    )
    return {k: v.astype(float) for k, v in c.items()}


def flexible(d, used):
    """Finer clock bands, margin effects that differ by half-period, and a starter effect for each half-period."""
    pc, half, band, s = (d[c].to_numpy() for c in ("period_class", "period_half", "margin_band", "starter"))
    y, margin, starter = d.substituted.to_numpy(), {}, {}
    for p in range(4):
        for h in (0, 1):
            if p + h == 0:
                continue
            cell = (pc == p) & (half == h)
            starter[f"starter {p}{h}"] = (cell & (s == 1)).astype(float)
            margin.update(merged_bands(f"margin {p}{h}", {b: cell & (band == b) for b in range(1, 6)}, y, used))
    starter["starter, lopsided fourth quarter"] = ((pc == 3) & (np.abs(d.margin.to_numpy()) > 15) & (s == 1)).astype(
        float
    )
    return {**usable(d, {**starter, **finer_clock(d)}, used), **margin}


def merged_bands(name, rows, y, used):
    """One column per margin band of a half-period. A thin band joins its neighbour, the one nearer to an even score first."""
    groups = [[b] for b in rows]
    union = lambda g: np.any([rows[b] for b in g], axis=0)
    size = lambda g: G.thin((union(g) & used).sum(), y[union(g) & used].sum())
    while len(groups) > 1 and any(size(g) for g in groups):
        i = next(i for i, g in enumerate(groups) if size(g))
        near = [j for j in (i - 1, i + 1) if 0 <= j < len(groups)]
        j = min(near, key=lambda j: min(abs(b - t) for b in groups[j] for t in (2, 3)))
        a, b = sorted((i, j))
        groups[a : b + 1] = [sorted(groups[a] + groups[b])]
    return {f"{name}, bands {''.join(map(str, g))}": union(g).astype(float) for g in groups if not size(g)}


def poorly_fitted_cells(m):
    """Zero-foul records by period class, two-minute band and stint band: cells with an absolute standardised difference over 3."""
    k = m.f == 0
    left = m.d.clock_sec.to_numpy()[k]
    band = np.select([left > 600, left > 480, left > 360, left > 240, left > 120], [0, 1, 2, 3, 4], 5)
    p = G.probability(m.X[k] @ m.b)[0]
    x = (
        pd.DataFrame({"c": m.pc[k] * 100 + band * 10 + m.d.stint_band.to_numpy()[k], "r": m.y[k] - p, "v": p * (1 - p)})
        .groupby("c")
        .sum()
    )
    return {"cells": len(x), "over_3": int((np.abs(x.r / np.sqrt(x.v)) > 3).sum())}


# ---------------------------------------------------------------- history of the records at one foul count
def history(d, starts, f):
    """'first', 'continuing' or 'returned' for every record with f fouls. Staying on court through a period start counts as a
    decision; leaving at one counts as leaving."""
    a = pd.DataFrame(
        {
            "game_id": starts.game_id,
            "player_id": starts.player_id,
            "period": starts.period,
            "kind": 0,
            "seq": np.arange(len(starts)),
            "fouls": starts.fouls,
            "left": starts.left_out,
            "row": -1,
        }
    )
    b = pd.DataFrame(
        {
            "game_id": d.game_id,
            "player_id": d.player_id,
            "period": d.period,
            "kind": 1,
            "seq": np.arange(len(d)),
            "fouls": d.fouls,
            "left": d.substituted,
            "row": np.arange(len(d)),
        }
    )
    s = pd.concat([a[a.fouls == f], b[b.fouls == f]]).sort_values(
        ["game_id", "player_id", "period", "kind", "seq"], kind="mergesort"
    )
    g = s.groupby(["game_id", "player_id"], sort=False)
    before, left = g.cumcount().to_numpy(), (g.left.cumsum() - s.left).to_numpy()
    label = np.full(len(d), "", dtype=object)
    k = s.row.to_numpy() >= 0
    label[s.row.to_numpy()[k]] = np.where(left > 0, "returned", np.where(before == 0, "first", "continuing"))[k]
    return label


def by_history(d, region, label):
    """Table D4: separate four-foul effects for first, continuing and returned records in Q3 and in Q4 and overtime."""
    four = (d.fouls == 4).to_numpy()
    split = {
        f"{h} {p}": four & (d.period_class == pc).to_numpy() & (label == h)
        for p, pc in Q.PERIODS.items()
        for h in ("continuing", "returned")
    }
    m = G.Model(d, region, split=split)
    V, V2 = m.covariance(), m.covariance("team_season")
    out = {}
    for p, pc in Q.PERIODS.items():
        rows = four & (d.period_class == pc).to_numpy()
        out[p] = {}
        for h in ("first", "continuing", "returned"):
            r = m.log_ratio(4, (pc,), add=() if h == "first" else (f"{h} {p}",))
            out[p][h] = {
                "share": float(np.mean(label[rows] == h)),
                **G.risk_ratio(r, V),
                "interval_game_and_team": G.risk_ratio(r, V2)["interval"],
            }
    return out


def first_decisions(d, region, labels):
    """First-decision terms at one to four fouls in Q3 and in Q4 and overtime (Supplement D.4)."""
    f, pc = d.fouls.to_numpy(), d.period_class.to_numpy()
    split = {}
    for p, c in Q.PERIODS.items():
        for k in (1, 2, 3):
            split[f"first {k} {p}"] = (f == k) & (pc == c) & (labels[k] == "first")
        split[f"later 4 {p}"] = (f == 4) & (pc == c) & (labels[4] != "first")
    m = G.Model(d, region, split=split)
    V, out = m.covariance(), {}
    for p, c in Q.PERIODS.items():
        first = {k: m.log_ratio(k, (c,), add=() if k == 4 else (f"first {k} {p}",)) for k in (2, 3, 4)}
        gap = {k: G.minus(first[k], m.log_ratio(k, (c,), add=(f"later 4 {p}",) if k == 4 else ())) for k in (2, 3, 4)}
        average = lambda x, ks: (np.mean([x[k][0] for k in ks]), np.mean([x[k][1] for k in ks], axis=0))
        out[p] = {
            f"first decision at four minus {n}": G.interval(G.minus(first[4], average(first, ks)), V)
            for n, ks in (("two and three", (2, 3)), ("three", (3,)))
        }
        out[p].update(
            {
                f"first minus later at four, minus the same at {n}": G.interval(G.minus(gap[4], average(gap, ks)), V)
                for n, ks in (("two and three", (2, 3)), ("three", (3,)))
            }
        )
    return out


# ---------------------------------------------------------------- one season
def by_starter(m, V):
    return {
        n: {k: G.risk_ratio(x, V) for k, x in m.readings(who).items() if k.startswith("4")}
        for n, who in (("starters", 1), ("non_starters", 0))
    }


def season_results(season):
    d, starts, _ = Q.load_nba(season)
    out = {}
    m = G.Model(d)
    region, used, reference = m.region, m.used, region_log_ratios(m)
    V2, small = m.covariance("team_season"), G.SmallSample(m)
    out["original"] = results(m)
    readings = m.readings()
    out["two_way"] = {
        k: {
            "se": G.interval(readings[k], V2)["se"],
            "se_small_sample": np.sqrt(small.variance(readings[k][1])),
            "degrees_of_freedom": small.degrees_of_freedom(readings[k][1]),
        }
        for k in TESTED
    }
    out["original"]["poorly_fitted_cells"] = poorly_fitted_cells(m)
    del m, small
    gc.collect()

    bad = set(pd.read_csv(DATA / "nba" / season / "games_over_120s_error.csv").game_id)
    lopsided_end = (d.period_class == 3) & (d.clock_sec <= 120) & (d.margin.abs() > 15)
    for name, keep in (
        ("without_games_over_120s_error", ~d.game_id.isin(bad)),
        ("strict_stoppages_only", d.strict_stoppage == 1),
        ("without_lopsided_last_two_minutes", ~lopsided_end),
        ("players_who_could_be_replaced", d.cannot_be_replaced == 0),
        ("without_timeouts", d.opportunity_type != "timeout"),
    ):
        x = G.Model(d[keep], region)
        out[name] = results(x)
        if name == "without_games_over_120s_error":
            y = region_log_ratios(x)
            out[name].update(
                regions=len(reference), largest_change_in_log_ratio=max(abs(y[k] - reference[k]) for k in reference)
            )
        del x
        gc.collect()

    for name, extra in (
        ("finer_clock", finer_clock(d)),
        ("finer_clock_and_late_game", {**finer_clock(d), **late_game_terms(d)}),
    ):
        out[name] = results(G.Model(d, region, extra=usable(d, extra, used)))
    m = G.Model(d, region, extra=flexible(d, used))
    out["flexible"] = {**results(m), "poorly_fitted_cells": poorly_fitted_cells(m)}
    del m
    gc.collect()

    m = G.Model(d, region, by_starter=True)
    out["starter_interaction"] = {
        "game": results(m),
        "game_and_team": criteria(m, m.covariance("team_season")),
        "four_fouls": by_starter(m, m.covariance()),
    }
    m = G.Model(d, region, extra=flexible(d, used), by_starter=True)
    out["flexible_starter_interaction"] = {"four_fouls": by_starter(m, m.covariance())}
    del m
    gc.collect()

    labels = {f: history(d, starts, f) for f in (1, 2, 3, 4)}
    out["history_of_four_foul_records"] = by_history(d, region, labels[4])
    out["first_decisions"] = first_decisions(d, region, labels)
    return out


def combined(result):
    """Equality across seasons (Supplement D.2, with Holm's adjustment) and averages of the two validation seasons (D.4)."""
    p, corrected = {}, {}
    for k in TESTED:
        x = [result[s]["original"]["risk_ratios"][k] for s in Q.NBA_SEASONS]
        t = [result[s]["two_way"][k] for s in Q.NBA_SEASONS]
        value = [v["log"] for v in x]
        p[k] = G.homogeneity(value, [v["se_log"] for v in x])
        corrected[k] = G.homogeneity(value, [v["se_small_sample"] for v in t], [v["degrees_of_freedom"] for v in t])

    def holm(q):
        order, rejected = sorted(q, key=q.get), []
        for i, k in enumerate(order):
            if q[k] > 0.05 / (len(q) - i):
                break
            rejected.append(k)
        return {"p": q, "rejected_after_Holm": rejected}

    average = {}
    for period in Q.PERIODS:
        average[period] = {}
        for k in result[VALIDATION[0]]["first_decisions"][period]:
            x = [result[s]["first_decisions"][period][k] for s in VALIDATION]
            w = np.array([1 / v["se"] ** 2 for v in x])
            mean, se = np.sum(w * [v["estimate"] for v in x]) / w.sum(), w.sum() ** -0.5
            average[period][k] = {"estimate": mean, "interval": [mean - G.Z * se, mean + G.Z * se]}
    return {
        "equality_across_seasons": {"game": holm(p), "game_and_team_small_sample": holm(corrected)},
        "first_decisions_two_validation_seasons": average,
    }


def main():
    result = {}
    for s in Q.NBA_SEASONS:
        result[s] = season_results(s)
        print(s, "done", flush=True)
    save("all_opportunities.json", clean({**result, "combined": combined(result)}))


if __name__ == "__main__":
    main()
