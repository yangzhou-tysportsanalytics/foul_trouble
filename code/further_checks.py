"""Checks of the NBA comparison (Tables B1, C5, C11-C15; Supplement C.2, C.4, C.5 and C.6).

Writes further_checks.json. For each season:
  steps               contribution of each transition to G4, and the first step's share
  censoring_range     range of G4 allowed by censored sequences, and the difference over observed opportunities only
  resampling          intervals for G4 and B with players or team-seasons as the resampling units
  without_large_errors, by_foul_number, by_starting_status, first_half      the comparison repeated on other samples
and, from the point estimates of main_analysis.json, drift_share and unrecorded_stoppages."""

import numpy as np
import pandas as pd

import estimate as E
import sequences as Q
from paths import DATA, load, save

CLUSTER_SEEDS = {"player": 20261207, "team_season": 20261208}
FEW, LARGE_EMPTY, LARGE_UNDEFINED = 30, 0.10, 0.05  # flags of Tables C12 to C15


# ---------------------------------------------------------------- C.2 and C.6
def steps(r):
    """Article equation (4): contributions of transitions 1-2, 2-3 and 3-4, threshold minus comparison group."""
    x = {}
    for g in E.GROUPS:
        S = np.r_[1.0, r[g]["stay"][:3]]
        x[g] = np.array([S[j:].sum() for j in (1, 2, 3)]) / S.sum() * np.diff(r[g]["hazard"][:4])
    d = x["threshold"] - x["comparison"]
    return {"contribution": d, "first_step_share": d[0] / d.sum()}


def censoring_range(sample, w, first):
    """Range of G4 when censored sequences are completed in the two most extreme ways (Supplement C.6)."""
    mass = np.bincount(sample.cell["threshold"], w[sample.member["threshold"]], sample.n_cells)
    mass = mass / mass.sum()
    low, high, observed = {}, {}, {}
    for g, m in sample.member.items():
        c, wt = sample.cell[g], w[m]
        n = np.bincount(c, wt, sample.n_cells)
        wt = wt * np.divide(mass, n, out=np.zeros_like(mass), where=n > 0)[c]
        seen, event = sample.at_risk[g][:, :4].sum(1), sample.event[g][:, :4].any(1)
        cut = ~event & (seen < 4)
        e, r, lost, missing = (wt * event).sum(), (wt * seen).sum(), (wt * cut).sum(), (wt * cut * (4 - seen)).sum()
        low[g], high[g], observed[g] = e / (r + missing), (e + lost) / (r + lost), e / r
    return {
        "lower": low["threshold"] - high["comparison"] - first,
        "upper": high["threshold"] - low["comparison"] - first,
        "observed_opportunities": observed["threshold"] - observed["comparison"],
    }


# ---------------------------------------------------------------- C.7
def summary(r):
    if r is None:
        return None
    first, whole = r["difference"]["first"], r["difference"]["pooled"]
    return {
        "first": first,
        "pooled": whole,
        "G4": r["difference"]["G4"],
        "pooled_to_first": whole / first if first else np.nan,
    }


def compare(samples, games, contrast=None):
    """Joint game bootstrap of several comparisons. games: game of each landmark behind the samples' row numbers.
    contrast: name of the first sample minus the second, also reported."""

    def once(w=None):
        x = {k: summary(s.estimate(w)) for k, s in samples.items()}
        if contrast:
            a, b = x.values()
            x[contrast] = None if a is None or b is None else {q: a[q] - b[q] for q in ("first", "pooled", "G4")}
        return x

    point, reps = once(), [once(w) for w in E.cluster_weights(games)]
    out = {}
    for k, v in point.items():
        interval, undefined = E.percentile([r[k] for r in reps])
        out[k] = {"estimate": v, "interval": interval, "undefined": undefined}
        if k in samples:
            s, r = samples[k], samples[k].estimate()
            empty = max(r[g]["empty_cell_weight"][:4].max() for g in E.GROUPS)
            out[k].update(
                sequences=s.size(),
                level_of_merging=s.level,
                empty_cell_weight=empty,
                flagged=bool(
                    s.size()["threshold"] < FEW or empty > LARGE_EMPTY or undefined["G4"] / len(reps) > LARGE_UNDEFINED
                ),
            )
            if not (
                interval["first"][0] > 0 or interval["first"][1] < 0
            ):  # ratio only if the first difference is clear
                out[k]["estimate"]["pooled_to_first"] = out[k]["interval"]["pooled_to_first"] = np.nan
    if contrast:
        out[contrast]["flagged"] = any(out[k]["flagged"] for k in samples)
    return out


def season_checks(season):
    d, starts, fouls = Q.load_nba(season)
    every, _ = Q.find_landmarks(d, starts, fouls)
    L = every[every.fouls.isin([2, 3, 4]) & every.period_class.isin([2, 3])].reset_index(drop=True)
    status = Q.follow(d, L)["status"]["main"]
    bad = L.game_id.isin(pd.read_csv(DATA / "nba" / season / "games_over_120s_error.csv").game_id).to_numpy()
    out = {}
    for p, pc in Q.PERIODS.items():
        o = out[p] = {}
        sample = E.Comparison(L, status, pc)

        def both(w):
            r = sample.estimate(w)
            return E.flat({"steps": steps(r), "censoring_range": censoring_range(sample, w, r["difference"]["first"])})

        point, reps = both(np.ones(len(L))), [both(w) for w in E.cluster_weights(L.game_id)]
        o["steps_and_censoring"] = {"estimate": point, "interval": E.percentile(reps)[0]}
        o["resampling"] = {}
        for unit, label in (("player", L.player_id), ("team_season", L.team_season)):
            reps = [sample.estimate(w) for w in E.cluster_weights(label, CLUSTER_SEEDS[unit])]
            interval, undefined = E.percentile(
                [{"G4": r["difference"]["G4"], "B_threshold": r["threshold"]["B"]} for r in reps]
            )
            o["resampling"][unit] = {"clusters": label.nunique(), "interval": interval, "undefined": undefined}
        ok = L[~bad].reset_index(drop=True)
        o["without_large_errors"] = compare({"all": E.Comparison(ok, status[~bad], pc)}, ok.game_id)["all"]
        o["by_foul_number"] = compare(
            {f"4 v. {k}": E.Comparison(L, status, pc, comparison=(k,)) for k in (2, 3)}, L.game_id
        )
        o["by_starting_status"] = compare(
            {n: E.Comparison(L, status, pc, only=L.starter == v) for n, v in (("starters", 1), ("non_starters", 0))},
            L.game_id,
            "difference",
        )
    out["first_half"] = {}
    for name, f, pc in (("second foul, Q1", 2, 0), ("third foul, Q2", 3, 1)):
        X = every[every.fouls.isin([1, f]) & (every.period_class == pc)].reset_index(drop=True)
        s = E.Comparison(X, Q.follow(d, X)["status"]["main"], pc, threshold=f, comparison=(1,))
        out["first_half"][name] = compare({"all": s}, X.game_id)["all"]
    return out


# ---------------------------------------------------------------- from the point estimates
def from_point_estimates(season):
    """Third quarter: Table B1 and the limit for unrecorded stoppages (Supplement C.4)."""
    e = load("main_analysis.json")[season]["Q3"]["all_recorded"]["main"]["estimate"]
    a, b = e["threshold.hazard"][:2]
    c1 = e["comparison.hazard"][0]
    return {
        "drift_share": {f"{x:.2f}": max(0.0, a - np.exp(x) * b) / (a - b) for x in (0.05, 0.10, 0.25, 0.50)},
        "hazard_ratio": b / a,
        "drift_without_selection": np.log(a / b),
        "unrecorded_stoppages": {
            "upper_limit_of_G4": e["threshold.B"] + c1 - c1 / (4 - 3 * c1),
            "difference_within_four_opportunities": e["comparison.stay"][3] - e["threshold.stay"][3],
        },
    }


def main():
    result = {}
    for season in Q.NBA_SEASONS:
        result[season] = {**season_checks(season), "from_point_estimates": from_point_estimates(season)}
        print(season, "done", flush=True)
    save("further_checks.json", E.clean(result))


if __name__ == "__main__":
    main()
