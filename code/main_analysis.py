"""Fourth fouls against second or third fouls in the NBA (Tables 2, B1, C1-C6, C8-C10 and Figure 1; Supplement C.4, C.5).

Writes main_analysis.json: for each season and period class, estimates and 95% intervals under
  stoppages  all_recorded   every recorded opportunity
             strict         later opportunities need evidence of a stoppage other than the substitution itself
  rule       main           observation stops before the next foul
             through_further_fouls
  empty_cells_renormalised  main rule, all recorded stoppages, hazards averaged over the cells that still hold a sequence
Every variant uses the same game resamples. Running time: a few minutes."""

import numpy as np

import estimate as E
import sequences as Q
from paths import save


def quantities(r):
    """Estimates of one replicate or of the full sample, with the quantities derived from them."""
    if r is None:
        return None
    logs = {g: {"log_ratio": E.log_ratios(r[g]["hazard"]), "hazard_change": np.diff(r[g]["hazard"])} for g in E.GROUPS}
    return E.flat({**r, "horizon": E.horizons(r), "drift": logs})


def censoring(sample, status, reason):
    """Number of sequences that stop at opportunities 1 to 4 without a substitution, by reason."""
    out = {}
    for g, m in sample.member.items():
        s, why = status[m], reason[m]
        last = (s >= Q.STAYED).sum(1)
        stopped = ~(s == Q.SUBSTITUTED).any(1)
        out[g] = {
            str(j + 1): {w: int((stopped & (last == j) & (why == w)).sum()) for w in ("foul", "end")}
            for j in range(E.D)
        }
    return out


def block(point, draws, sample):
    interval, undefined = E.percentile(draws)
    drift = {g: [np.full(3, np.nan) if r is None else r[f"drift.{g}.log_ratio"] for r in draws] for g in E.GROUPS}
    return {
        "level_of_merging": sample.level,
        "sequences": sample.size(),
        "estimate": point,
        "interval": interval,
        "undefined": undefined,
        "drift_bound": E.lower_bound_on_drift(drift, {g: point[f"drift.{g}.log_ratio"] for g in E.GROUPS}),
    }


def skipped(d, L, status, sample):
    """Opportunities 2 to 5 under observation in the main analysis that the strict rule skips, and those with a substitution."""
    index, strict, out = Q.rows_by_player_period(d), d.strict_stoppage.to_numpy(), {}
    for g, m in sample.member.items():
        n = np.zeros(2, int)
        for k in m:
            rows = index[(L.game_id[k], L.player_id[k], L.period[k])]
            rows = rows[np.searchsorted(rows, L.row[k]) :][: Q.HORIZON]
            for j in range(1, len(rows)):
                if status[k, j] >= Q.STAYED and strict[rows[j]] == 0:
                    n += [1, status[k, j] == Q.SUBSTITUTED]
        out[g] = {"skipped": int(n[0]), "stopped_at_a_skipped_substitution": int(n[1])}
    return out


def main():
    result, for_average = {}, {}
    for season in Q.NBA_SEASONS:
        d, starts, fouls = Q.load_nba(season)
        L, excluded = Q.find_landmarks(d, starts, fouls)
        L = L[L.fouls.isin([2, 3, 4]) & L.period_class.isin([2, 3])].reset_index(drop=True)
        followed = {"all_recorded": Q.follow(d, L), "strict": Q.follow(d, L, keep=d.strict_stoppage.to_numpy())}
        samples = {
            (p, s, r): E.Comparison(L, followed[s]["status"][r], pc)
            for p, pc in Q.PERIODS.items()
            for s in followed
            for r in Q.RULES
        }
        draws = {k: [] for k in samples}
        renormalised = {p: [] for p in Q.PERIODS}
        for w in E.cluster_weights(L.game_id):
            for k, sample in samples.items():
                draws[k].append(quantities(sample.estimate(w)))
            for p in Q.PERIODS:
                r = samples[(p, "all_recorded", "main")].estimate(w, renormalise=True)
                renormalised[p].append(None if r is None else E.flat(r))
        out = {}
        for p in Q.PERIODS:
            out[p] = {
                s: {
                    r: block(quantities(samples[(p, s, r)].estimate()), draws[(p, s, r)], samples[(p, s, r)])
                    for r in Q.RULES
                }
                for s in followed
            }
            base = samples[(p, "all_recorded", "main")]
            for r in Q.RULES:
                f = followed["all_recorded"]
                out[p]["all_recorded"][r]["censored_at"] = censoring(base, f["status"][r], f["reason"][r])
            interval, undefined = E.percentile(renormalised[p])
            out[p]["empty_cells_renormalised"] = {
                "estimate": E.flat(base.estimate(renormalise=True)),
                "interval": interval,
                "undefined": undefined,
            }
            out[p]["strict_rule"] = skipped(d, L, followed["all_recorded"]["status"]["main"], base)
            for_average.setdefault(p, []).append((quantities(base.estimate()), draws[(p, "all_recorded", "main")]))
        result[season] = out
        print(season, "done", flush=True)
    average = {}
    for p, seasons in for_average.items():
        average[p] = {}
        for g in E.GROUPS:
            for name, key in (("B", f"{g}.B"), ("V", f"{g}.V")):
                x = np.array([[r[key] for r in reps] for _, reps in seasons])
                average[p][f"{g}.{name}"] = {
                    "mean": np.mean([pt[key] for pt, _ in seasons]),
                    "interval": np.quantile(x.mean(0), [0.025, 0.975]),
                }
    save("main_analysis.json", E.clean({**result, "average_over_seasons": average}))


if __name__ == "__main__":
    main()
