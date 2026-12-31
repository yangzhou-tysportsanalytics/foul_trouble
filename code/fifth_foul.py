"""Fifth fouls in the fourth quarter and overtime of NBA games (Table C16; Supplement C.8).

Writes fifth_foul.json. Fifth fouls are compared with
  main           second or third fouls, as fourth fouls are in article Table 2
  Q4_only        second or third fouls, without overtime
  fourth_fouls   fourth fouls
  first_fouls    first fouls, as in Table C15
Observation stops before the next foul. After a fifth foul that is the sixth, which removes the player by rule and is not
counted as a substitution. Running time: under a minute."""

import numpy as np

import estimate as E
import further_checks as F
import sequences as Q
from paths import save

COMPARISONS = {
    "main": {"comparison": (2, 3)},
    "Q4_only": {"comparison": (2, 3), "regulation": True},
    "fourth_fouls": {"comparison": (4,)},
    "first_fouls": {"comparison": (1,)},
}


def quantities(sample, w):
    """One replicate: hazards, summaries and the range allowed by censored sequences; None if undefined."""
    r = sample.estimate(w)
    if r is None:
        return None
    first, pooled = r["difference"]["first"], r["difference"]["pooled"]
    return {
        **{f"hazard.{g}": r[g]["hazard"][: E.D] for g in E.GROUPS},
        "first": first,
        "pooled": pooled,
        "G4": r["difference"]["G4"],
        "pooled_to_first": pooled / first if first else np.nan,
        **{f"censoring_range.{k}": v for k, v in F.censoring_range(sample, w, first).items()},
    }


def endings(sample, L, status):
    """Sequences that stop before the fourth opportunity without a substitution, by what stopped them."""
    in_period = (L.disqualified_after <= L.clock_sec + 1e-9).to_numpy()
    out = {}
    for g, m in sample.member.items():
        s = status["status"]["main"][m][:, : E.D]
        stopped = ~(s == Q.SUBSTITUTED).any(1) & ((s >= Q.STAYED).sum(1) < E.D)
        foul = status["reason"]["main"][m] == "foul"
        sixth = ~foul & in_period[m]
        out[g] = {
            "further foul": int((stopped & foul).sum()),
            "sixth foul": int((stopped & sixth).sum()),
            "period end or ejection": int((stopped & ~foul & ~sixth).sum()),
        }
    return out


def analyse(L, status, threshold=5, period_class=3, comparisons=COMPARISONS):
    """All comparisons on the same game resamples."""
    samples = {
        k: E.Comparison(
            L,
            status["status"]["main"],
            period_class,
            threshold=threshold,
            comparison=c["comparison"],
            only=(L.period <= 4).to_numpy() if c.get("regulation") else None,
        )
        for k, c in comparisons.items()
    }
    weights, reps = E.cluster_weights(L.game_id), {k: [] for k in samples}
    for w in weights:
        for k, s in samples.items():
            reps[k].append(quantities(s, w))
    out = {}
    for k, s in samples.items():
        point = quantities(s, np.ones(len(L)))
        interval, undefined = E.percentile(reps[k])
        r = s.estimate()
        empty = max(r[g]["empty_cell_weight"][: E.D].max() for g in E.GROUPS)
        if not (interval["first"][0] > 0 or interval["first"][1] < 0):  # ratio only if the first difference is clear
            point["pooled_to_first"], interval["pooled_to_first"] = np.nan, [np.nan, np.nan]
        out[k] = {
            "sequences": s.size(),
            "at_risk": {g: r[g]["at_risk"][: E.D] for g in E.GROUPS},
            "endings": endings(s, L, status),
            "estimate": point,
            "interval": interval,
            "undefined": undefined,
            "level_of_merging": s.level,
            "empty_cell_weight": empty,
            "flagged": bool(
                s.size()["threshold"] < F.FEW
                or empty > F.LARGE_EMPTY
                or undefined["G4"] / E.REPLICATES > F.LARGE_UNDEFINED
            ),
        }
    return out


def season_result(season):
    d, starts, fouls = Q.load_nba(season)
    L, _ = Q.find_landmarks(d, starts, fouls)
    L = L[L.period_class == Q.PERIODS["Q4OT"]].reset_index(drop=True)
    return analyse(L, Q.follow(d, L))


def main():
    save("fifth_foul.json", E.clean({season: season_result(season) for season in Q.NBA_SEASONS}))


if __name__ == "__main__":
    main()
