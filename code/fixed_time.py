"""Substitution within 60 and 120 seconds of a fourth foul (Table D1; Supplement D.1) and landmark counts (A.3).

Writes fixed_time.json. A window needs that much playing time left in the period. A sixth foul before a substitution is a
competing event. The comparison group (second and third fouls) is standardised as in the main analysis, with the clock bands
taken at the end of the window. A replicate that draws no comparison landmark in one of the fourth-foul cells is discarded.
"""

import numpy as np
import pandas as pd

import estimate as E
import sequences as Q
from paths import save

SEED, WINDOWS = 20261123, (60, 120)


def add_times(L, d, starts, fouls):
    """Seconds from the landmark to the player's first substitution in the period, and whether he was off court by its end."""
    subs = d[d.substituted == 1].groupby(["game_id", "player_id", "period"]).elapsed_sec.apply(np.sort)
    left_out = set(starts[starts.left_out == 1][["game_id", "player_id", "period"]].itertuples(index=False, name=None))
    wait = np.full(len(L), np.inf)
    for k, (g, p, q, t) in enumerate(zip(L.game_id, L.player_id, L.period, L.elapsed_sec)):
        if (g, p, q) in subs.index:
            later = subs[(g, p, q)]
            later = later[later >= t - 1e-9]
            if len(later):
                wait[k] = later[0] - t
    out = np.isfinite(wait) | np.array([(g, p, q + 1) in left_out for g, p, q in zip(L.game_id, L.player_id, L.period)])
    at = fouls.groupby(["game_id", "player_id", "fouls_after"]).elapsed_sec.min()
    foul_time = at.reindex(pd.MultiIndex.from_frame(L[["game_id", "player_id", "fouls"]])).to_numpy()
    return L.assign(wait=wait, off_by_end=out, at_foul_time=~(np.abs(L.elapsed_sec - foul_time) > 1e-6))


class Window:
    def __init__(self, L, period_class, w):
        ok = ((L.period_class == period_class) & (L.clock_sec >= w)).to_numpy()
        self.t = np.flatnonzero(ok & (L.fouls == 4))
        self.c = np.flatnonzero(ok & L.fouls.isin([2, 3]))
        self.event = ((L.wait <= w) & (L.wait <= L.disqualified_after)).to_numpy(float)
        shifted = L.assign(clock_sec=L.clock_sec - w)
        for level in range(4):
            code = E.cells(shifted, level)
            if set(code[self.t]) <= set(code[self.c]):
                break
        _, inverse = np.unique(code, return_inverse=True)
        self.cell, self.n, self.level = inverse, inverse.max() + 1, level
        self.needed = np.unique(inverse[self.t])  # cells with a fourth foul in the full sample

    def estimate(self, w):
        t, c = self.t, self.c
        count = lambda k, x: np.bincount(self.cell[k], x, self.n)
        mass, n, e = count(t, w[t]), count(c, w[c]), count(c, w[c] * self.event[c])
        after = (w[t] * self.event[t]).sum() / w[t].sum()
        raw = (w[c] * self.event[c]).sum() / w[c].sum()
        p = np.divide(e, n, out=np.zeros(self.n), where=n > 0)
        adjusted = np.nan if np.any(n[self.needed] <= 0) else (mass * p).sum() / mass.sum()
        return {
            "after_fourth_foul": after,
            "comparison_raw": raw,
            "comparison_adjusted": adjusted,
            "difference_raw": after - raw,
            "difference_adjusted": after - adjusted,
        }


def main():
    result = {}
    for season in Q.NBA_SEASONS:
        d, starts, fouls = Q.load_nba(season)
        L, excluded = Q.find_landmarks(d, starts, fouls)
        L = add_times(L, d, starts, fouls)
        windows = {(p, w): Window(L, pc, w) for p, pc in Q.PERIODS.items() for w in WINDOWS}
        reps = {k: [] for k in windows}
        between = {w: [] for w in WINDOWS}
        for weight in E.cluster_weights(L.game_id, SEED):
            for k, x in windows.items():
                reps[k].append(x.estimate(weight))
            for w in WINDOWS:
                between[w].append(
                    {"x": reps[("Q3", w)][-1]["difference_adjusted"] - reps[("Q4OT", w)][-1]["difference_adjusted"]}
                )
        out = {
            "landmarks": len(L),
            "excluded_at_a_period_start": excluded,
            "landmarks_not_at_the_foul_itself": int((~L.at_foul_time).sum()),
        }
        one = np.ones(len(L))
        for (p, w), x in windows.items():
            interval, undefined = E.percentile(reps[(p, w)])
            out.setdefault(f"{w} seconds", {})[p] = {
                "fourth_fouls": len(x.t),
                "level_of_merging": x.level,
                "estimate": x.estimate(one),
                "interval": interval,
                "undefined": undefined,
            }
        for w in WINDOWS:
            y = out[f"{w} seconds"]
            interval, undefined = E.percentile(between[w])
            y["Q3 minus Q4OT, adjusted"] = {
                "estimate": y["Q3"]["estimate"]["difference_adjusted"] - y["Q4OT"]["estimate"]["difference_adjusted"],
                "interval": interval["x"],
                "undefined": undefined["x"],
            }
        third = L[L.period_class == 2]
        out["off_court_by_the_end_of_Q3"] = {str(f): third[third.fouls == f].off_by_end.mean() for f in (2, 3, 4)}
        result[season] = out
        print(season, "done", flush=True)
    save("fixed_time.json", E.clean(result))


if __name__ == "__main__":
    main()
