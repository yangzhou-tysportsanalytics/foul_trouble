"""Lower bound on selection between the first two opportunities (article Section 4.3; Supplement E.6, Tables E7-E10).

  python selection.py             writes selection.json (NBA)
  python selection.py simulate    writes selection_simulation.json (four synthetic settings)

A unit is a player-season. V_cell is the variance of the first hazard between cells, corrected for binomial sampling.
V_pair averages products of residuals over ordered pairs of a unit's sequences in different games. With q the share of
sequences in units with two or more games, v_q = (V_cell + q V_pair) / (1 - h1) and v replaces q by 1."""

import sys

import numpy as np
import pandas as pd

import estimate as E
import sequences as Q
from paths import save

SEED, REPLICATES = 20261218, 999
SHARES = ("share_q", "share", "share_cells_only")


class Group:
    """Sequences of one fouls group: status at the first two opportunities, cell, unit and game."""

    def __init__(self, status, cell, unit, game, player=None):
        self.at_risk, self.event = (status[:, :2] >= 0).astype(float), (status[:, :2] == 1).astype(float)
        self.cell, self.n_cells = np.asarray(cell), int(np.max(cell)) + 1
        self.unit, self.n_units = np.asarray(unit), int(np.max(unit)) + 1
        self.player = player
        first, second, same = [], [], 0
        for rows in pd.Series(np.arange(len(self.unit))).groupby(self.unit).indices.values():
            a, b = (x.ravel() for x in np.meshgrid(rows, rows, indexing="ij"))
            differ = np.asarray(game)[a] != np.asarray(game)[b]
            first.append(a[differ])
            second.append(b[differ])
            same += int((~differ).sum()) - len(rows)
        self.a, self.b, self.same_game_pairs = np.concatenate(first), np.concatenate(second), same
        self.pair_unit = self.unit[self.a]
        paired = np.zeros(len(self.unit), bool)
        paired[self.a] = True
        self.sequences = np.bincount(self.unit[paired], minlength=self.n_units).astype(float)
        self.pairs = np.bincount(self.pair_unit, minlength=self.n_units).astype(float)

    def estimate(self, units=None):
        """All statistics, with one weight per unit."""
        u = np.ones(self.n_units) if units is None else units
        w = u[self.unit]
        if w.sum() <= 0 or len(self.a) == 0:
            return None
        count = lambda x: np.bincount(self.cell, w * x, self.n_cells)
        size = np.bincount(self.cell, w, self.n_cells)
        p = size / size.sum()
        h = [
            np.divide(count(self.event[:, j]), n, out=np.zeros(self.n_cells), where=n > 0)
            for j in (0, 1)
            for n in [count(self.at_risk[:, j])]
        ]
        s1, s2 = (p * (1 - h[0])).sum(), (p * (1 - h[0]) * (1 - h[1])).sum()
        if s1 <= 0:
            return None
        h1, h2 = 1 - s1, 1 - s2 / s1
        mean, used = h[0], size > 0
        raw = (p * (mean - h1) ** 2)[used].sum()
        sampling = np.where(
            size > 1, mean * (1 - mean) / np.where(size > 1, size - 1, 1), (mean - h1) ** 2 / np.maximum(1 - p, 1e-12)
        )
        v_cell = raw - (p * (1 - p) * sampling)[used].sum()
        r = self.event[:, 0] - mean[self.cell]
        product = np.divide(
            np.bincount(self.pair_unit, r[self.a] * r[self.b], self.n_units),
            self.pairs,
            out=np.zeros(self.n_units),
            where=self.pairs > 0,
        )
        n = (u * self.sequences).sum()
        if n <= 0:
            return None
        v_pair, q = (u * self.sequences * product).sum() / n, n / w.sum()
        x = {
            "hazard_1": h1,
            "hazard_2": h2,
            "decline": h1 - h2,
            "V_cell_uncorrected": raw,
            "V_cell": v_cell,
            "V_pair": v_pair,
            "q": q,
            "statistic_q": (v_cell + q * v_pair) / (1 - h1),
            "statistic": (v_cell + v_pair) / (1 - h1),
            "statistic_cells_only": v_cell / (1 - h1),
        }
        return with_shares(x)

    def counts(self):
        size = np.bincount(self.cell)
        return {
            "sequences": len(self.unit),
            "player_seasons": len(np.unique(self.unit)),
            "pairs": len(self.a),
            "pairs_in_one_cell": int((self.cell[self.a] == self.cell[self.b]).sum()),
            "same_game_pairs_excluded": self.same_game_pairs,
            "median_cell_size": np.median(size[size > 0]),
            "cells_with_one_sequence": int((size == 1).sum()),
        }


def with_shares(x):
    for name, stat in zip(SHARES, ("statistic_q", "statistic", "statistic_cells_only")):
        x[name] = x[stat] / x["decline"] if x["decline"] > 0 else np.nan
    for name, stat in (("change_q", "statistic_q"), ("change", "statistic")):
        x[name] = x[stat] - x["decline"]
    return x


def average(estimates):
    """Equal-weight mean over seasons; a share is the mean statistic divided by the mean decline."""
    if any(e is None for e in estimates):
        return None
    keys = ("decline", "V_cell", "V_pair", "statistic_q", "statistic", "statistic_cells_only")
    return with_shares({k: float(np.mean([e[k] for e in estimates])) for k in keys})


def shifted_interval(point, reps):
    """Percentile interval moved by the difference between the estimate and the bootstrap mean. A share gets an interval
    only if the decline is positive in every replicate."""
    out = {}
    for k in point:
        x = np.array([np.nan if r is None else r[k] for r in reps], float)
        missing = np.isnan(x).sum()
        if missing > (0 if k in SHARES else E.MAX_UNDEFINED):
            out[k] = [np.nan, np.nan]
        else:
            out[k] = np.nanquantile(x, [0.025, 0.975]) - (np.nanmean(x) - point[k])
    return out


def analyse(point, draw, n, rng, replicates=REPLICATES):
    reps = [draw(np.bincount(rng.integers(0, n, n), minlength=n).astype(float)) for _ in range(replicates)]
    return {"estimate": point, "interval": shifted_interval(point, reps)}


def nba():
    groups, result = {}, {}
    for season in Q.NBA_SEASONS:
        d, starts, fouls = Q.load_nba(season)
        L, _ = Q.find_landmarks(d, starts, fouls)
        L = L[L.fouls.isin([2, 3, 4]) & L.period_class.isin([2, 3])].reset_index(drop=True)
        status = Q.follow(d, L)["status"]
        for p, pc in Q.PERIODS.items():
            for g, m in (s := E.Comparison(L, status["main"], pc)).member.items():
                unit, player = pd.factorize(L.player_id.to_numpy()[m])
                for rule in Q.RULES:
                    groups[(season, p, g, rule)] = Group(
                        status[rule][m], s.cell[g], unit, L.game_id.to_numpy()[m], player
                    )
    for i, season in enumerate(Q.NBA_SEASONS + ("average",)):
        result[season] = {}
        for p, pc in Q.PERIODS.items():
            result[season][p] = {}
            for a, g in enumerate(E.GROUPS):
                result[season][p][g] = {}
                for b, rule in enumerate(Q.RULES):
                    rng = np.random.default_rng([SEED, 9 if season == "average" else i, pc, a, b])
                    if season == "average":
                        G = [groups[(s, p, g, rule)] for s in Q.NBA_SEASONS]
                        players = np.unique(np.concatenate([x.player for x in G]))
                        where = [np.searchsorted(players, x.player) for x in G]
                        o = analyse(
                            average([x.estimate() for x in G]),
                            lambda w: average([x.estimate(w[k]) for x, k in zip(G, where)]),
                            len(players),
                            rng,
                        )
                    else:
                        G = groups[(season, p, g, rule)]
                        o = {"counts": G.counts(), **analyse(G.estimate(), G.estimate, G.n_units, rng)}
                    result[season][p][g][rule] = o
        print(season, "done", flush=True)
    save("selection.json", E.clean(result))


# ---------------------------------------------------------------- simulation
def synthetic(rng, sd_cell, sd_player, sd_game, n_target=1150, n_cells=36, target=0.46):
    """One season of fourth fouls in the third quarter with known initial probabilities. Returns the group and the true
    selection term. Variation is normal on the logit scale: between cells, players and games."""
    share = np.exp(rng.normal(0, 0.8, n_cells))
    share /= share.sum()
    cell_effect = rng.normal(0, sd_cell, n_cells) if sd_cell > 0 else np.zeros(n_cells)
    sizes = []
    while sum(sizes) < n_target:
        sizes.append(int(rng.choice([1, 2, 3, 4, 5, 6], p=[0.35, 0.20, 0.15, 0.12, 0.10, 0.08])))
    unit = np.repeat(np.arange(len(sizes)), sizes)
    n = len(unit)
    game, g, k = np.zeros(n, int), 0, 0
    for m in sizes:
        for t in range(m):
            if t == 0 or rng.random() >= 0.15:  # with probability .15 a sequence falls in the player's previous game
                g += 1
            game[k] = g
            k += 1
    cell = rng.choice(n_cells, n, p=share)
    player = rng.normal(0, sd_player, len(sizes)) if sd_player > 0 else np.zeros(len(sizes))
    night = rng.normal(0, sd_game, g + 1) if sd_game > 0 else np.zeros(g + 1)
    h = 1 / (1 + np.exp(-(np.log(target / (1 - target)) + cell_effect[cell] + player[unit] + night[game])))
    first = rng.random(n) < h
    status = np.zeros((n, 2), np.int8)
    status[first, 0] = 1
    censored = ~first & (rng.random(n) < 0.10)
    second = ~first & ~censored & (rng.random(n) < 1 / (1 + np.exp(-(np.log(h / (1 - h)) - 0.5))))
    status[first | censored, 1] = -1
    status[second, 1] = 1
    return Group(status, cell, unit, game), h.var() / (1 - h.mean())


SETTINGS = {
    "no variation": (0, 0, 0),
    "cells": (0.6, 0, 0),
    "cells and players": (0.6, 0.8, 0),
    "cells, players and games": (0.6, 0.7, 0.7),
}


def simulate(datasets=400, interval_datasets=200):
    rng, out = np.random.default_rng(SEED + 3), {}
    for name, sd in SETTINGS.items():
        x = []
        for _ in range(datasets):
            G, truth = synthetic(rng, *sd)
            e = G.estimate()
            x.append([e["statistic"] - truth, e["statistic_q"] - truth])
        x = np.array(x)
        out[name] = {
            k: {"mean_error": x[:, j].mean(), "standard_error": x[:, j].std(ddof=1) / np.sqrt(datasets)}
            for j, k in enumerate(("statistic", "statistic_q"))
        }
        print(name, "done", flush=True)
    for name in ("no variation", "cells and players"):
        above = np.zeros(2)
        for _ in range(interval_datasets):
            G, truth = synthetic(rng, *SETTINGS[name])
            i = analyse(G.estimate(), G.estimate, G.n_units, rng)["interval"]
            above += [i["statistic"][0] > truth, i["statistic_q"][0] > truth]
        for k, v in zip(("statistic", "statistic_q"), above):
            out[name][k]["share_of_lower_limits_above_truth"] = v / interval_datasets
        print(name, "intervals done", flush=True)
    save("selection_simulation.json", E.clean(out))


if __name__ == "__main__":
    simulate() if sys.argv[1:] == ["simulate"] else nba()
