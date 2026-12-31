"""Repeated sequences of the same player (Supplement E.3 and E.4, Tables E4 and E5).

  python repeated_sequences.py                               writes repeated_sequences.json (under a minute)
  python repeated_sequences.py pairs PERIOD DELTA KAPPA      fits the pair model of E.4 for one setting, for example
                                                             pairs Q3 0.05 0 or pairs Q4OT 0.10 log1.5 (hours)
  python repeated_sequences.py pairs PERIOD DELTA KAPPA X    only the slack of Table E5 and the test at contrast X

Third and fourth fouls, three seasons together, followed through further fouls and aligned with the team's opportunities.
"""

import sys

import numpy as np
import pandas as pd

import estimate as E
import pair_model as P
import sequences as Q
from paths import save

D = E.D
DRIFT_SEED, PAIR_SEED, PAIR_REPLICATES = 20261206, 20261205, 99
ALIVE = [f"alive_{j}" for j in range(1, D + 1)]


def aligned(d, L, followed, period_class, foul, season):
    """Survival indicators at the team's opportunities 1 to 4 after the foul.

    A sequence needs at least three later opportunities for the player's team in the period. A missing record counts as a
    removal if the player has fouled out by then; any other missing or misplaced record excludes the sequence."""
    team = {k: np.unique(v) for k, v in d.groupby(["game_id", "period", "home"]).elapsed_sec}
    status, time = followed["status"]["through_further_fouls"], followed["time"]
    rows, excluded = [], {"fewer than three later opportunities": 0, "missing or misplaced record": 0}
    for k in np.flatnonzero((L.fouls == foul) & (L.period_class == period_class)):
        t0 = L.elapsed_sec[k]
        later = team[(L.game_id[k], L.period[k], L.home[k])]
        later = later[later > t0 + 1e-9]
        if len(later) < D - 1:
            excluded["fewer than three later opportunities"] += 1
            continue
        alive, ok = np.zeros(D), True
        for j in range(D):
            s, at = status[k, j], later[j - 1] if j else t0
            if s == Q.NOT_OBSERVED:
                ok = j > 0 and t0 + L.disqualified_after[k] <= at + 1e-9
                break
            if j and abs(time[k, j] - at) > 1e-6:
                ok = False
                break
            if s == Q.SUBSTITUTED:
                break
            alive[j] = 1
        if not ok:
            excluded["missing or misplaced record"] += 1
            continue
        rows.append((L.player_id[k], season, *alive, 0 < followed["further_foul"][k] <= D))
    return pd.DataFrame(rows, columns=["player_id", "season", *ALIVE, "further_foul"]), excluded


def moments(x):
    """Player-seasons with two or more sequences: player, mean survival (4) and mean joint survival of pairs (16)."""
    a, players, out = x[ALIVE].to_numpy(float), [], []
    for (player, _), rows in x.groupby(["player_id", "season"]).indices.items():
        m = len(rows)
        if m >= 2:
            s = a[rows]
            total = s.sum(0)
            players.append(player)
            out.append(np.r_[s.mean(0), ((np.outer(total, total) - s.T @ s) / (m * (m - 1))).ravel()])
    return np.array(players), np.array(out)


def joint_bootstrap(units, seed, replicates):
    """Yield the average moments of both foul groups when the players of the two groups are resampled together."""
    players = np.unique(np.concatenate([u[0] for u in units.values()]))
    where = {f: np.searchsorted(players, u[0]) for f, u in units.items()}
    rng, n = np.random.default_rng(seed), len(players)
    for _ in range(replicates):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        yield {f: (w[where[f]][:, None] * u[1]).sum(0) / w[where[f]].sum() for f, u in units.items()}


def hazards(m):
    S = np.r_[1.0, m[:D]]
    return 1 - S[1:] / S[:-1]


def collect():
    parts, dropped = {(p, f): [] for p in Q.PERIODS for f in (4, 3)}, {}
    for season in Q.NBA_SEASONS:
        d, starts, fouls = Q.load_nba(season)
        L, _ = Q.find_landmarks(d, starts, fouls)
        L = L[L.fouls.isin([2, 3, 4]) & L.period_class.isin([2, 3])].reset_index(drop=True)
        followed = Q.follow(d, L)
        for p, f in parts:
            x, e = aligned(d, L, followed, Q.PERIODS[p], f, season)
            parts[(p, f)].append(x)
            for k, v in e.items():
                dropped.setdefault((p, f), {}).setdefault(k, 0)
                dropped[(p, f)][k] += v
    return {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}, dropped


def table_e4():
    data, dropped = collect()
    out = {}
    for p in Q.PERIODS:
        units = {f: moments(data[(p, f)]) for f in (4, 3)}
        logs = {f: [] for f in units}
        for m in joint_bootstrap(units, DRIFT_SEED, E.REPLICATES):
            for f in units:
                logs[f].append(E.log_ratios(hazards(m[f])))
        point = {f: hazards(u[1].mean(0)) for f, u in units.items()}
        bound = E.lower_bound_on_drift(logs, {f: E.log_ratios(h) for f, h in point.items()})
        out[p] = {
            "players": len(np.unique(np.concatenate([u[0] for u in units.values()]))),
            "drift_bound": bound["bound"],
        }
        for f in units:
            x = data[(p, f)]
            size = x.groupby(["player_id", "season"]).size()
            out[p][f"foul {f}"] = {
                "sequences": len(x),
                "excluded": dropped[(p, f)],
                "player_seasons_with_two": int((size >= 2).sum()),
                "sequences_of_those": int(size[size >= 2].sum()),
                "share_with_a_further_foul": x.further_foul.mean(),
                "hazard": point[f],
                **bound["by_group"][f],
            }
    save("repeated_sequences.json", E.clean(out))


def pair_model(period, delta, kappa, contrast=None):
    data, _ = collect()
    units = {f: moments(data[(period, f)]) for f in (4, 3)}
    point = {f: u[1].mean(0) for f, u in units.items()}
    draws = np.array([np.r_[m[4], m[3]] for m in joint_bootstrap(units, PAIR_SEED, PAIR_REPLICATES)])
    n = len(np.unique(np.concatenate([u[0] for u in units.values()])))
    r = P.invert(
        point[4], point[3], draws, n, float(delta), np.log(1.5) if kappa == "log1.5" else float(kappa), contrast
    )
    save(f"pair_model/{period}_{delta}_{kappa}.json", E.clean(r))


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        table_e4()
    elif a[0] == "pairs" and len(a) in (4, 5):
        pair_model(a[1], a[2], a[3], float(a[4]) if len(a) == 5 else None)
    else:
        sys.exit(__doc__)
