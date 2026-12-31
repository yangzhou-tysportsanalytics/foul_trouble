"""Conditional logistic regression among team-mates at one stoppage (Supplement D.4 and D.5). Writes conditional_logit.json.

A stratum holds the players of one team at one opportunity and contributes if some, but not all, of them left. Within it the
log odds of leaving depend on the foul effects of the model in D.2, time in the stint and starting status, with a separate
starting-status effect at four fouls in Q3 and in Q4 and overtime. The reported log odds ratios are means over the four-foul
records in contributing strata, with intervals clustered by game."""

from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

import grouped_time_model as G
import sequences as Q
from paths import save

FOUR = {"Q3": 2, "Q4OT": 3}


def design(d):
    region = G.regions(d)
    f, p, s = d.fouls.to_numpy(), d.period_class.to_numpy(), d.starter.to_numpy(float)
    own = np.array([region.get(k, "") for k in zip(f, p, d.margin_band)], dtype=object)
    x = {r: own == r for r in sorted(set(region.values()))}
    x.update({f"stint {k}": d.stint_band.to_numpy() == k for k in range(1, 5)})
    x.update(starter=s, **{f"starter, four fouls, {q}": s * ((f == 4) & (p == c)) for q, c in FOUR.items()})
    return np.column_stack([v.astype(float) for v in x.values()]), {n: i for i, n in enumerate(x)}, own


def strata(d):
    """Contributing strata by size and number leaving: (n, k) -> array of row positions, strata x n."""
    y, out = d.substituted.to_numpy(), defaultdict(list)
    for rows in d.groupby(["game_id", "period", "clock_sec", "home"], sort=False).indices.values():
        k = int(y[rows].sum())
        if 0 < k < len(rows):
            out[(len(rows), k)].append(rows)
    return {k: np.array(v) for k, v in out.items()}


def derivatives(b, groups):
    """Log likelihood, score of each stratum and information."""
    value, scores, H = 0.0, [], np.zeros((len(b), len(b)))
    for subsets, X, left in groups:
        Z = np.einsum("cn,snk->sck", subsets, X)  # covariate sums of every set of players who could have left
        x = np.einsum("sn,snk->sk", left, X)
        eta = Z @ b
        top = eta.max(1, keepdims=True)
        w = np.exp(eta - top)
        total = w.sum(1, keepdims=True)
        w /= total
        value += np.sum(x @ b - (top + np.log(total)).ravel())
        mean = np.einsum("sc,sck->sk", w, Z)
        scores.append(x - mean)
        R = (Z * np.sqrt(w)[:, :, None]).reshape(-1, len(b))
        H += R.T @ R - mean.T @ mean
    return value, np.vstack(scores), H


def fit(X, y, game, rows):
    groups = []
    for (n, k), r in rows.items():
        subsets = np.array([np.isin(np.arange(n), c) for c in combinations(range(n), k)], float)
        groups.append((subsets, X[r], y[r].astype(float)))
    b = np.zeros(X.shape[1])
    value, score, H = derivatives(b, groups)
    for _ in range(60):
        step = np.linalg.solve(H, score.sum(0))
        t = 1.0
        while (new := derivatives(b + t * step, groups))[0] < value - 1e-12 and t > 1e-8:
            t /= 2
        b, (value, score, H) = b + t * step, new
        # the effect of a thin region in which nobody left has no finite estimate, so the score is tested as well
        if np.max(np.abs(t * step)) < 1e-10 or np.max(np.abs(score.sum(0))) < 1e-9 * abs(value):
            break
    inverse = np.linalg.inv(H)
    S = pd.DataFrame(score).groupby(np.concatenate([game[r[:, 0]] for r in rows.values()])).sum().to_numpy()
    return b, inverse @ (S.T @ S) @ inverse


def analyse(season):
    d = Q.load_nba(season)[0]
    X, name, own = design(d)
    rows = strata(d)
    used = np.zeros(len(d), bool)
    varies = np.zeros(X.shape[1], bool)
    for r in rows.values():
        used[r] = True
        varies |= np.ptp(X[r], axis=1).any(0)  # columns that differ between players of some stratum
    b, V = np.zeros(X.shape[1]), np.zeros((X.shape[1],) * 2)
    b[varies], V[np.ix_(varies, varies)] = fit(X[:, varies], d.substituted.to_numpy(), d.game_id.to_numpy(), rows)
    effects = [i for n, i in name.items() if n not in ("starter",) and not n.startswith("stint")]
    gradient = {}
    for q, c in FOUR.items():
        for who, keep in (("all", d.starter >= 0), ("starters", d.starter == 1), ("non_starters", d.starter == 0)):
            k = used & (d.fouls == 4).to_numpy() & (d.period_class == c).to_numpy() & keep.to_numpy()
            g = np.zeros(X.shape[1])
            g[effects] = X[np.ix_(k, effects)].mean(0)
            gradient[(q, who)] = (g @ b, g), int(k.sum())
    out = {
        q: {
            who: {"records": gradient[(q, who)][1], **G.interval(gradient[(q, who)][0], V)}
            for who in ("all", "starters", "non_starters")
        }
        for q in FOUR
    }
    out["Q3 minus Q4OT"] = G.interval(G.minus(gradient[("Q3", "all")][0], gradient[("Q4OT", "all")][0]), V)
    return {"contributing_strata": sum(map(len, rows.values())), "records_in_them": int(used.sum()), **out}


if __name__ == "__main__":
    save("conditional_logit.json", {s: analyse(s) for s in Q.NBA_SEASONS})
