"""Four-foul risk ratios when every team has its own response to fouls (Supplement E.2). Writes team_slopes.json.

The model of D.2 is refitted with team intercepts and, for four fouls in Q3 and in Q4 and overtime, two fouls in Q1 and three
fouls in the first half, a separate foul effect for each team. The risk ratios average over the records of all teams. The
standard deviation of the team effects is the maximum likelihood estimate for normal effects, given their estimation error.
"""

import gc

import numpy as np
from scipy import optimize

import grouped_time_model as G
import sequences as Q
from paths import save

VARYING = {
    "4 fouls, Q3": (4, (2,)),
    "4 fouls, Q4OT": (4, (3,)),
    "2 fouls, Q1": (2, (0,)),
    "3 fouls, Q1-Q2": (3, (0, 1)),
}
REPORTED = ("4 fouls, Q3", "4 fouls, Q4OT")


def fit(d, region):
    """The model with team intercepts and team-specific foul effects. The first team with at least 20 substitutions in a group
    is its reference; a team without a substitution there also keeps the common effect. In 2023-24 one team replaced every
    player with three fouls in the first half, so that effect has no finite estimate."""
    team, y = d.team_season.to_numpy(), d.substituted.to_numpy()
    teams = sorted(set(team))
    split, precise = {}, {k: [] for k in VARYING}
    for name, (f, periods) in VARYING.items():
        rows = (d.fouls == f).to_numpy() & d.period_class.isin(periods).to_numpy()
        events = {t: y[rows & (team == t)].sum() for t in teams}
        reference = next(t for t in teams if events[t] >= G.MIN_EVENTS)
        for t in teams:
            if t != reference and events[t] > 0:
                split[f"{name}, {t}"] = rows & (team == t)
                if events[t] >= G.MIN_EVENTS:
                    precise[name].append(f"{name}, {t}")
    m = G.Model(d, region, extra={f"team {t}": team == t for t in teams[1:]}, split=split, score_tolerance=1e-6)
    m.precise = precise
    return m


def log_ratio(m, name):
    """Log risk ratio with every record given its own team's foul effect, and the gradient."""
    f, periods = VARYING[name]
    keep = np.flatnonzero(np.isin(m.pc, periods))
    team = m.d.team_season.to_numpy()[keep]
    X = m.X[keep, : m.n_base]
    eta = X @ m.b[: m.n_base]
    column = np.array([m.column[r] for r in m.label[f][keep]])
    own = np.array([m.split_column.get(f"{name}, {t}", -1) for t in team])
    p0, d0 = G.probability(eta)
    p1, d1 = G.probability(eta + m.b[column] + np.where(own >= 0, m.b[own], 0.0))
    g = np.bincount(column, d1, len(m.b)) + np.bincount(own[own >= 0], d1[own >= 0], len(m.b))
    g /= p1.sum()
    g[: m.n_base] += X.T @ d1 / p1.sum() - X.T @ d0 / p0.sum()
    return float(np.log(p1.sum() / p0.sum())), g


def spread(m, V, name):
    """Standard deviation of the team effects. Differences from the reference team have covariance s^2 (I + 11') + error."""
    j = [m.split_column[k] for k in m.precise[name]]
    x, error, one = m.b[j], V[np.ix_(j, j)], np.ones((len(j), len(j)))

    def loss(log_variance):
        C = np.exp(log_variance) * (np.eye(len(j)) + one) + error
        return np.linalg.slogdet(C)[1] + x @ np.linalg.solve(C, x)

    return float(np.exp(optimize.minimize_scalar(loss, bounds=(-14, 3), method="bounded").x / 2))


def main():
    out = {}
    for season in Q.NBA_SEASONS:
        d = Q.load_nba(season)[0]
        common = G.Model(d)
        q3, late = (common.log_ratio(*VARYING[k]) for k in REPORTED)
        region = common.region
        before = G.interval(G.minus(q3, late), common.covariance())
        del common
        gc.collect()
        m = fit(d, region)
        V = m.covariance()
        q3, late = (log_ratio(m, k) for k in REPORTED)
        out[season] = {
            "common_effects": {"log_difference_Q3_Q4OT": before},
            "team_effects": {
                **{k: G.interval(x, V) for k, x in zip(REPORTED, (q3, late))},
                "log_difference_Q3_Q4OT": G.interval(G.minus(q3, late), V),
            },
            "standard_deviation_of_team_effects": {k: spread(m, V, k) for k in REPORTED},
        }
        print(season, "done", flush=True)
        del m
        gc.collect()
    save("team_slopes.json", out)


if __name__ == "__main__":
    main()
