"""Simulations for the model of all recorded opportunities (Supplement E.2 and Table E3).

  python all_opportunities_simulation.py run SETTING [FIRST LAST]   adds replicates FIRST to LAST - 1 to OUT/all_opportunities_simulation_replicates.jsonl
  python all_opportunities_simulation.py target                     difference within 120 seconds over 100 seasons with player effects
  python all_opportunities_simulation.py summary                    writes all_opportunities_simulation.json

Settings
  shared_stoppages    substitutions at one stoppage depend on each other; 1,200 seasons of 1,230 games
  team_effects        foul responses vary between teams; 200 seasons, fitted with common and with team-specific effects
  player_effects      players differ in their probability of leaving, standard deviation .48; 200 seasons (Table E3)
  team_effects_first, player_effects_first    an earlier run: common effects only, and standard deviation .50; 200 seasons each

One season takes about 20 seconds (shared_stoppages), 90 seconds (team_effects) or 35 seconds (the others), so a complete run
takes about 15 hours on one core. The supplied file holds every replicate."""

import json
import sys
from collections import defaultdict
from hashlib import sha256

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

import estimate as E
import fixed_time as T
import grouped_time_model as G
import sequences as Q
import team_slopes as S
from all_opportunities import quantities
from paths import OUT, RESULTS, save
from reconstruct_nba import margin_band, period_class, stint_band

FILE, TARGET = "all_opportunities_simulation_replicates.jsonl", "all_opportunities_simulation_target.json"
GAMES, TEAMS = 1230, 30
Q3, LATE = S.REPORTED
COLUMNS = [
    "game_id",
    "player_id",
    "period",
    "period_class",
    "period_half",
    "elapsed_sec",
    "share_of_regulation",
    "fouls",
    "margin_band",
    "stint_band",
    "starter",
    "home",
    "substituted",
    "clock_sec",
    "team",
]
SETTINGS = {
    "shared_stoppages": {"replicates": 1200},
    "team_effects": {"replicates": 200, "seed": 64_000_000, "team": True},
    "player_effects": {"replicates": 200, "seed": 65_000_000, "player": 0.48},
    "team_effects_first": {"replicates": 200, "seed": 62_000_000, "team": True},
    "player_effects_first": {"replicates": 200, "seed": 63_000_000, "player": 0.50},
}
TARGET_SEED, TARGET_SEASONS = 66_000_000, 100
# mean over the three NBA seasons of the standard deviations in team_slopes.json
TEAM_SD = {(4, 2): 0.5927155792241643, (4, 3): 0.15998771466608638}


def leaving(eta):
    return -np.expm1(-np.exp(np.clip(eta, -35.0, 8.0)))


def table(rows, extra=()):
    d = pd.DataFrame(rows, columns=COLUMNS + list(extra))
    d["team_season"] = d.team.map("T{:02d}".format)
    return d


# ================================================================ dependence at stoppages
class Stoppages:
    """Fouls arrive as a Poisson process with two types of player. At each stoppage the ten players leave with the probabilities
    of the model; their decisions share a normal effect of the stoppage and one of the team at the stoppage. The variances of
    the two effects were chosen to match the correlations of the standardised residuals of a model without foul counts in the
    NBA data (.065 for team-mates and .031 for opponents)."""

    INTERCEPT = ((-3.50, -3.20), (-3.40, -3.10), (-3.35, -3.05), (-3.30, -3.00))
    MARGIN, STINT = (0.0, 0.05, 0.10, 0.12, 0.08, 0.02), (0.0, 0.25, 0.45, 0.60, 0.75)
    STARTER, HOME, SHARE = -0.15, 0.02, 0.25
    FOULS = {1: 0.10, 2: 0.30, 3: 0.55, 4: 0.75, 5: 0.55}
    BY_PERIOD = {
        1: (0, 0, 0, 0),
        2: (0.25, 0.15, 0, 0),
        3: (0.30, 0.20, 0.05, -0.10),
        4: (0.20, 0.20, 0.35, -0.40),
        5: (0, 0, 0, 0),
    }
    BY_MARGIN = {2: (0.05, 0, 0, 0, 0, 0), 3: (0.15, 0, 0, 0, 0, 0.10)}
    BREAK, BREAK_MARGIN = {1: -1.33, 2: -1.28, 3: -1.23}, (0.0, 0.03, 0.05, 0.05, 0.03, 0.0)
    BREAK_FOULS, BREAK_STINT = {0: 0.0, 1: 0.16, 2: 0.16, 3: 0.44, 4: 0.38, 5: -0.26}, (0.0, 0.10, 0.20, 0.28, 0.35)
    FOUL_RATE, RELATIVE_RATE = 0.0731 * 0.9, (1.000, 1.000, 0.994, 1.047, 1.037, 0.901)  # per minute
    PER_QUARTER, LENGTH = (11, 13, 13, 15), 720.0
    STOPPAGE, TEAM_AT_STOPPAGE = 0.0975, 0.0851  # variances on the normal scale

    @classmethod
    def effect(cls, f, p, band):
        return 0.0 if f == 0 else cls.FOULS[f] + cls.BY_PERIOD[f][p] + cls.BY_MARGIN.get(f, (0,) * 6)[band]

    @classmethod
    def baseline(cls, p, half, band, stint, starter, home, share):
        return (
            cls.INTERCEPT[p][half]
            + cls.MARGIN[band]
            + cls.STINT[stint]
            + cls.STARTER * starter
            + cls.HOME * home
            + cls.SHARE * share
        )

    @classmethod
    def game(cls, rng, shared, number, teams):
        """Players 0-9 are the home team and 10-19 the visitors; the first five of each start."""
        starter, home = np.tile([1] * 5 + [0] * 5, 2), np.repeat([1, 0], 10)
        rate = np.where(rng.random(20) < 0.25, 3.0, 0.8)
        fouls, on = np.zeros(20, int), starter.astype(bool)
        entered, left = np.zeros(20), np.full(20, -1e9)
        level = float(rng.normal(0, 5.5))
        margin, previous, rows = int(round(level)), 0.0, []

        def replace(players, t):
            for k in players:
                on[k], left[k] = False, t
            for k in players:
                bench = [q for q in range(10 * (k // 10), 10 * (k // 10) + 10) if not on[q] and fouls[q] < 6]
                if bench:
                    q = min(bench, key=lambda q: left[q] - 10000 * starter[q])
                    on[q], entered[q] = True, t

        for period in range(1, 5):
            p, start = period_class(period), (period - 1) * cls.LENGTH
            number_of_stoppages = cls.PER_QUARTER[period - 1] + int(rng.poisson(1))
            for within in [*(np.sort(rng.random(number_of_stoppages)) * cls.LENGTH), None]:
                t = start + (cls.LENGTH if within is None else within)
                minutes, out = (t - previous) / 60, set()
                for k in np.flatnonzero(on) if minutes > 0 else ():
                    n = int(rng.poisson(cls.FOUL_RATE * cls.RELATIVE_RATE[fouls[k]] * rate[k] * minutes))
                    if n:
                        rng.random(n)
                        fouls[k] = min(6, fouls[k] + n)
                        if fouls[k] == 6:
                            out.add(k)
                previous = t
                signed = lambda k: margin if home[k] else -margin
                if within is None:  # break between quarters
                    if period < 4:
                        going = [
                            k
                            for k in np.flatnonzero(on)
                            if k not in out
                            and rng.random()
                            < leaving(
                                cls.BREAK[period]
                                + cls.BREAK_MARGIN[margin_band(signed(k))]
                                + cls.BREAK_FOULS[fouls[k]]
                                + cls.BREAK_STINT[stint_band(t - entered[k])]
                                - 0.55 * starter[k]
                            )
                        ]
                        replace(going, t)
                    for k in out:
                        on[k], left[k] = False, t
                    continue
                margin += int(round(rng.normal(0, 2.6) - 0.02 * (margin - level)))
                present = [k for k in np.flatnonzero(on) if k not in out]
                replace(list(out), t)
                half, share, going = int(cls.LENGTH - within <= cls.LENGTH / 2), t / 2880, []
                common, own = shared.normal(), shared.normal(size=2)
                for k in present:
                    band, stint = margin_band(signed(k)), stint_band(t - entered[k])
                    eta = cls.baseline(p, half, band, stint, starter[k], home[k], share) + cls.effect(fouls[k], p, band)
                    z = (
                        np.sqrt(cls.STOPPAGE) * common
                        + np.sqrt(cls.TEAM_AT_STOPPAGE) * own[k // 10]
                        + np.sqrt(1 - cls.STOPPAGE - cls.TEAM_AT_STOPPAGE)
                        * ndtri(np.clip(rng.random(), 1e-16, 1 - 1e-16))
                    )
                    y = int(ndtr(z) < leaving(eta))
                    rows.append(
                        (
                            number,
                            k,
                            period,
                            p,
                            half,
                            t,
                            share,
                            fouls[k],
                            band,
                            stint,
                            starter[k],
                            home[k],
                            y,
                            cls.LENGTH - within,
                            teams[k // 10],
                        )
                    )
                    if y:
                        going.append(k)
                replace(going, t)
        return rows

    @classmethod
    def season(cls, replicate):
        # the text in the hash is arbitrary; it fixes the random numbers of the supplied replicates
        generator = lambda stream: np.random.default_rng(
            int(sha256(f"20261106|SIMDEP|D1|{replicate}|{stream}".encode()).hexdigest()[:8], 16) % (2**31 - 1)
        )
        rng, shared = generator("dgp"), generator("dep")
        shared.normal(size=TEAMS)
        rows = []
        for g in range(GAMES):
            home, shift = g % TEAMS, 1 + (g // TEAMS) % (TEAMS - 1)
            rows += cls.game(rng, shared, g + 1, (home, (home + shift) % TEAMS))
        return table(rows)

    @classmethod
    def true_model(cls, m):
        """The fitted model with the true parameters. A pooled region gets the effect with the expected score zero."""
        p, half, band, stint = (
            m.d[c].to_numpy(int) for c in ("period_class", "period_half", "margin_band", "stint_band")
        )
        truth = {
            **{f"intercept {a}{h}": cls.INTERCEPT[a][h] for a in range(4) for h in (0, 1)},
            **{f"margin {b}": cls.MARGIN[b] for b in range(1, 6)},
            **{f"stint {k}": cls.STINT[k] for k in range(1, 5)},
            "starter": cls.STARTER,
            "home": cls.HOME,
            "share": cls.SHARE,
        }
        b = np.zeros(len(m.b))
        for i, name in enumerate(m.names[: m.n_base]):
            b[i] = truth[name]
        eta = m.X[:, : m.n_base] @ b[: m.n_base]
        for region, j in m.column.items():
            f = int(region[0])
            rows = np.flatnonzero((m.f == f) & (m.label[f] == region))
            effect = np.array([cls.effect(f, a, c) for a, c in zip(p[rows], band[rows])])
            target = leaving(eta[rows] + effect)

            def score(x):
                mu = np.exp(np.clip(eta[rows] + x, -35, 8))
                return np.sum(target * mu * np.exp(-mu) / np.maximum(-np.expm1(-mu), 1e-300) - (1 - target) * mu)

            b[j] = (
                effect[0] if np.ptp(effect) < 1e-12 else brentq(score, effect.min() - 1, effect.max() + 1, xtol=1e-12)
            )
        fitted, m.b = m.b, b
        out = {k: x[0] for k, x in quantities(m).items()}
        m.b = fitted
        return out


# ================================================================ differences between teams or players
class Differences:
    """One foul at each foul stoppage, by a player on court. The probability of leaving follows the model of D.2 with foul effects
    that vary by period class only, plus a normal effect of the team at four fouls or of the player at every foul count.
    """

    INTERCEPT = ((-2.75, -2.55), (-2.65, -2.45), (-2.70, -2.50), (-2.60, -2.40))
    MARGIN, STINT = (0.15, 0.05, 0.0, -0.05, 0.05, 0.20), (-0.40, 0.0, 0.20, 0.35, 0.50)
    STARTER, SHARE = -0.30, 0.20
    FOULS = {
        0: (0, 0, 0, 0),
        1: (0.08, 0.10, 0.05, 0.05),
        2: (1.00, 0.30, 0.10, 0.05),
        3: (1.80, 1.80, 0.15, 0.00),
        4: (2.00, 2.00, 1.20, 0.00),
        5: (0.60, 0.60, 0.60, 0.60),
    }
    STRICT = {"free throw": 0.44, "foul": 0.27, "turnover": 0.20, "other": 0.09}  # 13 a quarter on average
    IMPLIED = {"turnover?": 0.40, "miss?": 0.35, "none": 0.25}  # 2.2 a quarter; recorded only with a substitution

    @staticmethod
    def season(seed, team=False, player=0.0):
        """Opportunities and fouls of one season. The table also holds the linear predictor at zero fouls and the foul effect."""
        c = Differences
        rng, extra = np.random.default_rng(seed), np.random.default_rng(seed + 7919)
        own = {(t, k): extra.normal(0.0, sd) for t in range(TEAMS) for k, sd in sorted(TEAM_SD.items())} if team else {}
        rate, level_of, rows, foul_rows = {}, {}, [], []
        starter, home = np.tile([1] * 5 + [0] * 5, 2), np.repeat([1, 0], 10)
        for g in range(GAMES):
            h = g % TEAMS
            teams = (h, (h + 1 + (g // TEAMS) % (TEAMS - 1)) % TEAMS)
            ids = [1000 * t + i for t in teams for i in range(10)]
            for k in ids:
                if k not in rate:
                    rate[k] = 2.2 if rng.random() < 0.3 else 0.7
                    level_of[k] = extra.normal(0.0, player) if player else 0.0
            fouls, on, out = np.zeros(20, int), starter.astype(bool), np.zeros(20, bool)
            entered, left = np.zeros(20), np.full(20, -1e9)
            level = rng.normal(0, 5.5)
            margin, base = int(round(level)), 0

            def bring_in(side, t):
                bench = [q for q in range(10 * side, 10 * side + 10) if not on[q] and not out[q]]
                if bench:
                    q = min(bench, key=lambda q: (-int(starter[q] == 1 and t - left[q] > 240), left[q]))
                    on[q], entered[q] = True, t

            for period in range(1, 5 + int(rng.random() < 0.08)):
                length, p = (720, period - 1) if period <= 4 else (300, 3)
                if period in (1, 3, 5):  # the starters return after half-time and before overtime
                    for side in (0, 1):
                        ten = np.arange(10 * side, 10 * side + 10)
                        left[ten[on[ten]]] = base
                        on[ten] = (starter[ten] == 1) & ~out[ten]
                        for _ in range(5 - on[ten].sum()):  # a team may have fewer than five players left
                            bring_in(side, base)
                entered[on] = base
                strict, implied = rng.poisson(13.0 * length / 720.0), rng.poisson(2.2 * length / 720.0)
                clock = rng.choice(np.arange(1, length), size=min(strict + implied, length - 1), replace=False)
                kinds = [
                    *rng.choice(list(c.STRICT), size=strict, p=list(c.STRICT.values())),
                    *rng.choice(list(c.IMPLIED), size=len(clock) - strict, p=list(c.IMPLIED.values())),
                ]
                for i in np.argsort(-clock):
                    remaining, kind = float(clock[i]), kinds[i]
                    t = base + length - remaining
                    margin += int(round(rng.normal(0, 2.0) - 0.03 * (margin - level)))
                    sixth = -1
                    if kind in ("free throw", "foul"):
                        present = np.flatnonzero(on)
                        w = np.array([rate[ids[q]] for q in present])
                        q = int(rng.choice(present, p=w / w.sum()))
                        fouls[q] += 1
                        foul_rows.append((g, ids[q], t, fouls[q]))
                        sixth = q if fouls[q] >= 6 else -1
                    half, share, new, going = int(remaining <= length / 2), t / 2880.0, [], []
                    for q in np.flatnonzero(on):
                        if q == sixth:
                            continue
                        band, stint, f = (
                            margin_band(margin if home[q] else -margin),
                            stint_band(t - entered[q]),
                            fouls[q],
                        )
                        eta = (
                            c.INTERCEPT[p][half]
                            + c.MARGIN[band]
                            + c.STINT[stint]
                            + c.STARTER * starter[q]
                            + c.SHARE * share
                            + level_of[ids[q]]
                        )
                        effect = c.FOULS[f][p] + own.get((teams[q // 10], (f, p)), 0.0)
                        y = int(rng.random() < leaving(eta + effect))
                        new.append(
                            (
                                g,
                                ids[q],
                                period,
                                p,
                                half,
                                t,
                                share,
                                f,
                                band,
                                stint,
                                starter[q],
                                home[q],
                                y,
                                remaining,
                                teams[q // 10],
                                eta,
                                effect,
                            )
                        )
                        if y:
                            going.append(q)
                    if kind in c.IMPLIED and not going:
                        continue
                    if sixth >= 0:
                        on[sixth], out[sixth], left[sixth] = False, True, t
                        bring_in(sixth // 10, t)
                    rows += new
                    for q in going:
                        on[q], left[q] = False, t
                    for q in going:
                        bring_in(q // 10, t)
                base += length
        d = table(rows, ("eta", "effect"))
        return d, pd.DataFrame(foul_rows, columns=["game_id", "player_id", "elapsed_sec", "fouls_after"]), own

    @staticmethod
    def truth(d, own):
        """True log risk ratios at four fouls, over the records of the simulated season."""

        def value(p):
            x = d[d.period_class == p]
            effect = Differences.FOULS[4][p] + (
                x.team.map({t: own[(t, (4, p))] for t in range(TEAMS)}).to_numpy() if own else 0.0
            )
            return float(np.log(leaving(x.eta + effect).sum() / leaving(x.eta).sum()))

        q3, late = value(2), value(3)
        return {LATE: late, "Q3 minus Q4OT": q3 - late}


def landmarks(d, fouls):
    starts = pd.DataFrame(columns=["game_id", "player_id", "period", "fouls", "left_out"])
    return T.add_times(Q.find_landmarks(d.assign(season=""), starts, fouls)[0], d, starts, fouls)


def within_120_seconds(L, seed=None):
    """The two comparisons within 120 seconds of a fourth foul (fixed_time.py), with intervals if a seed is given."""
    x = {p: T.Window(L, c, 120) for p, c in Q.PERIODS.items()}

    def both(w):
        q3, late = (x[p].estimate(w)["difference_adjusted"] for p in Q.PERIODS)
        return {"Q4OT within 120 seconds": late, "Q3 minus Q4OT within 120 seconds": q3 - late}

    point = both(np.ones(len(L)))
    if seed is None:
        return point
    interval = E.percentile([both(w) for w in E.cluster_weights(L.game_id, seed, 199)])[0]
    return {k: {"estimate": v, "interval": interval[k]} for k, v in point.items()}


# ================================================================ replicates, target and summary
def replicate(setting, k):
    s = SETTINGS[setting]
    if setting == "shared_stoppages":
        m = G.Model(Stoppages.season(k))
        V = m.covariance()
        return {"truth": Stoppages.true_model(m), "common": {q: G.interval(x, V) for q, x in quantities(m).items()}}
    seed = s["seed"] + k
    d, fouls, own = Differences.season(seed, s.get("team", False), s.get("player", 0.0))
    out = {"truth": Differences.truth(d, own)}

    def both(q3, late, V):
        return {LATE: G.interval(late, V), "Q3 minus Q4OT": G.interval(G.minus(q3, late), V)}

    m = G.Model(d)
    region = m.region
    out["common"] = both(*(m.log_ratio(*S.VARYING[q]) for q in S.REPORTED), m.covariance())
    if setting == "team_effects":
        del m
        m = S.fit(d, region)
        out["by_team"] = both(*(S.log_ratio(m, q) for q in S.REPORTED), m.covariance())
    if setting == "player_effects":
        out["within_120_seconds"] = within_120_seconds(landmarks(d, fouls), seed)
    return out


def run(setting, first=0, last=None):
    path = OUT / FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["setting"], r["replicate"]) for r in map(json.loads, open(path))} if path.exists() else set()
    for k in range(int(first), int(last or SETTINGS[setting]["replicates"])):
        if (setting, k) not in done:
            try:
                x = replicate(setting, k)
            except RuntimeError:
                x = {"not_converged": True}
            with open(path, "a") as fh:
                fh.write(json.dumps(E.clean({"setting": setting, "replicate": k, **x})) + "\n")


def target():
    """The comparisons within 120 seconds in 100 pooled seasons with player effects: the target of Table E3."""
    every = []
    for k in range(TARGET_SEASONS):
        d, fouls, _ = Differences.season(TARGET_SEED + k, player=SETTINGS["player_effects"]["player"])
        L = landmarks(d, fouls)
        every.append(L.assign(game_id=L.game_id + GAMES * k))
    save(TARGET, within_120_seconds(pd.concat(every, ignore_index=True)))


def summary():
    pick = lambda name: OUT / name if (OUT / name).exists() else RESULTS / name
    groups, fixed, out = defaultdict(list), json.loads(pick(TARGET).read_text()), {}
    for r in map(json.loads, open(pick(FILE))):
        groups[r["setting"]].append(r)
    for setting, rows in groups.items():
        ok = [r for r in rows if not r.get("not_converged")]
        out[setting] = {"replicates": len(rows), "converged": len(ok)}
        for fit in ("common", "by_team", "within_120_seconds"):
            for q in ok[0].get(fit, ()):
                truth = np.array([fixed[q] if fit == "within_120_seconds" else r["truth"][q] for r in ok])
                value, ends = np.array([r[fit][q]["estimate"] for r in ok]), np.array(
                    [r[fit][q]["interval"] for r in ok]
                )
                out[setting].setdefault(fit, {})[q] = {
                    "mean_target": truth.mean(),
                    "bias": (value - truth).mean(),
                    "coverage": np.mean((ends[:, 0] <= truth) & (truth <= ends[:, 1])),
                }
        if setting == "shared_stoppages":
            coverage = {q: x["coverage"] for q, x in out[setting]["common"].items()}
            low = min(coverage, key=coverage.get)
            out[setting].update(mean_coverage=np.mean(list(coverage.values())), lowest_coverage={low: coverage[low]})
    save("all_opportunities_simulation.json", E.clean(out))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["run"] and len(a) in (2, 4) and a[1] in SETTINGS:
        run(*a[1:])
    elif a in (["target"], ["summary"]):
        {"target": target, "summary": summary}[a[0]]()
    else:
        sys.exit(__doc__)
