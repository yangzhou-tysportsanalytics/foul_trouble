"""How often the diagnostics detect a change (Supplement E.1, Tables E1 and E2). Synthetic sequences only.

  python diagnostics_simulation.py run [N]     first N replicates of every setting (default all); resumes an earlier run
  python diagnostics_simulation.py summary     rejection frequencies from the replicates, to diagnostics_simulation.json

Part 1 gives the simultaneous lower bound on drift for samples like those of Table E4, with a player bootstrap. Part 2 gives
G4, B and V of the comparison group for samples like one NBA season, with a game bootstrap."""

import json
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

import estimate as E
import repeated_sequences as R
import sequences as Q
from paths import OUT, RESULTS, save

ROOT_SEED, FILE = 202612075, "diagnostics_simulation_replicates.jsonl"
D, CAP = E.D, 0.99
SPREAD = np.log(1.5)  # a sequence's log probability is uniform on +-SPREAD/2 around its player's
SAMPLES = {
    "Q3": {
        "players": 485,
        4: dict(units=554, sequences=2762, h1=0.487, further=0.056),
        3: dict(units=960, sequences=7154, h1=0.088, further=0.158),
    },
    "Q4OT": {
        "players": 551,
        4: dict(units=925, sequences=5586, h1=0.084, further=0.161),
        3: dict(units=1149, sequences=8241, h1=0.088, further=0.171),
    },
}
FIRST_LOG_RATIO = {"Q3": {4: -0.59, 3: -0.03}, "Q4OT": {4: -0.03, 3: -0.03}}  # with constant individual probabilities
SEASON = {
    "Q3": dict(
        n4=1200,
        n3=7500,
        h4=0.46,
        log4=-0.66,
        h3=0.09,
        log3=-0.03,
        stop4=dict(foul=(0.028, 0.016, 0.015), end=(0.055, 0.033, 0.031)),
        stop3=dict(foul=(0.063, 0.050, 0.037), end=(0.064, 0.058, 0.047)),
    ),
    "Q4OT": dict(
        n4=2400,
        n3=7000,
        h4=0.09,
        log4=-0.03,
        h3=0.09,
        log3=-0.03,
        stop4=dict(foul=(0.058, 0.047, 0.040), end=(0.065, 0.053, 0.039)),
        stop3=dict(foul=(0.067, 0.049, 0.046), end=(0.054, 0.043, 0.037)),
    ),
}


# ---------------------------------------------------------------- settings
def settings():
    """Every setting in a fixed order (the order determines the random numbers). rise: foul -> (first opportunity affected, log
    increase). factor: multiplication at a further foul. stop: follow-up ends at that foul, so the drift bound is not computed.
    """
    out = []
    for period in SAMPLES:
        base = dict(period=period, part=1, equal=False, rise={}, factor=None, stop=False, replicates=500)
        out += [
            dict(base, name="equal and constant", equal=True, replicates=2000),
            dict(base, name="heterogeneous and constant"),
        ]
        out += [dict(base, name=f"third-foul log increase {x:.2f}", rise={3: (2, x)}) for x in (0.05, 0.10, 0.20, 0.35)]
        out += [
            dict(base, name="third-foul log increase 0.20 from opportunity 3", rise={3: (3, 0.20)}),
            dict(base, name="fourth-foul log increase 0.20", rise={4: (2, 0.20)}),
            dict(base, name="log increase 0.20 in both groups", rise={4: (2, 0.20), 3: (2, 0.20)}),
            dict(base, name="calibrated to observed rises", target={3: 0.30} if period == "Q3" else {4: 0.43}),
        ]
        for f in (1.5, 3.0, 6.0):
            out += [
                dict(base, name=f"multiplied by {f:g} at a further foul", factor=f),
                dict(base, name=f"multiplied by {f:g} at a further foul, follow-up ends there", factor=f, stop=True),
            ]
    for period in SEASON:
        base = dict(period=period, part=2, equal=False, increase=0.0, informative=False, replicates=500)
        out += [
            dict(base, name="equal and constant", equal=True),
            dict(base, name="heterogeneous and constant"),
            dict(base, name="comparison log increase 0.10", increase=0.10),
            dict(base, name="heterogeneous, informative censoring", informative=True),
        ]
    return out


def multipliers(start, increase):
    return np.exp(np.where(np.arange(1, D + 1) >= start, increase, 0.0))


def population_hazards(h1, spread, m, further=0.0, factor=1.0, equal=False):
    """Hazards of the mixture: players at h1 (1 - spread) or h1 (1 + spread), sequences uniform around them, and with
    probability `further` a change by `factor` after opportunity 1, 2 or 3."""
    start = [h1] if equal else [h1 * (1 - spread), h1 * (1 + spread)]
    u = np.array([0.0]) if equal else np.linspace(-SPREAD / 2, SPREAD / 2, 2001)
    h0 = np.concatenate([p * np.exp(u) for p in start])
    H, w = [np.minimum(CAP, h0[:, None] * m)], [np.full(len(h0), (1 - further) / len(h0))]
    if further > 0:
        for t in (1, 2, 3):
            after = np.where(np.arange(1, D + 1) <= t, 1.0, factor)
            H.append(np.minimum(CAP, h0[:, None] * m * after))
            w.append(np.full(len(h0), further / 3 / len(h0)))
    H, w = np.concatenate(H), np.concatenate(w)[:, None]
    before = np.c_[np.ones(len(H)), np.cumprod(1 - H, 1)[:, :-1]]
    return (w * before * H).sum(0) / (w * before).sum(0)


def bisect(low, high, too_low, steps):
    for _ in range(steps):
        mid = (low + high) / 2
        low, high = (mid, high) if too_low(mid) else (low, mid)
    return (low + high) / 2


def player_spread(h1, target):
    """Spread between players at which constant probabilities give the first log hazard ratio `target`."""
    first = lambda s: E.log_ratios(population_hazards(h1, s, np.ones(D)))[0]
    return 0.0 if first(0.0) < target else bisect(0.0, 0.999, lambda s: first(s) > target, 60)


def prepare(c):
    """Spread between players, multipliers and largest population log hazard ratio of a part 1 setting."""
    s, spread, m, logs = SAMPLES[c["period"]], {}, {}, []
    for f in (4, 3):
        h1 = s[f]["h1"]
        spread[f] = 0.0 if c["equal"] else player_spread(h1, FIRST_LOG_RATIO[c["period"]][f])
        if f in c.get("target", {}):
            x = c["target"][f]
            first = lambda b: E.log_ratios(population_hazards(h1, spread[f], multipliers(2, b)))[0]
            m[f] = multipliers(2, bisect(0.0, 1.5, lambda b: first(b) < x, 50))
        else:
            m[f] = multipliers(*c["rise"].get(f, (2, 0.0)))
        further = s[f]["further"] if c["factor"] and not c["stop"] else 0.0
        logs += list(E.log_ratios(population_hazards(h1, spread[f], m[f], further, c["factor"] or 1.0, c["equal"])))
    top = max(logs)
    return spread, m, 0.0 if top < 1e-9 else float(top)


# ---------------------------------------------------------------- part 1: repeated sequences
def repeated(rng, s, players, spread, m, equal, factor):
    """Survival indicators of simulated sequences, with player and player-season."""
    n = s["units"]
    count = 2 + rng.negative_binomial(s["sequences"] / n - 2.0, 0.5, n)
    player = rng.integers(0, players, n)
    h = np.full(n, s["h1"]) if equal else s["h1"] * np.where(rng.random(n) < 0.5, 1 - spread, 1 + spread)
    unit = np.repeat(np.arange(n), count)
    total = len(unit)
    h0 = h[unit] * (1.0 if equal else np.exp(rng.uniform(-SPREAD / 2, SPREAD / 2, total)))
    H = np.minimum(CAP, h0[:, None] * m)
    if factor:
        moved, after = rng.random(total) < s["further"], np.zeros(total, int)
        after[moved] = rng.integers(1, 4, moved.sum())
        for t in (1, 2, 3):
            H[after == t, t:] = np.minimum(CAP, H[after == t, t:] * factor)
    alive = np.cumprod(rng.random((total, D)) >= H, 1).astype(float)
    return pd.DataFrame(alive, columns=R.ALIVE).assign(player_id=player[unit], season=unit)


def drift_bound(rng, c, spread, m):
    s = SAMPLES[c["period"]]
    data = {f: repeated(rng, s[f], s["players"], spread[f], m[f], c["equal"], c["factor"]) for f in (4, 3)}
    units = {f: R.moments(x) for f, x in data.items()}
    logs = {f: [] for f in units}
    for x in R.joint_bootstrap(units, int(rng.integers(2**31)), E.REPLICATES):
        for f in units:
            logs[f].append(E.log_ratios(R.hazards(x[f])))
    return {"bound": E.lower_bound_on_drift(logs, {f: None for f in units})["bound"]}


# ---------------------------------------------------------------- part 2: one season
def season(rng, c, spread4, spread3):
    """Landmarks and status of one synthetic season."""
    s = SEASON[c["period"]]
    n = s["n4"] + s["n3"]
    fouls = np.r_[np.full(s["n4"], 4), rng.choice([2, 3], s["n3"])]
    L = pd.DataFrame(
        {
            "game_id": rng.integers(0, 1230, n),
            "player_id": rng.integers(0, 500, n),
            "fouls": fouls,
            "period_class": Q.PERIODS[c["period"]],
            "margin_band": rng.integers(0, 6, n),
            "starter": (rng.random(n) < 0.6).astype(int),
        }
    )
    L["clock_sec"] = np.choose(rng.choice(3, n, p=[0.4, 0.4, 0.2]), [600.0, 240.0, 60.0])
    four = fouls == 4
    h1, spread = np.where(four, s["h4"], s["h3"]), np.where(four, spread4, spread3)
    h = h1 if c["equal"] else h1 * np.where(rng.random(n) < 0.5, 1 - spread, 1 + spread)
    h0 = h * (1.0 if c["equal"] else np.exp(rng.uniform(-SPREAD / 2, SPREAD / 2, n)))
    H = np.minimum(CAP, h0[:, None] * np.where(four[:, None], 1.0, multipliers(2, c["increase"])))
    stop = np.full(n, D + 1)  # censored before this opportunity
    for group, share in ((four, s["stop4"]), (~four, s["stop3"])):
        k = np.flatnonzero(group)
        for j in (2, 3, 4):
            foul = np.full(len(k), share["foul"][j - 2])
            if c["informative"]:  # further fouls only in sequences with a high probability
                foul = np.where(h0[k] > np.median(h0[k]), 2 * foul, 0.0)
                foul = foul * (share["foul"][j - 2] / max(foul.mean(), 1e-12))
            cut = (stop[k] == D + 1) & (rng.random(len(k)) < foul + share["end"][j - 2])
            stop[k[cut]] = j
    event = rng.random((n, D)) < H
    j = np.arange(1, D + 1)
    first = np.where(event.any(1), event.argmax(1) + 1, D + 1)[:, None]
    seen = (j < stop[:, None]) & (j <= first)
    status = np.full((n, Q.HORIZON), Q.NOT_OBSERVED, np.int8)
    status[:, :D] = np.where(seen, np.where(j == first, Q.SUBSTITUTED, Q.STAYED), Q.NOT_OBSERVED)
    return L, status


def season_intervals(rng, c, spread4, spread3):
    L, status = season(rng, c, spread4, spread3)
    sample = E.Comparison(L, status, Q.PERIODS[c["period"]], level=0)
    pick = lambda r: (
        None if r is None else {"G4": r["difference"]["G4"], "B": r["comparison"]["B"], "V": r["comparison"]["V"]}
    )
    reps = [pick(sample.estimate(w)) for w in E.cluster_weights(L.game_id, int(rng.integers(2**31)))]
    return {"G4": pick(sample.estimate())["G4"], "intervals": E.percentile(reps)[0]}


# ---------------------------------------------------------------- commands
def run(limit=None):
    path = OUT / FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    done = (
        {(r["period"], r["part"], r["setting"], r["replicate"]) for r in map(json.loads, open(path))}
        if path.exists()
        else set()
    )
    every = settings()
    seeds = np.random.SeedSequence(ROOT_SEED).spawn(len(every))
    with open(path, "a") as fh:
        for c, seed in zip(every, seeds):
            if c["part"] == 1:
                if c["stop"]:
                    continue
                spread, m, _ = prepare(c)
            else:
                s = SEASON[c["period"]]
                pair = [0.0 if c["equal"] else player_spread(s[h], s[x]) for h, x in (("h4", "log4"), ("h3", "log3"))]
            for k, child in enumerate(seed.spawn(c["replicates"])[:limit]):
                if (c["period"], c["part"], c["name"], k) in done:
                    continue
                rng = np.random.default_rng(child)
                x = drift_bound(rng, c, spread, m) if c["part"] == 1 else season_intervals(rng, c, *pair)
                fh.write(
                    json.dumps(
                        E.clean({"period": c["period"], "part": c["part"], "setting": c["name"], "replicate": k, **x})
                    )
                    + "\n"
                )
            print(c["period"], c["name"], "done", flush=True)


def summary():
    path = OUT / FILE if (OUT / FILE).exists() else RESULTS / FILE
    group = defaultdict(list)
    for r in map(json.loads, open(path)):
        group[(r["period"], r["part"], r["setting"])].append(r)
    out = {"drift bound": {p: {} for p in SAMPLES}, "one season": {p: {} for p in SEASON}}
    for c in settings():
        rows = group.get((c["period"], c["part"], c["name"]), [])
        if c["part"] == 1:
            largest = prepare(c)[2]
            x = {"largest_population_log_ratio": largest}
            if rows:
                b = np.array([r["bound"] for r in rows])
                x.update(
                    replicates=len(b),
                    above_zero=(b > 0).mean(),
                    above_largest=(b > largest).mean(),
                    above_0_05=(b > 0.05).mean(),
                    above_0_10=(b > 0.10).mean(),
                )
            out["drift bound"][c["period"]][c["name"]] = x
        elif rows:
            i = {q: np.array([r["intervals"][q] for r in rows]) for q in ("G4", "B", "V")}
            out["one season"][c["period"]][c["name"]] = {
                "replicates": len(rows),
                "B_above_zero": (i["B"][:, 0] > 0).mean(),
                "V_below_zero": (i["V"][:, 1] < 0).mean(),
                "G4_below_zero": (i["G4"][:, 1] < 0).mean(),
                "mean_G4": np.mean([r["G4"] for r in rows]),
            }
    save("diagnostics_simulation.json", E.clean(out))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["run"]:
        run(int(a[1]) if len(a) > 1 else None)
    elif a == ["summary"]:
        summary()
    else:
        sys.exit(__doc__)
