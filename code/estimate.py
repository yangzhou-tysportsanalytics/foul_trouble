"""Standardised hazards, their summaries and bootstrap intervals (article Sections 2.4 and 3; Supplement B.2 and B.5)."""

import numpy as np
import pandas as pd

from sequences import HORIZON, STAYED, SUBSTITUTED

D = 4  # opportunities entering the pooled probability
REPLICATES, SEED = 999, 20261204
MAX_UNDEFINED = 25  # an interval or limit needs at most this many undefined replicates
GROUPS = ("threshold", "comparison")


# ---------------------------------------------------------------- cells of the standardisation
def cells(L, level, clock_scale=1.0):
    """Cell of each landmark: margin band x starting status x clock band. Levels 1 to 3 merge margin and clock bands."""
    band = L.margin_band.to_numpy(int)
    if level == 1:
        band = band // 2
    if level >= 2:
        band = np.zeros_like(band)
    left = clock_scale * L.clock_sec.to_numpy(float)
    clock = np.select([left > 360, left > 120], [0, 1], 2)
    if level >= 3:
        clock = np.zeros_like(clock)
    return band * 100 + L.starter.to_numpy(int) * 10 + clock


class Comparison:
    """Sequences after a threshold foul against sequences after comparison fouls in one period class.

    Both groups are standardised to the cells of the threshold group. The level of merging is the first at which every
    threshold cell also holds a comparison sequence, unless it is given. It is kept in every bootstrap replicate."""

    def __init__(self, L, status, period_class, threshold=4, comparison=(2, 3), clock_scale=1.0, only=None, level=None):
        ok = L.period_class.to_numpy() == period_class
        if only is not None:
            ok &= np.asarray(only)
        f = L.fouls.to_numpy()
        self.member = {
            "threshold": np.flatnonzero(ok & (f == threshold)),
            "comparison": np.flatnonzero(ok & np.isin(f, comparison)),
        }
        t, c = self.member.values()
        for level in range(4) if level is None else [level]:
            code = cells(L, level, clock_scale)
            if set(code[t]) <= set(code[c]):
                break
        self.level = level
        used, inverse = np.unique(code[np.r_[t, c]], return_inverse=True)
        self.n_cells = len(used)
        self.cell = {"threshold": inverse[: len(t)], "comparison": inverse[len(t) :]}
        self.at_risk = {g: (status[m] >= STAYED).astype(float) for g, m in self.member.items()}
        self.event = {g: (status[m] == SUBSTITUTED).astype(float) for g, m in self.member.items()}

    def size(self):
        return {g: len(m) for g, m in self.member.items()}

    def _tables(self, group, w):
        """Weighted numbers at risk and substituted, cell x opportunity."""
        c = self.cell[group]
        count = lambda x: np.stack([np.bincount(c, w * x[:, j], self.n_cells) for j in range(HORIZON)], 1)
        return count(self.at_risk[group]), count(self.event[group])

    def estimate(self, w=None, renormalise=False):
        """Estimates with one weight per landmark (default 1); None if a threshold cell has no comparison sequence.

        renormalise=False  a cell with nobody left contributes a zero hazard
        renormalise=True   the hazard is averaged over the cells that still hold a sequence"""
        weight = {g: np.ones(len(m)) if w is None else w[m] for g, m in self.member.items()}
        mass = np.bincount(self.cell["threshold"], weight["threshold"], self.n_cells)
        other = np.bincount(self.cell["comparison"], weight["comparison"], self.n_cells)
        if mass.sum() <= 0 or np.any((mass > 0) & (other <= 0)):
            return None
        out = {}
        for g in GROUPS:
            n, e = self._tables(g, weight[g])
            h = np.divide(e, n, out=np.zeros_like(e), where=n > 0)
            stay = np.cumprod(1 - h, axis=1)
            before = np.c_[np.ones(self.n_cells), stay[:, :-1]]
            empty = n <= 0
            if renormalise:
                q = mass[:, None] * before * ~empty
                hazard = np.divide((q * h).sum(0), q.sum(0), out=np.full(HORIZON, np.nan), where=q.sum(0) > 0)
                S = np.cumprod(1 - hazard)
            else:
                S = (mass[:, None] * stay).sum(0) / mass.sum()
                prev = np.r_[1.0, S[:-1]]
                hazard = np.where(prev > 0, 1 - S / np.where(prev > 0, prev, 1), np.nan)
            N, E = n.sum(0), e.sum(0)
            raw = np.where(N > 0, E / np.where(N > 0, N, 1), np.nan)
            out[g] = {**summaries(hazard, S, raw, N), "empty_cell_weight": (mass[:, None] * empty).sum(0) / mass.sum()}
        t, c = out["threshold"], out["comparison"]
        ratio = lambda a, b: a / b if np.isfinite(b) and b > 0 else np.nan
        out["difference"] = {
            "first": t["hazard"][0] - c["hazard"][0],
            "pooled": t["pooled"] - c["pooled"],
            "pooled_observed": t["pooled_observed"] - c["pooled_observed"],
            "G4": t["B"] - c["B"],
            "G4_from_second": t["B_from_second"] - c["B_from_second"],
        }
        out["ratio"] = {
            "first": ratio(t["hazard"][0], c["hazard"][0]),
            "pooled": ratio(t["pooled"], c["pooled"]),
            "pooled_observed": ratio(t["pooled_observed"], c["pooled_observed"]),
        }
        return out


def pooled(hazard, S, d=D):
    """Expected substitutions divided by expected opportunities, 1 to d."""
    prev = np.r_[1.0, S[:-1]][:d]
    return float((prev * hazard[:d]).sum() / prev.sum())


def summaries(hazard, S, raw, n):
    """Article equations (2) to (5) for one group; *_from_second starts at the second opportunity."""
    later = np.r_[1.0, S[1 : HORIZON - 1] / S[0]] if S[0] > 0 else np.full(HORIZON - 1, np.nan)
    from_second = float((later * hazard[1:]).sum() / later.sum())
    p = pooled(hazard, S)
    return {
        "hazard": hazard,
        "stay": S,
        "hazard_observed": raw,
        "at_risk": n,
        "pooled": p,
        "pooled_observed": float((n[:D] * raw[:D]).sum() / n[:D].sum()) if n[:D].sum() > 0 else np.nan,
        "B": p - float(hazard[0]),
        "V": float((hazard[0] - hazard[1]) * (1 - hazard[0])),
        "pooled_from_second": from_second,
        "B_from_second": from_second - float(hazard[1]),
    }


# ---------------------------------------------------------------- further quantities computed from an estimate
def horizons(r):
    """Differences and pooled-to-first ratios with 3, 4 and 5 opportunities, and with opportunities grouped in pairs."""
    t, c = r["threshold"], r["comparison"]
    first = r["difference"]["first"]
    over = lambda x: x / first if first > 0 else np.nan
    q = {}
    for d in (3, 4, 5):
        x = pooled(t["hazard"], t["stay"], d) - pooled(c["hazard"], c["stay"], d)
        q[f"G{d}"], q[f"pooled_to_first_{d}"] = x - first, over(x)
    q["pooled_to_first_observed"] = over(r["difference"]["pooled_observed"])
    a, b = pairs(t["stay"]), pairs(c["stay"])
    one = a["first"] - b["first"]
    q["pairs_change"] = (a["pooled"] - a["first"]) - (b["pooled"] - b["first"])
    q["pairs_pooled_to_first"] = (a["pooled"] - b["pooled"]) / one if one > 0 else np.nan
    return q


def pairs(S):
    """First and pooled probability when opportunities 1-2 and 3-4 are each treated as one."""
    return {"first": 1 - S[1], "pooled": (1 - S[3]) / (1 + S[1])}


def log_ratios(hazard):
    """log(h2/h1), log(h3/h2), log(h4/h3); NaN where a hazard is not positive."""
    h = np.asarray(hazard, float)[:4]
    h = np.where(h > 0, h, np.nan)
    return np.log(h[1:] / h[:-1])


def lower_bound_on_drift(draws, points):
    """Simultaneous lower bound on the largest increase in log hazard over the first three transitions of both groups.

    draws and points: group -> log ratios (replicates x 3, and 3). Bonferroni over the six ratios, one-sided 5%."""
    detail, low = {}, []
    for g in draws:
        x = np.asarray(draws[g], float)
        missing = np.isnan(x).sum(0)
        limit = [float(np.nanquantile(x[:, j], 0.05 / 6)) if missing[j] <= MAX_UNDEFINED else None for j in range(3)]
        detail[g] = {
            "log_ratio": points[g],
            "interval": np.nanquantile(x, [0.025, 0.975], axis=0).T,
            "lower_limit": limit,
            "undefined": missing,
        }
        low += [v for v in limit if v is not None]
    return {"bound": max([0.0] + low), "by_group": detail}


# ---------------------------------------------------------------- bootstrap
def cluster_weights(labels, seed=SEED, replicates=REPLICATES):
    """Yield, per replicate, the number of times each landmark's cluster is drawn."""
    code, names = pd.factorize(np.asarray(labels))
    rng, n = np.random.default_rng(seed), len(names)
    for _ in range(replicates):
        yield np.bincount(rng.integers(0, n, n), minlength=n).astype(float)[code]


def flat(x, prefix=""):
    """Nested dict -> {'a.b': value}."""
    out = {}
    for k, v in x.items():
        out.update(flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {prefix + k: v})
    return out


def percentile(rows):
    """95% percentile intervals and undefined counts. rows: one flat dict (or None) per replicate; arrays elementwise."""
    keys = next(r for r in rows if r is not None).keys()
    interval, undefined = {}, {}
    for k in keys:
        shape = np.shape(next(r for r in rows if r is not None)[k])
        x = np.array([np.full(shape, np.nan) if r is None else r[k] for r in rows], float)
        x[~np.isfinite(x)] = np.nan
        undefined[k] = np.isnan(x).sum(0)
        with np.errstate(all="ignore"):
            q = np.nanquantile(x, [0.025, 0.975], axis=0) if np.isfinite(x).any() else np.full((2, *shape), np.nan)
        interval[k] = q.T
    return interval, undefined


def clean(x):
    """Plain lists and numbers for JSON; undefined values become null."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_, str)) or x is None:
        return bool(x) if isinstance(x, np.bool_) else x
    if isinstance(x, (int, np.integer)):
        return int(x)
    return float(x) if np.isfinite(x) else None
