"""Grouped-time model for all recorded opportunities (Supplement D.2).

    log(-log(1 - p)) = intercept (period class x half of the period) + margin bands + time in the stint + starting status
                       + home court + share of regulation elapsed + effect of the foul count

Zero fouls are the reference. At one to three fouls the effect varies by period class and margin band, at four by period
class, and at five it is common. Thin regions are pooled by the rule in regions()."""

import numpy as np
import pandas as pd
from scipy import sparse, stats

Z = 1.959963984540054
MIN_ROWS, MIN_EVENTS = 200, 20
NONE = "not estimated"
# foul count and period classes of the reported risk ratios
READINGS = {
    "1 foul, all": (1, (0, 1, 2, 3)),
    "2 fouls, Q1": (2, (0,)),
    "2 fouls, Q2": (2, (1,)),
    "3 fouls, Q1-Q2": (3, (0, 1)),
    "4 fouls, Q3": (4, (2,)),
    "4 fouls, Q4OT": (4, (3,)),
    "5 fouls, all": (5, (0, 1, 2, 3)),
}


def thin(rows, events):
    return rows < MIN_ROWS or events < MIN_EVENTS


def regions(d):
    """(foul count, period class, margin band) -> name of the pooled region, from the thin-cell rule."""
    n = d.groupby(["fouls", "period_class", "margin_band"]).substituted.agg(["size", "sum"])
    count = {k: tuple(v) for k, v in zip(n.index, n.to_numpy())}
    total = lambda f, cells: np.sum([count.get((f, *c), (0, 0)) for c in cells], axis=0)
    name = {}

    def assign(f, cells, label):
        for c in cells:
            name[(f, *c)] = label

    every = lambda ps: [(p, b) for p in ps for b in range(6)]
    for f in (1, 2, 3, 4):
        halves = set()
        for p in range(4):
            options = [[[(p, b)] for b in range(6)], [[(p, b), (p, b + 1)] for b in (0, 2, 4)], [every([p])]]
            for groups in options if f < 4 else options[2:]:
                if not any(thin(*total(f, g)) for g in groups):
                    for i, g in enumerate(groups):
                        assign(f, g, f"{f} fouls, period {p}, bands {len(groups)}, {i}")
                    break
            else:
                halves.add(p // 2)
        for h in halves:
            cells = every((2 * h, 2 * h + 1))
            assign(f, cells, NONE if thin(*total(f, cells)) else f"{f} fouls, half {h}")
    assign(5, every(range(4)), NONE if thin(*total(5, every(range(4)))) else "5 fouls")
    return name


def probability(eta):
    mu = np.exp(np.clip(eta, -35.0, 8.0))
    return -np.expm1(-mu), mu * np.exp(-mu)  # probability and its derivative in eta


def group_sum(code, n, X, weight):
    """Sum of weight * X over the rows of each group."""
    return sparse.csr_matrix((weight, (code, np.arange(len(code)))), shape=(n, len(code))) @ X


class Model:
    """Maximum likelihood fit for one season.

    region       pooled regions; computed from d if not given
    extra        name -> column added to the baseline
    by_starter   add interactions between foul count and starting status
    split        foul effects that hold for part of the records: name -> boolean rows. Each adds to the region's effect.
    """

    def __init__(self, d, region=None, extra=None, by_starter=False, split=None, score_tolerance=0.0):
        self.d = d = d.reset_index(drop=True)
        n = len(d)
        self.region = regions(d) if region is None else region
        self.f, self.pc, self.starter = d.fouls.to_numpy(int), d.period_class.to_numpy(int), d.starter.to_numpy(float)
        band = d.margin_band.to_numpy(int)
        base = {f"intercept {p}{h}": (self.pc == p) & (d.period_half.to_numpy() == h) for p in range(4) for h in (0, 1)}
        base.update({f"margin {b}": band == b for b in range(1, 6)})
        base.update({f"stint {k}": d.stint_band.to_numpy() == k for k in range(1, 5)})
        base.update(starter=self.starter, home=d.home.to_numpy(), share=d.share_of_regulation.to_numpy())
        base.update(extra or {})
        self.n_base = len(base)
        # region of each row if the player had f fouls
        label = np.array(
            [[self.region.get((f, p, b), NONE) for b in range(6)] for f in range(1, 6) for p in range(4)]
        ).reshape(5, 4, 6)
        self.label = {f: label[f - 1][self.pc, band] for f in range(1, 6)}
        names = [r for f in range(1, 6) for r in sorted(set(label[f - 1].ravel()) - {NONE})]
        self.column = {r: self.n_base + i for i, r in enumerate(names)}
        own = np.full(n, NONE, dtype=object)
        for f in range(1, 6):
            own[self.f == f] = self.label[f][self.f == f]
        self.used = (self.f == 0) | (own != NONE)
        self.starter_columns = self._starter_groups() if by_starter else {}
        self.split = split or {}
        k = self.n_base + len(names)
        for g in self.starter_columns:
            self.starter_columns[g] = k
            k += 1
        self.split_column = {s: k + i for i, s in enumerate(self.split)}
        X = np.zeros((n, k + len(self.split)))
        for i, x in enumerate(base.values()):
            X[:, i] = x
        rows = np.flatnonzero((self.f > 0) & self.used)
        X[rows, [self.column[r] for r in own[rows]]] = 1.0
        for (f, ps), c in self.starter_columns.items():
            m = (self.f == f) & np.isin(self.pc, ps) & self.used
            X[m, c] = self.starter[m]
        for s, m in self.split.items():
            X[m, self.split_column[s]] = 1.0
        self.names = list(base) + names + [f"{g} x starter" for g in self.starter_columns] + list(self.split)
        self.X, self.y = X, d.substituted.to_numpy(float)
        self._fit(score_tolerance)

    def _starter_groups(self):
        """Groups of period classes with their own interaction; merged within a foul count if either group is thin."""
        out = {}
        count = lambda f, ps, s: (
            (m := (self.f == f) & np.isin(self.pc, ps) & (self.starter == s) & self.used).sum(),
            self.d.substituted.to_numpy()[m].sum(),
        )
        for f, groups in {
            1: ((0, 1), (2, 3)),
            2: ((0, 1), (2, 3)),
            3: ((0, 1), (2, 3)),
            4: ((0, 1), (2,), (3,)),
            5: ((0, 1, 2, 3),),
        }.items():
            groups = [g for g in groups if count(f, g, 1)[0] + count(f, g, 0)[0] > 0]
            if any(thin(*count(f, g, s)) for g in groups for s in (0, 1)):
                groups = [tuple(sorted(p for g in groups for p in g))]
                if any(thin(*count(f, groups[0], s)) for s in (0, 1)):
                    continue
            out.update({(f, g): None for g in groups})
        return out

    # ------------------------------------------------------------ fit
    def _terms(self, b):
        """Negative log likelihood, score and curvature of each record in its linear predictor (zero if not used)."""
        y, use = self.y, self.used
        mu = np.exp(np.clip(self.X @ b, -35.0, 8.0))
        q, p = np.exp(-mu), np.maximum(-np.expm1(-mu), 1e-300)
        score = use * (y * mu * q / p - (1 - y) * mu)
        curvature = use * ((1 - y) * mu - y * mu * q * ((1 - mu) * p - mu * q) / p**2)
        return -np.sum(use * (y * np.log(p) - (1 - y) * mu)), score, curvature

    def cross_product(self, w):
        """X' diag(w) X, computed in blocks of rows."""
        blocks = range(0, len(w), 50000)
        return sum((self.X[a : a + 50000] * w[a : a + 50000, None]).T @ self.X[a : a + 50000] for a in blocks)

    def _fit(self, score_tolerance):
        X = self.X
        b = np.zeros(X.shape[1])
        value, score, curvature = self._terms(b)
        for _ in range(100):
            H = self.cross_product(curvature)
            gradient = X.T @ score
            step = np.linalg.solve(H, gradient)
            if np.max(np.abs(step)) < 1e-9 or np.max(np.abs(gradient)) < score_tolerance:
                break
            t = 1.0
            while t > 1e-12:
                new = self._terms(b + t * step)
                if new[0] <= value + 1e-9:
                    break
                t /= 2
            b, (value, score, curvature) = b + t * step, new
        else:
            raise RuntimeError("the fit did not converge")
        self.b, self.inverse, self.score, self.fitted_rows = b, np.linalg.inv(H), score, int(self.used.sum())

    def clusters(self, unit):
        """Code of each record's cluster: 'game', 'player_id' or 'team_season'."""
        return pd.factorize(self.d["game_id" if unit == "game" else unit])[0]

    def covariance(self, second=None):
        """Sandwich covariance clustered by game, or by game and a second unit."""

        def meat(code):
            S = group_sum(code, code.max() + 1, self.X, self.score)
            return S.T @ S

        game = self.clusters("game")
        M = meat(game)
        if second:
            other = self.clusters(second)
            M = M + meat(other) - meat(pd.factorize(game * (other.max() + 1) + other)[0])
        return self.inverse @ M @ self.inverse

    # ------------------------------------------------------------ standardised log risk ratios
    def log_ratio(self, f, periods, who=None, add=(), rows=None):
        """L(f, P) and its gradient: the mean fitted probability over the records of the period classes (optionally of
        starters, who=1, or non-starters, who=0) with f fouls, against zero fouls. add: split terms included in the effect.
        """
        keep = np.isin(self.pc, periods) if rows is None else rows
        if who is not None:
            keep = keep & (self.starter == who)
        keep = np.flatnonzero(keep)
        label = self.label[f][keep]
        if np.any(label == NONE):
            return None
        X = self.X[keep, : self.n_base]
        eta = X @ self.b[: self.n_base]
        column = np.array([self.column[r] for r in label])
        effect = self.b[column].copy()
        parts = [(column, np.ones(len(keep)))]
        for (g, ps), c in self.starter_columns.items():
            if g == f:
                x = self.starter[keep] * np.isin(self.pc[keep], ps)
                effect += self.b[c] * x
                parts.append((np.full(len(keep), c), x))
        for s in add:
            c = self.split_column[s]
            effect += self.b[c]
            parts.append((np.full(len(keep), c), np.ones(len(keep))))
        p0, d0 = probability(eta)
        p1, d1 = probability(eta + effect)
        gradient = np.zeros(len(self.b))
        gradient[: self.n_base] = X.T @ d1 / p1.sum() - X.T @ d0 / p0.sum()
        for c, x in parts:
            gradient += np.bincount(c, d1 * x, len(self.b)) / p1.sum()
        return float(np.log(p1.sum() / p0.sum())), gradient

    def readings(self, who=None):
        return {k: self.log_ratio(f, ps, who) for k, (f, ps) in READINGS.items()}


def interval(reading, V, df=None):
    """Estimate, standard error and 95% interval of a (value, gradient) pair."""
    value, g = reading
    se = float(np.sqrt(max(g @ V @ g, 0.0)))
    c = Z if df is None else stats.t.ppf(0.975, max(df, 1.0))
    return {"estimate": value, "se": se, "interval": [value - c * se, value + c * se]}


def minus(a, b):
    return None if a is None or b is None else (a[0] - b[0], a[1] - b[1])


def risk_ratio(reading, V):
    x = interval(reading, V)
    return {
        "risk_ratio": np.exp(x["estimate"]),
        "interval": np.exp(x["interval"]),
        "log": x["estimate"],
        "se_log": x["se"],
    }


# ---------------------------------------------------------------- small-sample correction for two-way clustering
class SmallSample:
    """CR2-corrected covariance for clustering by game and team-season, with Bell-McCaffrey degrees of freedom."""

    def __init__(self, m):
        X, mu = m.X, np.exp(np.clip(m.X @ m.b, -35.0, 8.0))
        w = m.used * mu * mu * np.exp(-mu) / np.maximum(-np.expm1(-mu), 1e-300)  # expected information
        game, team = m.clusters("game"), m.clusters("team_season")
        cell, index = pd.factorize(game * (team.max() + 1) + team)
        self.of_game, self.of_team = index // (team.max() + 1), index % (team.max() + 1)
        information = m.cross_product(w)
        value, U = np.linalg.eigh((information + information.T) / 2)
        root, inverse_root = U * value**0.5 @ U.T, U * value**-0.5 @ U.T
        self.root, self.inverse_root, self.inverse = root, inverse_root, m.inverse
        info = np.array([(X[r] * w[r, None]).T @ X[r] for r in pd.Series(cell).groupby(cell).indices.values()])
        k = X.shape[1]
        by = lambda code: np.array(
            sparse.csr_matrix((np.ones(len(code)), (code, np.arange(len(code))))) @ info.reshape(len(info), -1)
        ).reshape(-1, k, k)
        self.info = {"game": by(self.of_game), "team": by(self.of_team), "cell": info}
        self.adjust, self.score = {}, {}
        for unit, code in (("game", game), ("team", team), ("cell", cell)):
            S = group_sum(code, code.max() + 1, X, m.score)
            v, u = np.linalg.eigh(inverse_root @ self.info[unit] @ inverse_root)
            scale = np.where(1 - v > 1e-8, 1 / np.sqrt(np.maximum(1 - v, 1e-8)), 1.0)
            self.adjust[unit] = (u * scale[:, None, :]) @ np.swapaxes(u, 1, 2)
            self.score[unit] = np.einsum("nij,nj->ni", self.adjust[unit], S @ inverse_root) @ root
        self.sign = {"game": 1.0, "team": 1.0, "cell": -1.0}

    def variance(self, g):
        a = self.inverse @ g
        return sum(s * np.sum((self.score[u] @ a) ** 2) for u, s in self.sign.items())

    def degrees_of_freedom(self, g):
        c = self.root @ (self.inverse @ g)
        b, u, d = {}, {}, {}
        for k in self.sign:
            b[k] = np.einsum("nij,j->ni", self.adjust[k], c) @ self.inverse_root
            Lb = np.einsum("nij,nj->ni", self.info[k], b[k])
            d[k], u[k] = np.sum(b[k] * Lb, 1), Lb @ self.inverse_root
        trace = sum(s * np.sum(d[k] - np.sum(u[k] ** 2, 1)) for k, s in self.sign.items())
        square = sum(np.sum(d[k] ** 2 - 2 * d[k] * np.sum(u[k] ** 2, 1)) for k in self.sign)
        at = {"game": self.of_game, "team": self.of_team, "cell": slice(None)}
        for x, y, s in (("game", "team", 1.0), ("game", "cell", -1.0), ("team", "cell", -1.0)):
            A = np.einsum("ni,nij,nj->n", b[x][at[x]], self.info["cell"], b[y][at[y]])
            square += 2 * s * np.sum(A**2 - 2 * A * np.sum(u[x][at[x]] * u[y][at[y]], 1))
        F = sum(s * u[k].T @ u[k] for k, s in self.sign.items())
        return trace**2 / (square + np.sum(F * F))


def homogeneity(values, se, df=None):
    """p-value for equal effects in all seasons: chi-square, or Welch's F with the degrees of freedom of each estimate."""
    x, w = np.asarray(values), 1 / np.asarray(se) ** 2
    k, mean = len(x), np.sum(w * x) / w.sum()
    q = np.sum(w * (x - mean) ** 2)
    if df is None:
        return float(stats.chi2.sf(q, k - 1))
    lam = np.sum((1 - w / w.sum()) ** 2 / np.asarray(df))
    return float(stats.f.sf(q / (k - 1) / (1 + 2 * (k - 2) * lam / (k * k - 1)), k - 1, (k * k - 1) / (3 * lam)))
