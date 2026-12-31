"""Do NBA patterns carry over to a five-foul limit? (Supplement F.1, Table F1)

Writes transfer.json. Two statistics are compared with the 2023-24 NBA and the 2024 WNBA: the difference between Q3 and Q4 with
overtime at three fouls, and between Q1 and Q2 at one foul, on the log risk-ratio scale. A five-foul player is matched to an
NBA or WNBA player with the same number of fouls used, or of fouls remaining. Running time: a few minutes; 5 GB of memory.
"""

import numpy as np
import pandas as pd
from scipy import sparse

import grouped_time_model as G
import sequences as Q
from estimate import clean
from paths import DATA, save

SLACK, CONTROL = 0.15, 0.30  # width added to each band; lower limit required of the two controls
Q1, Q2, Q3, Q4 = 0, 1, 2, 3
STATISTICS = {"three fouls, Q3 minus Q4OT": (3, Q3, Q4), "one foul, Q1 minus Q2": (1, Q1, Q2)}
CONTROLS = {"control, four fouls in Q3": (4, Q3), "control, two fouls in Q1": (2, Q1)}


# ---------------------------------------------------------------- reference competitions (six-foul limit)
def reference_predictions():
    """Value and standard error of each statistic under both ways of matching, in each reference competition.

    'remaining' shifts the foul count by one and keeps zero fouls as the reference; 'remaining, both shifted' also shifts the
    reference to one foul."""
    out = {}
    for name in ("nba_2023-24", "wnba_2024"):
        m = G.Model(pd.read_parquet(DATA / "transfer_reference" / f"{name}.parquet"))
        V, out[name] = m.covariance(), {}
        for s, (f, p, q) in STATISTICS.items():
            gap = lambda k: G.minus(m.log_ratio(k, (p,)), m.log_ratio(k, (q,)))
            out[name][s] = {
                "used": G.interval(gap(f), V),
                "remaining": G.interval(gap(f + 1), V),
                "remaining, both shifted": G.interval(G.minus(gap(f + 1), gap(1)), V),
            }
    return out


def boundaries(reference):
    """Bands of the two predictions and the boundary halfway between them."""
    out = {}
    for s in STATISTICS:
        for rule in ("remaining", "remaining, both shifted"):
            r, u = ([x[s][k] for x in reference.values()] for k in (rule, "used"))
            band = lambda xs: [
                min(x["estimate"] - 1.96 * x["se"] for x in xs) - SLACK,
                max(x["estimate"] + 1.96 * x["se"] for x in xs) + SLACK,
            ]
            out.setdefault(s, {})[rule] = {
                "boundary": (min(x["estimate"] for x in r) + max(x["estimate"] for x in u)) / 2,
                "band_remaining": band(r),
                "band_used": band(u),
            }
    return out


# ---------------------------------------------------------------- five-foul fits
class FiveFoulModel:
    """The model of D.2 for several seasons together, with sparse matrices. Each season has its own intercepts. At one to four
    fouls the effect varies by period class and margin band; thin bands are merged (six, three, one), periods are not.
    """

    def __init__(self, d):
        self.y, self.fouls, self.pc = d.substituted.to_numpy(float), d.fouls.to_numpy(int), d.period_class.to_numpy(int)
        band, n = d.margin_band.to_numpy(int), len(d)
        season = pd.factorize(d.season, sort=True)[0]
        columns = [(season * 8 + self.pc * 2 + d.period_half.to_numpy(int), np.ones(n))]
        k = 8 * (season.max() + 1)
        for x, m in ((band, 5), (d.stint_band.to_numpy(int), 4)):
            columns.append((k + np.maximum(x, 1) - 1, (x > 0).astype(float)))
            k += m
        for c in ("starter", "home", "neutral", "share_of_regulation"):
            if c in d and d[c].nunique() > 1:
                columns.append((np.full(n, k), d[c].to_numpy(float)))
                k += 1
        self.n_base = k
        lookup = self._regions(d, k)
        self.region = {f: lookup[f - 1][self.pc, band] for f in (1, 2, 3, 4)}
        own = np.full(n, -1)
        for f in self.region:
            own[self.fouls == f] = self.region[f][self.fouls == f]
        used = (self.fouls == 0) | (own >= 0)
        K = int(lookup.max()) + 1
        columns.append((np.maximum(own, 0), (own >= 0).astype(float)))
        index, value = (np.stack(x, 1).ravel() for x in zip(*columns))
        self.X = sparse.csr_matrix((value, index, np.arange(0, len(value) + 1, len(columns))), shape=(n, K))
        self.K = K
        self._fit(self.X[used], self.y[used], pd.factorize(d.season.astype(str) + "|" + d.game_id.astype(str))[0][used])

    def _regions(self, d, k):
        t = np.zeros((4, 4, 6, 2))
        for (f, p, b), v in (
            d[d.fouls.between(1, 4)]
            .groupby(["fouls", "period_class", "margin_band"])
            .substituted.agg(["size", "sum"])
            .iterrows()
        ):
            t[f - 1, p, b] = v
        out = np.full((4, 4, 6), -1)
        for f in range(4):
            for p in range(4):
                for width in (1, 2, 6):
                    groups = [range(b, b + width) for b in range(0, 6, width)]
                    if not any(G.thin(*t[f, p, list(g)].sum(0)) for g in groups):
                        for g in groups:
                            out[f, p, list(g)] = k
                            k += 1
                        break
        return out

    def _fit(self, X, y, game):
        b = np.zeros(self.K)

        def terms(b):
            mu = np.exp(np.clip(X @ b, -35.0, 8.0))
            q, p = np.exp(-mu), np.maximum(-np.expm1(-mu), 1e-300)
            return (
                -np.sum(y * np.log(p) - (1 - y) * mu),
                y * mu * q / p - (1 - y) * mu,
                (1 - y) * mu - y * mu * q * ((1 - mu) * p - mu * q) / p**2,
            )

        value, score, curvature = terms(b)
        for _ in range(100):
            H = (X.T @ X.multiply(curvature[:, None]).tocsr()).toarray()
            step = np.linalg.solve(H, X.T @ score)
            if np.max(np.abs(step)) < 1e-9:
                break
            t = 1.0
            while t > 1e-12:
                new = terms(b + t * step)
                if new[0] <= value + 1e-7:
                    break
                t /= 2
            b, (value, score, curvature) = b + t * step, new
        else:
            raise RuntimeError("the fit did not converge")
        S = (sparse.csr_matrix((score, (game, np.arange(len(game))))) @ X).toarray()
        inverse = np.linalg.inv(H)
        self.b, self.V = b, inverse @ (S.T @ S) @ inverse

    def log_ratio(self, f, p):
        rows = np.flatnonzero(self.pc == p)
        X = self.X[rows][:, : self.n_base]
        eta, c = X @ self.b[: self.n_base], self.region[f][rows]
        p0, d0 = G.probability(eta)
        p1, d1 = G.probability(eta + self.b[c])
        g = np.bincount(c, d1, self.K) / p1.sum()
        g[: self.n_base] += X.T @ d1 / p1.sum() - X.T @ d0 / p0.sum()
        return float(np.log(p1.sum() / p0.sum())), g


def five_foul(competition, strict=False):
    seasons = [s for c, ss in Q.BLOCKS.values() if c == competition for s in ss]
    columns = [
        "game_id",
        "period_class",
        "period_half",
        "fouls",
        "margin_band",
        "stint_band",
        "starter",
        "home",
        "share_of_regulation",
        "substituted",
        "strict_stoppage",
    ] + (["neutral", "five_on_court"] if competition == "college_women" else [])
    d = pd.concat(
        [
            pd.read_parquet(DATA / competition / s / "opportunities.parquet", columns=columns).assign(season=s)
            for s in seasons
        ],
        ignore_index=True,
    )
    if "five_on_court" in d:
        d = d[d.five_on_court == 1]
    if strict:
        d = d[d.strict_stoppage == 1]
    m = FiveFoulModel(d.reset_index(drop=True))
    out = {s: G.interval(G.minus(m.log_ratio(f, p), m.log_ratio(f, q)), m.V) for s, (f, p, q) in STATISTICS.items()}
    return {**out, **{s: G.interval(m.log_ratio(f, p), m.V) for s, (f, p) in CONTROLS.items()}}


def main():
    reference = reference_predictions()
    result = {"reference": reference, "boundaries": boundaries(reference), "control_limit": CONTROL}
    for c in ("euroleague", "college_women"):
        result[c] = {"all_opportunities": five_foul(c)}
        result[c]["strict_stoppages"] = five_foul(c, strict=True)
        print(c, "done", flush=True)
    save("transfer.json", clean(result))


if __name__ == "__main__":
    main()
