"""Coverage and power of the pair-model test (Supplement E.5, Table E6). Synthetic sequences only.

python pair_model_simulation.py run DESIGN [N]     DESIGN is A, B or C; first N of 100 replicates (6 to 60 minutes each)
python pair_model_simulation.py summary            retention of the reference contrast and rejection of zero"""

import json
import sys

import numpy as np

import pair_model as P
from paths import OUT, RESULTS, save

D, DELTA, REPLICATES, DRAWS = 4, 0.10, 100, 99
GRID = np.unique(np.r_[np.exp(np.linspace(np.log(0.005), np.log(0.6), 16)), 0.03, 0.05, 0.10, 0.20])
WEIGHTS = [0.65, 0.35]
COMPARISON = [0.05, 0.10]  # starting probabilities of the comparison group, with the weights above
DESIGNS = {
    "A": dict(threshold=[0.05, 0.10], kappa=0.0, seed=1000),
    "B": dict(threshold=[0.03, 0.20], kappa=0.0, seed=2000),
    "C": dict(threshold=[0.03, 0.20], kappa=np.log(1.5), seed=3000),
}
SIZE = {"threshold": (590, 8.0), "comparison": (650, 11.0)}  # players and median number of sequences


def simulate_group(rng, start, players, median, kappa):
    """Per player the mean survival indicators and, with two or more sequences, the mean joint survival of pairs."""
    n = np.maximum(1, np.round(np.exp(rng.normal(np.log(median), 1.0, players)))).astype(int)
    base = rng.choice(start, players, p=WEIGHTS)
    single, joint = np.zeros((players, D)), np.full((players, D * D), np.nan)
    for i in range(players):
        h0 = base[i] * np.exp(rng.uniform(-kappa / 2, kappa / 2, n[i]))
        step = rng.choice([-1, 0, 1], (n[i], D - 1), p=[0.25, 0.5, 0.25])
        h = np.clip(h0[:, None] * np.exp(np.c_[np.zeros(n[i]), np.cumsum(step, 1)] * DELTA), 0, P.CAP)
        alive = np.cumprod(rng.random((n[i], D)) > h, 1).astype(float)
        single[i] = alive.mean(0)
        if n[i] >= 2:
            s = alive.sum(0)
            joint[i] = ((np.outer(s, s) - alive.T @ alive) / (n[i] * (n[i] - 1))).ravel()
    return single, joint, n >= 2


def moments(group, rows=slice(None)):
    single, joint, two = (x[rows] for x in group)
    return np.r_[single.mean(0), joint[two].mean(0)]


def average_probability(start):
    """Mean probability over the four decisions when every sequence starts at its player's baseline."""
    step, change = P.paths(DELTA, D)
    q = np.prod(np.where(step == 0, 0.5, 0.25), 1)
    return sum(w * np.mean(q @ np.clip(g * np.exp(change), 0, P.CAP)) for g, w in zip(start, WEIGHTS))


def run(design, limit=REPLICATES):
    c, path = DESIGNS[design], OUT / f"pair_model_simulation_{design}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    M, average = P.pair_types(GRID, D, DELTA, c["kappa"])
    reference = average_probability(c["threshold"]) - average_probability(COMPARISON)
    done = {json.loads(x)["replicate"] for x in open(path)} if path.exists() else set()
    for k in sorted(set(range(limit)) - done):
        rng = np.random.default_rng(c["seed"] + k)
        g1 = simulate_group(rng, c["threshold"], *SIZE["threshold"], c["kappa"])
        g0 = simulate_group(rng, COMPARISON, *SIZE["comparison"], c["kappa"])
        n1, n0, draws = len(g1[0]), len(g0[0]), []
        for _ in range(DRAWS):
            a, b = rng.integers(0, n1, n1), rng.integers(0, n0, n0)
            draws.append(np.r_[moments(g1, a), moments(g0, b)])
        r = {"replicate": k, "reference_contrast": reference}
        for name, x in {"reference": reference, "zero": 0.0}.items():
            if design == "A" and name == "zero":  # the reference contrast of A is zero
                r[name] = r["reference"]
                continue
            s, crit, rejected = P.test_contrast(M, average, moments(g1), moments(g0), np.array(draws), n1 + n0, x)
            r[name] = {"statistic": s, "critical_value": crit, "rejected": rejected}
        with open(path, "a") as fh:
            fh.write(json.dumps(r) + "\n")
        print(design, k, "done", flush=True)


def summary():
    out = {}
    for d in DESIGNS:
        name = f"pair_model_simulation_{d}.jsonl"
        rows = [json.loads(x) for x in open(OUT / name if (OUT / name).exists() else RESULTS / name)]
        kept = np.mean([not r["reference"]["rejected"] for r in rows])
        out[d] = {
            "replicates": len(rows),
            "reference_contrast": rows[0]["reference_contrast"],
            "reference_retained": kept,
            "standard_error": np.sqrt(kept * (1 - kept) / len(rows)),
            "zero_rejected": np.mean([r["zero"]["rejected"] for r in rows]),
        }
    save("pair_model_simulation.json", out)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["run"] and len(a) in (2, 3):
        run(a[1], int(a[2]) if len(a) == 3 else REPLICATES)
    elif a == ["summary"]:
        summary()
    else:
        sys.exit(__doc__)
