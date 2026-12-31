"""Bounds on the difference between two groups' average probabilities from repeated sequences (Supplement E.4 and E.5).

Each sequence follows a path of removal probabilities on a grid. Consecutive log probabilities differ by at most delta, and
the starting probabilities of two sequences of one player by at most a factor exp(kappa). The data enter through the average
survival S_j of a player's sequences and the joint survival J_ab of his ordered pairs. Whether a value of the contrast is
compatible with these moments is tested as in Fang, Santos, Shaikh and Torgovitsky (2023), with two changes described in E.4:
the restricted estimate minimises a weighted supremum norm, and the weights are bootstrap standard deviations."""

import itertools

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

GRID = np.exp(np.linspace(np.log(0.005), np.log(0.95), 24))
SCAN = np.round(np.linspace(-0.5, 0.5, 21), 6)
CAP, ALPHA, TOLERANCE = 0.999, 0.05, 0.0025


def solve(cost, **constraints):
    r = linprog(cost, method="highs", **constraints)
    if r.status != 0:
        raise RuntimeError(f"linear programme: {r.message}")
    return r


# ---------------------------------------------------------------- the model on the grid
def paths(delta, D):
    """All sequences of steps -1, 0, 1 between D opportunities, and the cumulative log change."""
    steps = np.array(list(itertools.product((-1, 0, 1), repeat=D - 1)))
    return steps, np.c_[np.zeros(len(steps)), np.cumsum(steps, 1)] * delta


def pair_types(grid, D, delta, kappa):
    """Matrix from type probabilities to moments (S_j, then J_ab), and each type's average probability in sequence A."""
    _, change = paths(delta, D)
    H = np.clip(grid[:, None, None] * np.exp(change[None]), 0, CAP)
    S, n = np.cumprod(1 - H, 2), H.shape[1]
    columns, average = [], []
    for a, b in itertools.product(range(len(grid)), repeat=2):
        if abs(np.log(grid[b] / grid[a])) <= kappa + 1e-12:
            A, B = np.repeat(S[a], n, 0), np.tile(S[b], (n, 1))
            columns.append(np.hstack([A, (A[:, :, None] * B[:, None, :]).reshape(len(A), -1)]))
            average.append(np.repeat(H[a].mean(1), n))
    return np.vstack(columns).T, np.concatenate(average)


def two_groups(M, average, contrast):
    """Joint system for both groups. The last three rows are known: two probability sums and the contrast."""
    p, n = M.shape
    zero = np.zeros((p, n))
    A = np.vstack(
        [
            np.hstack([M, zero]),
            np.hstack([zero, M]),
            np.r_[np.ones(n), np.zeros(n)],
            np.r_[np.zeros(n), np.ones(n)],
            np.r_[average, -average],
        ]
    )
    return A, np.r_[np.zeros(2 * p, bool), np.ones(3, bool)], np.array([1.0, 1.0, contrast])


# ---------------------------------------------------------------- the test
def _supremum(At, scale, v):
    """Largest t'v subject to A't <= 0 and a scaled L1 norm of t of at most one."""
    p, n = len(v), At.shape[0]
    upper = sparse.vstack(
        [
            sparse.hstack([At, sparse.csr_matrix((n, 2 * p))]),
            sparse.csr_matrix(np.r_[np.zeros(p), np.ones(2 * p)][None]),
        ]
    ).tocsr()
    equal = sparse.csr_matrix(np.hstack([np.diag(scale), -np.eye(p), np.eye(p)]))
    r = solve(
        np.r_[-v, np.zeros(2 * p)],
        A_ub=upper,
        b_ub=np.r_[np.zeros(n), 1.0],
        A_eq=equal,
        b_eq=np.zeros(p),
        bounds=[(None, None)] * p + [(0, None)] * (2 * p),
    )
    return -r.fun


def _restricted(A, beta, known, scale):
    """Moments of the type distribution closest to beta; the known rows hold exactly."""
    free, w = A[~known], scale[~known][:, None]
    upper = sparse.vstack(
        [
            sparse.hstack([sparse.csr_matrix(-free), -sparse.csr_matrix(w)]),
            sparse.hstack([sparse.csr_matrix(free), -sparse.csr_matrix(w)]),
        ]
    ).tocsr()
    equal = sparse.hstack([sparse.csr_matrix(A[known]), sparse.csr_matrix((known.sum(), 1))]).tocsr()
    r = solve(
        np.r_[np.zeros(A.shape[1]), 1.0],
        A_ub=upper,
        b_ub=np.r_[-beta[~known], beta[~known]],
        A_eq=equal,
        b_eq=beta[known],
        bounds=(0, None),
    )
    return A @ r.x[:-1]


def test(A, beta, draws, known, n, alpha=ALPHA):
    """Statistic, critical value and rejection. draws: bootstrap moments (replicates x rows); n: number of players."""
    p, sd = A.shape[0], draws.std(0, ddof=1)
    scale = sd.copy()
    scale[known] = sd[~known].mean()
    scale = np.maximum(scale, 1e-8)
    At = sparse.csr_matrix(A.T)
    statistic = _supremum(At, scale, beta)
    tuning = min(1.0, np.log(max(np.e, np.log(max(np.e, n)))) / np.sqrt(np.log(max(np.e, p))))
    centre = _restricted(A, beta, known, scale)
    boot = np.array([_supremum(At, scale, b - beta + tuning * centre) for b in draws])
    critical = float(np.quantile(boot, 1 - alpha))
    return float(statistic), critical, bool(statistic > critical)


def test_contrast(M, average, m1, m0, draws, n, contrast):
    A, known, tail = two_groups(M, average, contrast)
    return test(A, np.r_[m1, m0, tail], np.hstack([draws, np.tile(tail, (len(draws), 1))]), known, n)


# ---------------------------------------------------------------- Table E5 and the set of accepted contrasts
def fit_group(M, average, m, sd):
    """Smallest slack, in standard deviations, at which the model fits a group's moments, and the implied range of the
    average probability."""
    rows, n = M.shape
    W, one = sparse.csr_matrix(M / sd[:, None]), sparse.csr_matrix(np.ones((rows, 1)))
    upper = sparse.vstack([sparse.hstack([W, -one]), sparse.hstack([-W, -one])]).tocsr()
    r = solve(
        np.r_[np.zeros(n), 1.0],
        A_ub=upper,
        b_ub=np.r_[m / sd, -m / sd],
        A_eq=sparse.hstack([sparse.csr_matrix(np.ones((1, n))), sparse.csr_matrix((1, 1))]),
        b_eq=[1.0],
        bounds=(0, None),
    )
    slack = float(r.x[-1])
    t = slack + 1e-9
    box = {
        "A_ub": sparse.vstack([sparse.csr_matrix(M), sparse.csr_matrix(-M)]).tocsr(),
        "b_ub": np.r_[m + t * sd, -(m - t * sd)],
        "A_eq": sparse.csr_matrix(np.ones((1, n))),
        "b_eq": [1.0],
        "bounds": (0, None),
    }
    return slack, (solve(average, **box).fun, -solve(-average, **box).fun)


def invert(m1, m0, draws, n, delta, kappa, only=None):
    """Slack of both groups and the contrasts that the test accepts. only: test a single contrast.

    The contrasts tried are -1 and 1, a grid of width .05 on [-.5, .5], the middle of the range implied by the best fit, and,
    if nothing is accepted, a grid of width .005 around that range. Ends of an accepted set are found by bisection."""
    D = 4
    M, average = pair_types(GRID, D, delta, kappa)
    width = float(average.max() - average.min())
    sd, k = np.maximum(draws.std(0, ddof=1), 1e-6), len(m1)
    slack1, range1 = fit_group(M, average, m1, sd[:k])
    slack0, range0 = fit_group(M, average, m0, sd[k:])
    implied = (range1[0] - range0[1], range1[1] - range0[0])
    tests = {}

    def accept(x):
        x = float(np.round(x, 6))
        if x not in tests:
            if abs(x) > width + 1e-12:
                tests[x] = {"statistic": None, "critical_value": None, "rejected": True, "outside_the_grid": True}
            else:
                s, c, r = test_contrast(M, average, m1, m0, draws, n, x)
                tests[x] = {"statistic": s, "critical_value": c, "rejected": r}
            print(f"contrast {x:+.4f}: {'rejected' if tests[x]['rejected'] else 'accepted'}", flush=True)
        return not tests[x]["rejected"]

    out = {
        "delta": delta,
        "kappa": kappa,
        "slack": [slack1, slack0],
        "range_of_best_fit": implied,
        "largest_contrast": width,
    }
    if only is not None:
        accept(only)
    else:
        middle = float(np.round(np.mean(implied), 6))
        tried = sorted({-1.0, 1.0, middle, *SCAN.tolist()})
        accepted = [x for x in tried if accept(x)]
        if not accepted:
            fine = np.round(np.arange(implied[0] - 0.1, implied[1] + 0.1 + 1e-9, 0.005), 6).tolist()
            tried = sorted({*tried, *fine})
            accepted = [x for x in fine if accept(x)]
        out["accepted_interval"] = None
        if accepted:

            def edge(inside, outside):
                while abs(inside - outside) > TOLERANCE:
                    mid = float(np.round((inside + outside) / 2, 6))
                    inside, outside = (mid, outside) if accept(mid) else (inside, mid)
                return inside

            lo, hi = min(accepted), max(accepted)
            out["accepted_interval"] = [
                edge(lo, max((x for x in tried if x < lo), default=lo)),
                edge(hi, min((x for x in tried if x > hi), default=hi)),
            ]
    out["tests"] = {f"{x:+.6f}": v for x, v in sorted(tests.items())}
    return out
