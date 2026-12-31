"""Landmarks and the opportunities that follow them (article Section 2; Supplement A.3 and A.4).

A landmark is a player's first recorded decision at a given foul count. The sequence that starts there holds the
player's next opportunities in the same period, up to HORIZON of them.
"""

import numpy as np
import pandas as pd

from paths import DATA

NBA_SEASONS = ("2022-23", "2023-24", "2024-25")
BLOCKS = {
    "College 2020-21": ("college_women", ("2020-21",)),
    "College 2023-24": ("college_women", ("2023-24",)),
    "EuroLeague A": ("euroleague", ("2011-12", "2012-13", "2015-16", "2016-17", "2018-19")),
    "EuroLeague B": ("euroleague", ("2019-20", "2020-21", "2021-22", "2022-23", "2024-25")),
}
PERIODS = {"Q3": 2, "Q4OT": 3}  # values of period_class
HORIZON = 5  # opportunities followed
SUBSTITUTED, STAYED, NOT_OBSERVED = 1, 0, -1  # status at one opportunity
RULES = ("main", "through_further_fouls")


def read(competition, season, table):
    return pd.read_parquet(DATA / competition / season / f"{table}.parquet")


def load_nba(season):
    """Opportunities, period starts and fouls of one NBA season."""
    d, starts, fouls = (read("nba", season, t) for t in ("opportunities", "period_starts", "fouls"))
    games = pd.read_csv(DATA / "nba" / season / "games.csv").set_index("game_id")
    team = np.where(d.home == 1, games.home.reindex(d.game_id), games.away.reindex(d.game_id))
    d["season"] = season
    d["team_season"] = team.astype(object) + "|" + season
    return d, starts, fouls


def load_block(block):
    """The same tables for one block of five-foul seasons."""
    competition, seasons = BLOCKS[block]
    parts = {t: [] for t in ("opportunities", "period_starts", "fouls")}
    for season in seasons:
        for t in parts:
            parts[t].append(read(competition, season, t).assign(season=season))
    d, starts, fouls = (pd.concat(v, ignore_index=True) for v in parts.values())
    d["team_season"] = d.season + "|" + d.team
    return d, starts, fouls


def record_stream(d, starts):
    """Decisions at opportunities (row >= 0) and period starts (row = -1) of each player in time order."""
    a = pd.DataFrame(
        {
            "game_id": starts.game_id,
            "player_id": starts.player_id,
            "period": starts.period,
            "kind": 0,
            "seq": np.arange(len(starts)),
            "fouls": starts.fouls,
            "row": -1,
        }
    )
    b = pd.DataFrame(
        {
            "game_id": d.game_id,
            "player_id": d.player_id,
            "period": d.period,
            "kind": 1,
            "seq": np.arange(len(d)),
            "fouls": d.fouls,
            "row": np.arange(len(d)),
        }
    )
    s = pd.concat([a, b], ignore_index=True)
    return s.sort_values(["game_id", "player_id", "period", "kind", "seq"], kind="mergesort").reset_index(drop=True)


def find_landmarks(d, starts, fouls, limit=6):
    """One row per landmark at 1 to limit - 1 fouls. A first decision at a period start gives no landmark.

    Returns the landmarks and the number excluded at a period start, by foul count. disqualified_after is the time in
    seconds until the player reaches the foul limit (infinite if he does not)."""
    s = record_stream(d, starts)
    s = s[(s.fouls >= 1) & (s.fouls < limit)].drop_duplicates(["game_id", "player_id", "fouls"])
    excluded = s[s.kind == 0].fouls.value_counts()
    s = s[s.kind == 1]
    r = d.iloc[s.row.to_numpy()]
    L = pd.DataFrame(
        {
            "game_id": s.game_id.to_numpy(),
            "player_id": s.player_id.to_numpy(),
            "fouls": s.fouls.to_numpy(int),
            "row": s.row.to_numpy(),
        }
    )
    for c in (
        "period",
        "period_class",
        "elapsed_sec",
        "clock_sec",
        "margin_band",
        "starter",
        "home",
        "season",
        "team_season",
    ):
        L[c] = r[c].to_numpy()
    out = fouls[fouls.fouls_after == limit].groupby(["game_id", "player_id"]).elapsed_sec.min()
    t = out.reindex(pd.MultiIndex.from_frame(L[["game_id", "player_id"]])).to_numpy(float) - L.elapsed_sec.to_numpy(
        float
    )
    L["disqualified_after"] = np.where(t > 1e-9, t, np.inf)
    return L, {f: int(excluded.get(f, 0)) for f in range(1, limit)}


def rows_by_player_period(d):
    """(game, player, period) -> positions of the player's opportunities, in time order."""
    return d.groupby(["game_id", "player_id", "period"], sort=False).indices


def follow(d, L, keep=None, complete=None):
    """Status of each landmark's sequence at opportunities 1 to HORIZON under two follow-up rules.

    main                   observation stops before the first opportunity at which the foul count has changed
    through_further_fouls  further fouls are ignored
    Under both rules a substitution or the end of the period ends the sequence.
    keep      0/1 per row of d. Later opportunities with 0 are skipped, and observation stops if the player leaves at one.
    complete  0/1 per row of d. Observation stops before an opportunity with 0 (records without five players on court).

    Returns a dict: status[rule] (landmarks x HORIZON), reason[rule] (why observation stopped: 'foul', 'end', 'record',
    'substitution' or ''), time (elapsed seconds), further_foul (number of the first opportunity after a further foul).
    """
    index = rows_by_player_period(d)
    fouls, y, t = d.fouls.to_numpy(), d.substituted.to_numpy(), d.elapsed_sec.to_numpy(float)
    n = len(L)
    status = {k: np.full((n, HORIZON), NOT_OBSERVED, np.int8) for k in RULES}
    reason = {k: np.full(n, "", dtype=object) for k in RULES}
    time = np.full((n, HORIZON), np.nan)
    further = np.zeros(n, int)
    for k, (g, p, q, r0, f) in enumerate(zip(L.game_id, L.player_id, L.period, L.row, L.fouls)):
        rows = index[(g, p, q)]
        rows = rows[np.searchsorted(rows, r0) :]
        if keep is not None:
            later = rows[1:]
            left = np.flatnonzero((keep[later] == 0) & (y[later] == 1))
            if len(left):
                later = later[: left[0]]
            rows = np.r_[rows[:1], later[keep[later] == 1]]
        rows = rows[:HORIZON]
        for rule in RULES:
            why = "end" if len(rows) < HORIZON else ""
            for j, r in enumerate(rows):
                time[k, j] = t[r]
                if fouls[r] != f and rule == "through_further_fouls" and further[k] == 0:
                    further[k] = j + 1
                if fouls[r] != f and rule == "main":
                    why = "foul"
                    break
                if complete is not None and complete[r] == 0:
                    why = "record"
                    break
                status[rule][k, j] = SUBSTITUTED if y[r] == 1 else STAYED
                if y[r] == 1:
                    why = "substitution"
                    break
            reason[rule][k] = why
    return {"status": status, "reason": reason, "time": time, "further_foul": further}
