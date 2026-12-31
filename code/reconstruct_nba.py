"""Build the NBA and WNBA records from the play-by-play feed (Supplement A.1 and A.2).

  python reconstruct_nba.py nba 2022-23              writes OUT/nba/2022-23/*.parquet and OUT/reconstruction_nba_2022-23.json
  python reconstruct_nba.py nba 2023-24 technical    takes a technical foul as evidence that the player was on court; writes to
  python reconstruct_nba.py wnba 2024 technical      ..._technical. Supplement F.1 uses these two sets of records.

Needs, under RAW/nba/ or RAW/wnba/ (see data/README.md):
  nbastats_2022.csv          play-by-play feed of the season that starts in 2022 (WNBA: nbastats_2024.csv)
  boxscores_2022-23.csv      game_id, player_id, team (abbreviation), starter (0/1), seconds, fouls; one row per player who played

The feed's row order within a period is kept. The player named first in a substitution leaves. Fouls are processed before
substitutions at the same clock reading, because the feed lists them first. All events of a period with the same clock reading
form one opportunity."""

import sys
from collections import Counter

import numpy as np
import pandas as pd

from paths import DATA, OUT, RAW, save

MADE, MISSED, FREE_THROW, REBOUND, TURNOVER, FOUL, VIOLATION, SUBSTITUTION, TIMEOUT, JUMP, EJECTION, START, REPLAY = (
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    18,
)
STOPPAGE = {FREE_THROW, FOUL, VIOLATION, TIMEOUT, EJECTION, START, REPLAY}
PERSONAL = {
    1,
    2,
    3,
    4,
    6,
    9,
    10,
    14,
    15,
    26,
    28,
    31,
}  # shooting, loose-ball, offensive, clear-path, flagrant, take fouls ...
DOUBLE_PERSONAL = 10
TECHNICAL = {11, 12, 13, 16, 18, 25, 30, 32, 33}  # may be assessed on the bench: no evidence of being on court
ON_COURT_EVIDENCE = {MADE, MISSED, FREE_THROW, REBOUND, TURNOVER, FOUL, JUMP}
LIMIT = 6
QUARTER = {"nba": 720, "wnba": 600}
COLUMNS = (
    [
        "GAME_ID",
        "EVENTNUM",
        "EVENTMSGTYPE",
        "EVENTMSGACTIONTYPE",
        "PERIOD",
        "PCTIMESTRING",
        "HOMEDESCRIPTION",
        "VISITORDESCRIPTION",
        "SCOREMARGIN",
    ]
    + [f"PLAYER{k}_{x}" for k in (1, 2, 3) for x in ("ID", "TEAM_ID")]
    + ["PLAYER1_TEAM_ABBREVIATION", "PLAYER2_TEAM_ABBREVIATION"]
)


class Clock:
    def __init__(self, league):
        self.quarter = QUARTER[league]

    def length(self, period):
        return self.quarter if period <= 4 else 300

    def elapsed(self, period, left):
        return self.quarter * min(period - 1, 4) + 300 * max(period - 5, 0) + self.length(period) - left


def margin_band(m):
    return int(np.searchsorted([-15, -5, 0, 6, 16], m, side="right"))


def stint_band(s):
    return min(int(s // 120), 4)


def period_class(p):
    return min(p, 4) - 1


def lineup(events, teams):
    """Players on court at the start of a period, by first appearance: a player who is active, or leaves, before he enters."""
    seen, five = set(), {t: [] for t in teams}
    for r in events:
        if r.type == SUBSTITUTION:
            pairs = [(r.p1, r.t1 or r.t2)]
            seen_only = r.p2
        elif r.type in ON_COURT_EVIDENCE | {VIOLATION, EJECTION} and not r.technical:
            pairs, seen_only = [(r.p1, r.t1), (r.p2, r.t2)], None
        else:
            continue
        for p, t in pairs:
            if p and p not in seen and (t in five or r.type == SUBSTITUTION):
                seen.add(p)
                if t in five:
                    five[t].append(p)
        if seen_only:
            seen.add(seen_only)
    return five


def game_records(events, teams, starters, home, clock):
    """Opportunities, period starts and fouls of one game, the seconds and fouls of each player, and simple counts."""
    team = {}
    for p, t in ((getattr(r, f"p{k}"), getattr(r, f"t{k}")) for k in (1, 2, 3) for r in events):
        if p and t in teams:
            team.setdefault(p, t)
    by_period = {}
    for r in events:
        by_period.setdefault(r.period, []).append(r)
    started = {p for five in starters.values() for p in five}
    on = {}  # player -> (time he entered, team)
    pf, seconds, out, count = Counter(), Counter(), set(), Counter()
    opportunities, period_starts, fouls = [], [], []
    period, margin, i = 1, 0, 0
    signed = lambda p: margin if team[p] == home else -margin

    def leave(p, t):
        seconds[p] += t - on.pop(p)[0]

    while i < len(events):
        first, j = events[i], i
        while j < len(events) and (events[j].period, events[j].left) == (first.period, first.left):
            j += 1
        group, i, now, opening = events[i:j], j, clock.elapsed(first.period, first.left), first.period > period
        if opening:
            end, before = clock.elapsed(period, 0), dict(on)
            five = lineup(by_period[first.period], teams)
            for t in teams:  # too few appearances: keep players from the previous period
                five[t] = five[t][:5]
                for p, (_, pt) in before.items():
                    if len(five[t]) < 5 and pt == t and p not in five[t]:
                        five[t].append(p)
            for p in before:
                if pf[p] < LIMIT:
                    period_starts.append((p, first.period, pf[p], int(p not in five[team[p]])))
            for p in list(on):
                leave(p, end)
            for t in teams:
                for p in five[t]:
                    on.setdefault(p, (end, t))
            period = first.period
        snapshot, forced, left = {p: v[0] for p, v in on.items()}, set(), []
        entering = {r.p2 for r in group if r.type == SUBSTITUTION}
        kinds = [r.type for r in group]
        if SUBSTITUTION in kinds and FOUL in kinds:
            count["clock times with a foul and a substitution"] += 1
            count["foul listed first"] += kinds.index(FOUL) < kinds.index(SUBSTITUTION)
        for r in group:
            if r.margin is not None:
                margin = r.margin
            if r.type == START and first.period == 1:
                for t in teams:
                    for p in starters[t]:
                        on.setdefault(p, (0.0, t))
            elif r.type == SUBSTITUTION:
                left.append(r.p1)
                if r.p1 in on:
                    leave(r.p1, now)
                on.setdefault(r.p2, (now, team.get(r.p2, r.t2 or r.t1)))
            elif r.type == EJECTION:
                if r.p1 in on:
                    leave(r.p1, now)
                forced.add(r.p1)
            elif r.type == FOUL and r.action in PERSONAL:
                for p, t in [(r.p1, r.t1)] + ([(r.p2, r.t2)] if r.action == DOUBLE_PERSONAL else []):
                    if p and t in teams:
                        pf[p] += 1
                        if p in on:
                            fouls.append((p, first.period, now, pf[p]))
                        if pf[p] >= LIMIT:
                            out.add(p)
                            forced.add(p)
            if (
                r.type in ON_COURT_EVIDENCE
                and not r.technical
                and r.p1
                and r.t1 in teams
                and r.p1 not in on
                and r.p1 not in entering
            ):
                on[r.p1] = (now, r.t1)  # active without a recorded entry
        if opening:
            continue
        strict = bool(STOPPAGE & set(kinds))
        if not strict and SUBSTITUTION not in kinds:
            continue
        for p, since in snapshot.items():
            if p in out or p in forced or p not in team:
                continue
            opportunities.append(
                (
                    p,
                    first.period,
                    int(first.left <= clock.length(first.period) / 2),
                    now,
                    pf[p],
                    signed(p),
                    now - since,
                    int(p in started),
                    int(team[p] == home),
                    int(p in left),
                    int(strict),
                    first.left,
                )
            )
    for p in list(on):
        leave(p, clock.elapsed(period, 0))
    return opportunities, period_starts, fouls, seconds, pf, count


# ---------------------------------------------------------------- season
def read_feed(league, season):
    v = pd.read_csv(RAW / league / f"nbastats_{season[:4]}.csv", usecols=COLUMNS, low_memory=False)
    left = v.PCTIMESTRING.str.split(":", expand=True).astype(float)
    margin = v.SCOREMARGIN.astype("string").str.strip().replace({"TIE": "0", "": pd.NA})
    number = lambda c: v[c].fillna(0).astype(int)
    x = pd.DataFrame(
        {
            "game_id": v.GAME_ID,
            "number": v.EVENTNUM,
            "type": v.EVENTMSGTYPE,
            "action": v.EVENTMSGACTIONTYPE,
            "period": v.PERIOD,
            "left": left[0] * 60 + left[1],
            "margin": pd.to_numeric(margin),
        }
    )
    for k in (1, 2, 3):
        x[f"p{k}"], x[f"t{k}"] = number(f"PLAYER{k}_ID"), number(f"PLAYER{k}_TEAM_ID")
    x["a1"], x["a2"] = v.PLAYER1_TEAM_ABBREVIATION, v.PLAYER2_TEAM_ABBREVIATION
    x["technical"] = (x.type == FOUL) & x.action.isin(TECHNICAL)
    x["missed"] = (
        (v.HOMEDESCRIPTION.fillna("") + " " + v.VISITORDESCRIPTION.fillna("")).str.upper().str.contains("MISS")
    )
    x["margin"] = x.margin.astype(object).where(x.margin.notna(), None)
    return x


def opportunity_types(feed, d):
    """What the feed records at each opportunity time, and the players who could not be replaced (Supplement A.2)."""
    key = ["game_id", "period", "left"]
    kinds = feed.groupby(key).type.agg(set)

    def kind(t):
        for types, name in (
            ({FREE_THROW}, "free throw"),
            ({FOUL}, "foul"),
            ({TIMEOUT}, "timeout"),
            ({VIOLATION, EJECTION, START, REPLAY}, "other stoppage"),
            ({TURNOVER}, "turnover"),
            ({MISSED, REBOUND}, "missed shot or rebound"),
        ):
            if t & types:
                return name
        return "substitution only"

    at = pd.MultiIndex.from_frame(d[["game_id", "period", "clock_sec"]])
    d["opportunity_type"] = kinds.map(kind).reindex(at).to_numpy()
    replay_only = kinds.map(lambda t: REPLAY in t and not t & (STOPPAGE - {REPLAY})).reindex(at).to_numpy(bool)
    # a player whose last free throw was missed with the ball live and nothing later to make it dead at that clock reading
    shots = (
        feed[(feed.type == FREE_THROW) & feed.action.between(10, 15)]
        .sort_values(key + ["number"])
        .groupby(key + ["p1"])
        .tail(1)
    )
    dead = feed[
        feed.type.isin([TURNOVER, FOUL, VIOLATION, TIMEOUT, JUMP, EJECTION, REPLAY])
        | ((feed.type == REBOUND) & (feed.t1 == 0))
    ]
    later = (
        dead.groupby(key).number.max().reindex(pd.MultiIndex.from_frame(shots[key])).fillna(-1).to_numpy()
        > shots.number.to_numpy()
    )
    shooter = set(shots[shots.missed & ~later][key + ["p1"]].itertuples(index=False, name=None))
    live = np.array([k in shooter for k in zip(d.game_id, d.period, d.clock_sec, d.player_id)])
    d["cannot_be_replaced"] = (replay_only | live).astype(int)
    return d


def main(league, season, technical=False):
    feed, clock = read_feed(league, season), Clock(league)
    if technical:
        feed["technical"] = False
    box = pd.read_csv(RAW / league / f"boxscores_{season}.csv")
    games = pd.read_csv(DATA / league / season / "games.csv").set_index("game_id")
    tables, count, played, error = {"opportunities": [], "period_starts": [], "fouls": []}, Counter(), 0.0, {}
    for g, x in feed.groupby("game_id"):
        abbreviation = {a: t for a, t in [*zip(x.a1, x.t1), *zip(x.a2, x.t2)] if isinstance(a, str) and t}
        b = box[box.game_id == g]
        teams = pd.concat([x.t1, x.t2])
        teams = [int(t) for t in teams[teams > 0].value_counts().index[:2]]
        starters = {abbreviation[a]: [int(p) for p in y.player_id[y.starter == 1]] for a, y in b.groupby("team")}
        o, s, f, seconds, pf, c = game_records(
            list(x.itertuples()), teams, starters, abbreviation[games.home[g]], clock
        )
        for name, rows in zip(tables, (o, s, f)):
            tables[name] += [(g, *r) for r in rows]
        count += c
        count["games whose order would change if sorted by event number"] += not x.number.is_monotonic_increasing
        count["fouls that differ from the box score"] += sum(pf[p] != n for p, n in zip(b.player_id, b.fouls))
        error[g] = sum(abs(seconds[p] - n) for p, n in zip(b.player_id, b.seconds))
        played += b.seconds.sum()
    accuracy = {
        "games": len(error),
        "agreement_with_box_score_minutes": 1 - sum(error.values()) / played,
        "total_error_seconds": sum(error.values()),
        "games_with_total_error_over_120_seconds": {str(g): e for g, e in sorted(error.items()) if e > 120},
    }
    d = pd.DataFrame(
        tables["opportunities"],
        columns=[
            "game_id",
            "player_id",
            "period",
            "period_half",
            "elapsed_sec",
            "fouls",
            "margin",
            "stint_sec",
            "starter",
            "home",
            "substituted",
            "strict_stoppage",
            "clock_sec",
        ],
    )
    d.insert(3, "period_class", d.period.map(period_class))
    d.insert(6, "share_of_regulation", d.elapsed_sec / (4 * clock.quarter))
    d.insert(9, "margin_band", d.margin.map(margin_band))
    d.insert(11, "stint_band", d.stint_sec.map(stint_band))
    d = opportunity_types(feed, d)
    out = {
        "opportunities": d,
        "period_starts": pd.DataFrame(
            tables["period_starts"], columns=["game_id", "player_id", "period", "fouls", "left_out"]
        ),
        "fouls": pd.DataFrame(
            tables["fouls"], columns=["game_id", "player_id", "period", "elapsed_sec", "fouls_after"]
        ),
    }
    tag = f"{season}_technical" if technical else season
    folder = OUT / league / tag
    folder.mkdir(parents=True, exist_ok=True)
    for name, x in out.items():
        x.to_parquet(folder / f"{name}.parquet", index=False)
    left = d[d.substituted == 1].opportunity_type.value_counts(normalize=True)
    save(
        f"reconstruction_{league}_{tag}.json",
        {
            **accuracy,
            "overtime_games": int((d.groupby("game_id").period.max() > 4).sum()),
            "opportunity_records": len(d),
            **count,
            "share_of_records_of_players_who_could_not_be_replaced": d.cannot_be_replaced.mean(),
            "substitutions_by_opportunity_type": left.to_dict(),
        },
    )


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2:] == ["technical"]) if len(a) in (2, 3) else sys.exit(__doc__)
