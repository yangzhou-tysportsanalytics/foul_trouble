"""Build the EuroLeague records from the play-by-play feed (Supplement A.4).

  python reconstruct_euroleague.py 2011-12       writes OUT/euroleague/2011-12/*.parquet and OUT/reconstruction_euroleague_2011-12.json

Needs the package rdata and, under RAW/euroleague/, pbp_2011.rds, player_box_2011.rds (the year in which the season starts) and
euroleague_match_results.rds from JaseZiv/euroleagueR_data. The games are the regular-season games of the supplied data.

The feed's row order is kept. Its clock can be a second off around a substitution, so an event of a player who is replaced within
two seconds does not put him on court. A player who is active without a recorded entry replaces the team-mate whose last event is
the oldest. Fouls and substitutions at one clock reading form one opportunity."""

import re
import sys
import warnings
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from paths import DATA, OUT, RAW, save
from reconstruct_nba import margin_band, period_class, stint_band

QUARTER, OVERTIME, LIMIT, WINDOW = 600, 300, 5, 2.0
FOULS = {
    "CM",
    "OF",
    "CMU",
    "CMT",
    "CMD",
    "CMTI",
    "F",
}  # personal, offensive, unsportsmanlike, technical, disqualifying ...
STRICT = FOULS | {"B", "BF", "C", "FTM", "FTA", "TOUT", "TOUT_TV", "CCH", "JB"}
ACTIONS = {
    "2FGM",
    "2FGA",
    "3FGM",
    "3FGA",
    "FTM",
    "FTA",
    "LAYUPMD",
    "LAYUPATT",
    "DUNK",
    "2FGAB",
    "3FGAB",
    "D",
    "O",
    "AS",
    "TO",
    "ST",
    "FV",
    "AG",
    "RV",
    "CM",
    "OF",
    "CMU",
    "CMTI",
    "CMD",
}
OUT_, IN_, BEGIN, END = "OUT", "IN", "BP", ("EP", "EG")


def seconds(clock):
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", str(clock).strip())
    return int(m[1]) * 60 + float(m[2]) if m else np.nan


def length(period):
    return QUARTER if period <= 4 else OVERTIME


def elapsed(period, left):
    return QUARTER * min(period - 1, 4) + OVERTIME * max(period - 5, 0) + length(period) - left


def periods(rows):
    """Period of each row from the game minute. A row at 00:00 carries the next minute and goes back to the period it ends."""
    out = [None] * len(rows)
    for i, r in enumerate(rows):
        if r["type"] != BEGIN and r["type"] not in END and pd.notna(r["minute"]):
            m = int(r["minute"])
            p = (m - 1) // 10 + 1 if m <= 40 else 5 + (m - 41) // 5
            start = 10 * (p - 1) + 1 if p <= 4 else 41 + 5 * (p - 5)
            out[i] = p - (p > 1 and m == start and seconds(r["clock"]) == 0)
    following = None
    for i in range(len(rows) - 1, -1, -1):
        if out[i] is not None:
            following = out[i]
        elif rows[i]["type"] == BEGIN:
            out[i] = following
    previous = 1
    for i, p in enumerate(out):
        out[i] = previous = previous if p is None else p
    return out


def starting_fives(rows, teams):
    """Line-ups at the start of periods 2 onwards, and players known to have started on the bench.

    Substitutions listed before the first event of a period were made in the break. Otherwise a player started if his first
    appearance is an action or a departure; one first seen after his team's first substitution is used only to complete the five.
    """
    fives, bench = {}, defaultdict(set)
    for p in sorted({r["period"] for r in rows if r["period"] >= 2}):
        seen, five, late, changed = set(), {t: [] for t in teams}, {t: [] for t in teams}, set()
        for r in rows:
            k, t, kind = r["player"], r["team"], r["type"]
            if r["period"] != p or not k or t not in five:
                continue
            if r["in_break"]:
                seen.add(k)
                if kind == IN_ and k not in five[t]:
                    five[t].append(k)
                elif kind == OUT_:
                    bench[p].add(k)
                    if k in five[t]:
                        five[t].remove(k)
            elif kind == IN_:
                if k not in seen:
                    bench[p].add(k)
                seen.add(k)
                changed.add(t)
            elif kind == OUT_ or kind in ACTIONS:
                if k not in seen:
                    seen.add(k)
                    (late if t in changed else five)[t].append(k)
                if kind == OUT_:
                    changed.add(t)
        for t in teams:
            five[t] += late[t][: max(0, 5 - len(five[t]))]
        fives[p] = five
    return fives, bench


def game_records(rows, box, home, season):
    teams = [rows[0]["team_a"], rows[0]["team_b"]]
    for r, p in zip(rows, periods(rows)):
        r["period"], r["in_break"] = p, False
    begun = set()
    for r in rows:
        if r["period"] >= 2 and r["type"] != BEGIN and r["period"] not in begun:
            if r["type"] in (IN_, OUT_):
                r["in_break"] = True
            else:
                begun.add(r["period"])
    starters = {t: list(box.player[(box.team == t) & box.starter]) for t in teams}
    started, known = {p for v in starters.values() for p in v}, set(box.player)
    fives, bench = starting_fives(rows, teams)
    changes = defaultdict(list)
    for r in rows:
        if r["type"] in (IN_, OUT_) and r["player"] and not r["in_break"] and not np.isnan(s := seconds(r["clock"])):
            changes[r["player"]].append(elapsed(r["period"], s))
    groups, clock = [], {}
    for r in rows:
        if r["type"] in END or not r["type"] or r["type"] == "<NA>" or r["in_break"]:
            continue
        c, p = r["clock"], r["period"]
        if r["type"] != BEGIN:
            c = clock.get(p, c) if np.isnan(seconds(c)) else c
            clock[p] = c
        if groups and groups[-1][0] == (p, c):
            groups[-1][1].append(r)
        else:
            groups.append(((p, c), [r]))
    marked = any(r["period"] == 1 and r["type"] == BEGIN for r in rows)
    on, last = {}, {}  # player -> (team, time he entered); time of his last event
    pf, technical, unsporting, out = Counter(), Counter(), Counter(), set()
    opportunities, period_starts, fouls, count = [], [], [], Counter()
    period, now, score = 1, 0.0, [0, 0]

    def enter(k, t, at):
        on[k], last[k] = (t, at), at

    for (p, c), group in groups:
        left = seconds(c)
        if np.isnan(left):
            if any(r["type"] != BEGIN for r in group):
                continue
            left = float(length(p))
        now = max(elapsed(p, left), now) if p == period else elapsed(p, left)
        opening = p > period
        if opening:
            end, before = elapsed(period, 0), dict(on)
            period_starts += [(k, p, pf[k]) for k in before if k not in out and pf[k] < LIMIT]
            on.clear()
            for t in teams:
                five = fives.get(p, {}).get(t, [])[:5]
                for k, (kt, _) in before.items():
                    if len(five) < 5 and kt == t and k not in five and k not in out and k not in bench[p]:
                        five.append(k)
                for k in five:
                    if k not in on:
                        enter(k, t, end)
            period = p
        if p == 1 and not on and (not marked or any(r["type"] == BEGIN for r in group)):
            for t in teams:
                for k in starters[t]:
                    enter(k, t, 0.0)
            opening = True
        snapshot, leaving, forced = dict(on), [], set()
        moving = {r["player"] for r in group if r["type"] in (IN_, OUT_)}
        for r in group:
            k, t, kind = r["player"], r["team"], r["type"]
            for i, s in enumerate(("score_a", "score_b")):
                if r[s] is not None:
                    score[i] = r[s]
            if kind == OUT_:
                leaving.append(k)
                on.pop(k, None)
            elif kind == IN_:
                if k not in on:
                    enter(k, t, now)
            elif kind in FOULS and k in known:
                pf[k] += 1
                fouls.append((k, p, now, pf[k], int(k in snapshot)))
                technical[k] += kind == "CMT"
                unsporting[k] += kind == "CMU"
                # two technical fouls disqualify since 2014-15, and one technical with one unsportsmanlike foul since 2017-18
                if (
                    pf[k] >= LIMIT
                    or kind in ("CMD", "F")
                    or unsporting[k] >= 2
                    or (season >= 2014 and technical[k] >= 2)
                    or (season >= 2017 and technical[k] and unsporting[k])
                ):
                    out.add(k)
            if kind in ACTIONS and k and t in teams:
                if (
                    k not in on
                    and k not in moving
                    and k not in out
                    and not any(abs(x - now) <= WINDOW for x in changes[k])
                ):
                    enter(k, t, now)
                    mates = [q for q, (qt, _) in on.items() if qt == t and q != k]
                    if len(mates) >= 5:
                        on.pop(min(mates, key=lambda q: last.get(q, -1.0)))
                if k in on:
                    last[k] = now
        kinds = {r["type"] for r in group}
        strict = bool(kinds & STRICT)
        count["clock times"] += 1
        count["clock times with ten players on court"] += Counter(t for t, _ in on.values()) == {
            teams[0]: 5,
            teams[1]: 5,
        }
        if opening or not (strict or kinds & {IN_, OUT_}):
            continue
        count["opportunity times"] += 1
        count["opportunity times without a stoppage"] += not strict
        lead = score[0] - score[1] if teams[0] == home else score[1] - score[0]
        for k, (t, since) in snapshot.items():
            if k not in out:
                at_home = int(t == (home if home in teams[:1] else teams[1]))
                opportunities.append(
                    (
                        k,
                        t,
                        p,
                        int(left <= length(p) / 2),
                        float(now),
                        pf[k],
                        lead if at_home else -lead,
                        now - since,
                        int(k in started),
                        at_home,
                        int(k in leaving),
                        int(strict),
                        float(left),
                    )
                )
    return opportunities, period_starts, fouls, count


def main(season):
    import rdata

    warnings.filterwarnings("ignore")
    year, folder = int(season[:4]), RAW / "euroleague"
    text = lambda x: x.astype("string").str.strip().fillna("")
    feed, box = (rdata.read_rds(folder / f"{f}_{year}.rds") for f in ("pbp", "player_box"))
    match = rdata.read_rds(folder / "euroleague_match_results.rds")
    match = match[match.season_code == f"E{year}"]
    home = dict(zip(text(match.code), text(match.code_home)))
    number = lambda x: [int(v) if pd.notna(v) else None for v in x]
    x = pd.DataFrame(
        {
            "code": text(feed.code),
            "team_a": text(feed.code_team_a),
            "team_b": text(feed.code_team_b),
            "type": text(feed.playtype),
            "player": text(feed.player_id),
            "team": text(feed.codeteam),
            "clock": text(feed.markertime),
            "minute": feed.minute,
        }
    )
    x["score_a"], x["score_b"] = pd.Series(number(feed.points_a), dtype=object, index=x.index), pd.Series(
        number(feed.points_b), dtype=object, index=x.index
    )
    b = pd.DataFrame(
        {
            "code": text(box.code),
            "player": text(box.player_id),
            "team": text(box.team),
            "starter": box.is_starter.astype(str).isin(["1", "True", "true"]),
        }
    )
    b = dict(iter(b.groupby("code")))
    games = set(pd.read_parquet(DATA / "euroleague" / season / "opportunities.parquet", columns=["game_id"]).game_id)
    tables, count = {"opportunities": [], "period_starts": [], "fouls": []}, Counter()
    for code, g in x.groupby("code", sort=False):
        name = f"E{year}_{code}"
        if name in games:
            *records, n = game_records(g.to_dict("records"), b[code], home[code], year)
            count += n
            for table, rows in zip(tables, records):
                tables[table] += [(name, *r) for r in rows]
    d = pd.DataFrame(
        tables["opportunities"],
        columns=[
            "game_id",
            "player_id",
            "team",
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
    d.insert(4, "period_class", d.period.map(period_class))
    d.insert(7, "share_of_regulation", d.elapsed_sec / 2400)
    d.insert(10, "margin_band", d.margin.map(margin_band))
    d.insert(12, "stint_band", d.stint_sec.map(stint_band))
    out = {
        "opportunities": d,
        "period_starts": pd.DataFrame(tables["period_starts"], columns=["game_id", "player_id", "period", "fouls"]),
        "fouls": pd.DataFrame(
            tables["fouls"], columns=["game_id", "player_id", "period", "elapsed_sec", "fouls_after", "on_court"]
        ),
    }
    folder = OUT / "euroleague" / season
    folder.mkdir(parents=True, exist_ok=True)
    for name, t in out.items():
        t.to_parquet(folder / f"{name}.parquet", index=False)
    save(
        f"reconstruction_euroleague_{season}.json",
        {
            "games": d.game_id.nunique(),
            "opportunity_records": len(d),
            **count,
            "share of clock times with ten players on court": count["clock times with ten players on court"]
            / count["clock times"],
        },
    )


if __name__ == "__main__":
    main(sys.argv[1]) if len(sys.argv) == 2 else sys.exit(__doc__)
