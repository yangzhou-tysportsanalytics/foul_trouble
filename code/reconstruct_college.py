"""Build the women's college records from the play-by-play feed (Supplement A.4).

  python reconstruct_college.py 2020-21      writes OUT/college_women/2020-21/*.parquet and OUT/reconstruction_college_2020-21.json

Needs, under RAW/ncaa_wbb/, the sportsdataverse files ncaa_wbb_pbp_2021.parquet and ncaa_wbb_player_box_2021.parquet (the year in
which the season ends). The games are those of the supplied data: regular-season games that passed the comparison with the box
score. The source has changed since we used it, so new files do not reproduce our records exactly. The source identifies players
by name; the supplied data hold codes in place of the names.

The line-up columns show the players before each event, with a delay. A recorded substitution therefore overrides them until the
columns of that team change. Fouls are processed before substitutions at the same clock reading."""

import re
import sys
from collections import Counter

import numpy as np
import pandas as pd

from paths import DATA, OUT, RAW, save
from reconstruct_nba import margin_band, period_class, stint_band

QUARTER, OVERTIME, LIMIT = 600, 300, 5
STRICT = {
    "Commits Foul",
    "Free Throw",
    "Jumpball (held ball)",
    "Jumpball (lodged ball)",
    "Jumpball (out of bounds)",
    "won Jumpball",
    "lost Jumpball",
}
ENTERS, LEAVES = "Enters Game", "Leaves Game"
SLOTS = [f"{s}_{i}" for s in ("home", "away") for i in range(1, 6)]
COLUMNS = [
    "contest_id",
    "period",
    "game_seconds",
    "event_type",
    "event_team",
    "event_description",
    "player_1",
    "player_1_clean_name",
    "foul_class",
    "foul_tech_class",
    "home",
    "away",
    "home_score",
    "away_score",
    *SLOTS,
    *[f"{s}_clean_name" for s in SLOTS],
]


# ---------------------------------------------------------------- names
def tokens(name):
    """A name as a set of lower-case words, without punctuation."""
    s = "" if name is None else str(name)
    s = re.sub(r"[.,\-]", " ", s.replace("'", "").replace("\u2019", "")).lower()
    return frozenset() if s.strip() == "nan" else frozenset(s.split())


class Players:
    """Finds the player of a team that a name refers to: same words, same words without initials, or same letters."""

    FORMS = (lambda t: t, lambda t: frozenset(x for x in t if len(x) > 1), lambda t: "".join(sorted("".join(t))))

    def __init__(self, keys):
        self.keys = [(k, [f(k[1]) for f in self.FORMS]) for k in keys]
        self.cache = {}

    def find(self, name, team=None):
        t = tokens(name) if not isinstance(name, frozenset) else name
        if not t:
            return None
        if (t, team) not in self.cache:
            hit = None
            for i, form in enumerate(self.FORMS):
                match = [k for k, forms in self.keys if (team is None or k[0] == team) and forms[i] == form(t)]
                if match:
                    hit = match[0] if len(match) == 1 else None
                    break
            self.cache[(t, team)] = hit
        return self.cache[(t, team)]


def foul_subject(text):
    """Name and kind of foul in an event description."""
    s = "" if text is None else str(text).strip()
    if s.endswith(" Commits Foul"):
        return s[: -len(" Commits Foul")], None
    if ", foul" in s:
        name, rest = s.split(", foul", 1)
        kind = next(
            (
                k
                for w, k in (
                    ("adminTechnical", "administrative"),
                    ("administrative", "administrative"),
                    ("benchTechnical", "team"),
                    ("coachTechnical", "team"),
                )
                if w in rest
            ),
            None,
        )
        return name, kind
    return None, None


def charged_player(r, players, teams):
    """The player charged with a foul, or None for administrative, bench and unidentified fouls."""
    name, kind = foul_subject(r.event_description)
    if (
        kind
        or tokens(name) == {"team"}
        or str(r.foul_class) == "adminTechnical"
        or str(r.foul_tech_class) == "administrative"
    ):
        return None
    team = str(r.event_team) if str(r.event_team) in teams else None
    return next((k for x in (r.player_1_clean_name, name, r.player_1) if (k := players.find(x, team))), None)


# ---------------------------------------------------------------- one game
def game_records(g, box, neutral):
    """Opportunities, period starts and fouls of one game, and counts of clock readings and substitutions."""
    rows = list(g.itertuples())
    home, teams = str(rows[0].home), (str(rows[0].home), str(rows[0].away))
    team_of = {s: teams[0] if s.startswith("home") else teams[1] for s in SLOTS}
    slot = lambda r, s: tokens(getattr(r, f"{s}_clean_name")) or tokens(getattr(r, s))
    listed = [(str(t), tokens(c) or tokens(p)) for t, c, p in zip(box.team, box.clean_name, box.player)] + [
        (team_of[s], slot(r, s)) for r in rows for s in SLOTS
    ]
    players = Players(dict.fromkeys(k for k in listed if k[1]))
    lineup = lambda r: [k for s in SLOTS if (k := players.find(slot(r, s), team_of[s]))]
    opportunities, period_starts, fouls, count = [], [], [], Counter()
    pf, technicals, out, since, starters = Counter(), Counter(), set(), {}, set()
    left, entered = {}, {}  # player -> line-up of his team when the substitution was recorded
    on_after, period, score, i = None, None, [0, 0], 0
    while i < len(rows):
        first, j = rows[i], i
        while j < len(rows) and (rows[j].period, rows[j].game_seconds) == (first.period, first.game_seconds):
            j += 1
        group, i, opening = rows[i:j], j, first.period != period
        now, begin = float(first.game_seconds), QUARTER * min(first.period - 1, 4) + OVERTIME * max(first.period - 5, 0)
        five = lineup(first)
        if opening:
            period_starts += [(k, first.period, pf[k]) for k in on_after or [] if pf[k] < LIMIT]
            period = first.period
            starters = set(five) if period == 1 else starters
            since.update({k: float(begin) for k in five})
        shown = {t: frozenset(k for k in five if k[0] == t) for t in teams}
        for d, stale in ((left, lambda k: k not in five), (entered, lambda k: k in five)):
            for k in [k for k, v in d.items() if shown[k[0]] != v or stale(k)]:
                del d[k]
        at_risk = [k for k in [k for k in five if k not in left] + sorted(entered) if k not in out]
        for k in at_risk:
            since.setdefault(k, now)
        stint, forced, leaving = {k: since[k] for k in at_risk}, set(), set()
        kinds = [r.event_type for r in group]
        for r in group:
            if r.event_type == "Commits Foul" and (k := charged_player(r, players, teams)):
                pf[k] += 1
                fouls.append((k, period, now, pf[k], int(k in at_risk)))
                technicals[k] += str(r.foul_class) == "technical"
                text = str(r.event_description).lower()
                if (
                    pf[k] >= LIMIT or "disqualifying" in text or "flagrant2" in text or technicals[k] >= 2
                ) and k not in out:
                    out.add(k)
                    forced.add(k)
        for r in group:
            if r.event_type in (ENTERS, LEAVES):
                team = str(r.event_team) if str(r.event_team) in teams else None
                k = players.find(r.player_1_clean_name, team) or players.find(r.player_1, team)
                if k is None:
                    continue
                if r.event_type == LEAVES:
                    leaving.add(k)
                    left[k] = shown[k[0]]
                    entered.pop(k, None)
                    since.pop(k, None)
                else:
                    left.pop(k, None)
                    entered[k] = shown[k[0]]
                    since[k] = now
        for r in group:
            for s, c in enumerate((r.home_score, r.away_score)):
                if pd.notna(c):
                    score[s] = int(c)
        on_after = [k for k in [k for k in five if k not in left] + sorted(entered) if k not in out]
        strict = bool(STRICT & set(kinds))
        if opening or not (strict or ENTERS in kinds or LEAVES in kinds):
            continue
        size = Counter(k[0] for k in at_risk)
        count["opportunity times"] += 1
        count["opportunity times without a stoppage"] += not strict
        count["opportunity times without ten players"] += any(size[t] != 5 for t in teams)
        clock = begin + (QUARTER if period <= 4 else OVERTIME) - now
        for k in at_risk:
            if k in forced:
                continue
            margin = (score[0] - score[1]) * (1 if k[0] == home else -1)
            opportunities.append(
                (
                    k,
                    period,
                    int(clock <= (QUARTER if period <= 4 else OVERTIME) / 2),
                    now,
                    pf[k],
                    margin,
                    max(0.0, now - stint[k]),
                    int(k in starters),
                    int(k[0] == home and not neutral),
                    int(neutral),
                    int(k in leaving),
                    int(strict),
                    float(clock),
                    int(size[k[0]] == 5),
                )
            )
    return opportunities, period_starts, fouls, count


def main(season):
    year, folder = int(season[:4]) + 1, RAW / "ncaa_wbb"
    known = (
        pd.read_parquet(DATA / "college_women" / season / "opportunities.parquet", columns=["game_id", "neutral"])
        .groupby("game_id")
        .neutral.max()
    )
    box = pd.read_parquet(
        folder / f"ncaa_wbb_player_box_{year}.parquet", columns=["contest_id", "team", "player", "clean_name"]
    )
    box = dict(iter(box.groupby(box.contest_id.astype(str))))
    contests = sorted(g.split("_")[1] for g in known.index)
    kind = type(pd.read_parquet(folder / f"ncaa_wbb_pbp_{year}.parquet", columns=["contest_id"]).contest_id.iloc[0])
    tables, count = {"opportunities": [], "period_starts": [], "fouls": []}, Counter()
    for a in range(0, len(contests), 300):
        feed = pd.read_parquet(
            folder / f"ncaa_wbb_pbp_{year}.parquet",
            columns=COLUMNS,
            filters=[("contest_id", "in", [kind(c) for c in contests[a : a + 300]])],
        )
        for c, g in sorted(((str(c), g) for c, g in feed.groupby("contest_id", sort=False)), key=lambda x: x[0]):
            name = f"W{year}_{c}"
            *records, n = game_records(g, box[c], bool(known[name]))
            count += n
            for table, rows in zip(tables, records):
                tables[table] += [(name, f"{k[0]}|{' '.join(sorted(k[1]))}", *r) for k, *r in rows]
        print(min(a + 300, len(contests)), "of", len(contests), "games", flush=True)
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
            "neutral",
            "substituted",
            "strict_stoppage",
            "clock_sec",
            "five_on_court",
        ],
    )
    d.insert(2, "team", d.player_id.str.split("|").str[0])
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
    folder = OUT / "college_women" / season
    folder.mkdir(parents=True, exist_ok=True)
    for name, x in out.items():
        x.to_parquet(folder / f"{name}.parquet", index=False)
    save(
        f"reconstruction_college_{season}.json",
        {
            "games": len(contests),
            "opportunity_records": len(d),
            **count,
            "share_of_opportunity_times_with_ten_players": 1
            - count["opportunity times without ten players"] / count["opportunity times"],
            "share_of_records_without_five_on_court": 1 - d.five_on_court.mean(),
        },
    )


if __name__ == "__main__":
    main(sys.argv[1]) if len(sys.argv) == 2 else sys.exit(__doc__)
