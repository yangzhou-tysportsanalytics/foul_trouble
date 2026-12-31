"""Print every table of results in the article and its supplement from the result files.

  python tables.py              all tables, also written to OUT/tables.txt
  python tables.py C7 F2        the tables named

Each result file is read from OUT if a new run has written it, otherwise from results/. T is the threshold foul (the fourth in the
NBA, the third in five-foul competitions) and C the comparison fouls. Table B1 is computed from the hazards of Table C1.
"""

import math
import sys

import numpy as np

from paths import OUT, load
from sequences import BLOCKS, HORIZON, NBA_SEASONS, PERIODS

NAME = {"Q3": "Q3", "Q4OT": "Q4+OT"}
GROUPS = {"T": "threshold", "C": "comparison"}
SHORT = {
    "College 2020-21": "College 2020-21",
    "College 2023-24": "College 2023-24",
    "EuroLeague A": "EuroLeague A",
    "EuroLeague B": "EuroLeague B",
}


# ---------------------------------------------------------------- format: halves are rounded away from zero
def f(x, digits, k=1.0):
    if x is None:
        return "-"
    n = math.floor(abs(k * x) * 10**digits + 0.5 + 1e-7) / 10**digits
    return f"{'-' if k * x < 0 and n > 0 else ''}{n:,.{digits}f}"


def ci(ends, digits, k=1.0):
    return f"[{f(ends[0], digits, k)}, {f(ends[1], digits, k)}]"


def est(x, ends, digits, k=1.0):
    return f"{f(x, digits, k)} {ci(ends, digits, k)}"


def item(r, key, digits, k=1.0):
    return est(r["estimate"][key], r["interval"][key], digits, k)


def two(a, b, digits=0, k=1.0):
    return f"{f(a, digits, k)} / {f(b, digits, k)}"


def nba(period, rule="main", sample="all_recorded"):
    return [(s, load("main_analysis.json")[s][period][sample][rule]) for s in NBA_SEASONS]


def with_periods(rows):
    return [[NAME[p], *r] for p in PERIODS for r in rows(p)]


# ---------------------------------------------------------------- article
def table_2():
    def rows(p):
        for s, r in nba(p):
            h = [r["estimate"][f"{g}.hazard"][0] for g in GROUPS.values()]
            yield [
                s,
                two(*r["sequences"].values()),
                two(*h, 1, 100),
                *(item(r, f"difference.{q}", 1, 100) for q in ("first", "pooled", "G4")),
            ]

    return (
        "period, season, landmarks T / C, first hazard T / C (%), difference at first, pooled difference, G4 (points)",
        with_periods(rows),
    )


def five(period):
    return [(b, load("five_foul.json")[b][period]) for b in BLOCKS]


def table_3():
    out = []
    for b, r in five("Q3"):
        e = r["estimate"]
        out.append(
            [
                b,
                two(*r["sequences"].values()),
                two(e["threshold.hazard"][0], e["comparison.hazard"][0], 1, 100),
                f(e["difference.first"], 1, 100),
                f(e["difference.pooled"], 1, 100),
                item(r, "difference.G4", 1, 100),
                f(e["comparison.B"], 1, 100),
            ]
        )
    return (
        "block (Q3), landmarks T / C, first hazard T / C (%), difference at first, pooled difference, G4, change in C (points)",
        out,
    )


# ---------------------------------------------------------------- A and B
def table_A1():
    out = []
    for s in NBA_SEASONS:
        r, m = load(f"reconstruction_nba_{s}.json"), load("all_opportunities.json")[s]["original"]
        out.append(
            [
                s,
                f(r["games"], 0),
                f(r["overtime_games"], 0),
                f(r["opportunity_records"], 0),
                f(m["fitted_rows"], 0),
                f(r["agreement_with_box_score_minutes"], 4, 100) + "%",
                str(len(r["games_with_total_error_over_120_seconds"])),
            ]
        )
    return "season, games, overtime games, opportunity records, records fitted, time agreement, games over 120 s", out


def table_A2():
    seasons = ("2020-21", "2023-24")
    check, r = load("data_checks.json")["college_women"], [load(f"reconstruction_college_{s}.json") for s in seasons]
    rows = [
        ["games with both sources", *(f(check[s]["games_with_both_sources"], 0) for s in seasons)],
        ["games retained", *(f(check[s]["games_retained"], 0) for s in seasons)],
        ["regular-season games analysed", *(f(x["games"], 0) for x in r)],
        [
            "player-games within one minute of the box score (%)",
            *(f(check[s]["share_of_player_games_within_one_minute"], 3, 100) for s in seasons),
        ],
        [
            "opportunity times with ten players on court (%)",
            *(f(x["share_of_opportunity_times_with_ten_players"], 4, 100) for x in r),
        ],
        ["records excluded (%)", *(f(x["share_of_records_without_five_on_court"], 3, 100) for x in r)],
    ]
    return "item, 2020-21, 2023-24", rows


def table_A3():
    out = []
    for b in ("EuroLeague A", "EuroLeague B"):
        n = {s: load("five_foul.json")["seasons"][f"euroleague {s}"]["games"] for s in BLOCKS[b][1]}
        out.append([b[-1], ", ".join(f"{s} ({k})" for s, k in n.items()), f(sum(n.values()), 0)])
    return "block, games by season, total", out


def table_B1():
    h = [r["estimate"]["threshold.hazard"][:2] for _, r in nba("Q3")]
    rows = [
        [f"delta = {d:.2f}", *(f(max(0, a - math.exp(d) * b) / (a - b), 0, 100) + "%" for a, b in h)]
        for d in (0.05, 0.10, 0.25, 0.50)
    ]
    rows += [
        ["change in every individual probability without selection: hazard ratio", *(f(b / a, 3) for a, b in h)],
        ["the same as delta", *(f(math.log(a / b), 3) for a, b in h)],
    ]
    return "least share of the first fall due to selection, " + ", ".join(NBA_SEASONS), rows


# ---------------------------------------------------------------- C
def hazards(period, rule):
    x = [r for _, r in nba(period, rule)]
    rows = [
        [
            f"{g}, opportunity {j + 1}",
            *(est(r["estimate"][f"{v}.hazard"][j], r["interval"][f"{v}.hazard"][j], 3) for r in x),
        ]
        for g, v in GROUPS.items()
        for j in range(4)
    ]
    for q, name in (
        ("pooled", "pooled over 1-4"),
        ("B", "pooled minus first"),
        ("V", "implied variance"),
        ("B_from_second", "pooled over 2-5 minus second"),
    ):
        rows += [[f"{g}, {name}", *(item(r, f"{v}.{q}", 3) for r in x)] for g, v in GROUPS.items()]
    for q in ("first", "pooled", "pooled_observed"):
        rows += [
            [f"T {sign} C, {q.replace('_', ' ')}", *(item(r, f"{kind}.{q}", d) for r in x)]
            for kind, sign, d in (("difference", "-", 3), ("ratio", "/", 2))
        ]
    rows += [
        ["G4", *(item(r, "difference.G4", 3) for r in x)],
        ["the same from the second opportunity", *(item(r, "difference.G4_from_second", 3) for r in x)],
    ]
    return "quantity, " + ", ".join(NBA_SEASONS), rows


def table_C5():
    rows = []
    for s in NBA_SEASONS:
        x = load("further_checks.json")[s]["Q3"]["steps_and_censoring"]["estimate"]["steps.contribution"]
        rows.append([s, *(f(v, 2, 100) for v in x), f(sum(x), 2, 100)])
    return "season, step 1 to 2, step 2 to 3, step 3 to 4, G4 (points)", rows


def table_C6():
    def rows(p):
        for s, r in nba(p):
            for g, v in GROUPS.items():
                n, c, empty = r["sequences"][v], r["censored_at"][v], r["estimate"][f"{v}.empty_cell_weight"]
                yield [
                    s,
                    g,
                    *(two(c[j]["foul"] / n, c[j]["end"] / n, 1, 100) for j in "234"),
                    f(empty[3], 1, 100),
                    f(empty[4], 1, 100),
                ]

    return (
        "period, season, group, censored before opportunity 2, 3, 4 by a foul / the end of the period (%), weight of empty cells at 4, 5 (%)",
        with_periods(rows),
    )


def table_C7():
    def rows(p):
        for s in NBA_SEASONS:
            x = load("main_analysis.json")[s][p]
            yield [
                s,
                f(x["all_recorded"]["main"]["estimate"]["difference.G4"], 3),
                item(x["empty_cells_renormalised"], "difference.G4", 3),
                item(x["strict"]["main"], "difference.G4", 3),
            ]

    return "period, season, G4, cells renormalised, strict stoppages", with_periods(rows)


def table_C8():
    first = lambda r, d: est(
        r["estimate"]["drift.comparison.log_ratio"][0], r["interval"]["drift.comparison.log_ratio"][0], d
    )
    rows = []
    for s in NBA_SEASONS:
        x = load("main_analysis.json")[s]["Q3"]
        rows.append(
            [
                s,
                first(x["all_recorded"]["main"], 3),
                first(x["strict"]["main"], 3),
                first(x["all_recorded"]["through_further_fouls"], 2),
            ]
        )
    return (
        "season, log ratio of the second to the first comparison hazard (Q3): main, strict stoppages, through further fouls",
        rows,
    )


def table_C9():
    rows = []
    for s in NBA_SEASONS:
        x = load("main_analysis.json")[s]["Q3"]
        a, b = x["all_recorded"]["main"]["estimate"], x["strict"]["main"]["estimate"]
        rows.append(
            [
                s,
                *(f(a[f"horizon.pooled_to_first_{k}"], 2) for k in (3, 4, 5)),
                f(b["horizon.pooled_to_first_4"], 2),
                f(a["horizon.pairs_pooled_to_first"], 2),
            ]
        )
    return "season, pooled to first difference over 3, 4, 5 opportunities, 4 with strict stoppages, two pairs", rows


def table_C10():
    rows = []
    for p in PERIODS:
        for rule, stop in (("main", "yes"), ("through_further_fouls", "no")):
            for sample, name in (("all_recorded", "all"), ("strict", "strict")):
                rows.append([NAME[p], stop, name])
                for _, r in nba(p, rule, sample):
                    b = r["drift_bound"]
                    where = next(
                        (
                            f" ({g}{j + 1})"
                            for g, v in GROUPS.items()
                            for j, x in enumerate(b["by_group"][v]["lower_limit"])
                            if b["bound"] > 0 and x == b["bound"]
                        ),
                        "",
                    )
                    rows[-1].append(("0" if b["bound"] == 0 else f(b["bound"], 3)) + where)
    return (
        "period, stopped at further fouls, stoppages, lower bound on delta (group and transition), "
        + ", ".join(NBA_SEASONS),
        rows,
    )


def table_C11():
    def rows(p):
        for s, r in nba(p):
            e, c = r["estimate"], load("further_checks.json")[s][p]["steps_and_censoring"]["estimate"]
            yield [
                s,
                f(e["difference.first"], 1, 100),
                f(c["censoring_range.observed_opportunities"], 1, 100),
                f(e["difference.pooled"], 1, 100),
                f"{f(c['censoring_range.lower'], 1, 100)} to {f(c['censoring_range.upper'], 1, 100)}",
            ]

    return (
        "period, season, difference at first, over observed opportunities, pooled, range of G4 without an assumption on censoring (points)",
        with_periods(rows),
    )


def comparisons(entries):
    rows = []
    for label, pick in entries:
        for s in NBA_SEASONS:
            x = pick(load("further_checks.json")[s])
            rows.append(
                [
                    *label,
                    s,
                    two(*x["sequences"].values()) if "sequences" in x else "",
                    *(item(x, q, 1, 100) for q in ("first", "pooled", "G4")),
                ]
            )
    return "period, comparison, season, landmarks T / C, difference at first, pooled difference, G4 (points)", rows


def table_C16():
    rows = []
    for k, label in (("main", "2 or 3"), ("Q4_only", "2 or 3, Q4 only"), ("fourth_fouls", "4"), ("first_fouls", "1")):
        for s in NBA_SEASONS:
            x = load("fifth_foul.json")[s][k]
            e = x["estimate"]
            rows.append(
                [
                    label,
                    s,
                    two(*x["sequences"].values()),
                    *(item(x, q, 1, 100) for q in ("first", "pooled", "G4")),
                    " to ".join(f(e[f"censoring_range.{q}"], 1, 100) for q in ("lower", "upper")),
                    "flagged" if x["flagged"] else "",
                ]
            )
    return (
        "comparison foul, season, landmarks T / C, difference at first, pooled difference, G4, range of G4 (points), flag",
        rows,
    )


# ---------------------------------------------------------------- D
def table_D1():
    rows = []
    for p in PERIODS:
        for s in NBA_SEASONS:
            x = load("fixed_time.json")[s]["120 seconds"][p]
            e = x["estimate"]
            rows.append(
                [
                    s,
                    NAME[p],
                    f(x["fourth_fouls"], 0),
                    *(f(e[k], 1, 100) for k in ("after_fourth_foul", "comparison_raw", "comparison_adjusted")),
                    item(x, "difference_adjusted", 1, 100),
                ]
            )
    return (
        "season, period, fourth fouls, substituted within 120 s: after a fourth foul, comparison, comparison standardised (%), difference (points)",
        rows,
    )


def every_season(pick):
    return [pick(load("all_opportunities.json")[s]) for s in NBA_SEASONS]


def ratio(r, digits=2):
    return est(r["risk_ratio"], r["interval"], digits)


def table_D2():
    names = (
        "1 foul, all",
        "2 fouls, Q1",
        "2 fouls, Q2",
        "3 fouls, Q1-Q2",
        "4 fouls, Q3",
        "4 fouls, Q4OT",
        "5 fouls, all",
    )
    return "fouls, period, " + ", ".join(NBA_SEASONS), [
        [k[0], k.split(", ")[1], *every_season(lambda x: ratio(x["original"]["risk_ratios"][k]))] for k in names
    ]


def table_D3():
    return "criterion, margin in 2022-23, 2024-25", [
        [
            str(k),
            *(
                f(load("all_opportunities.json")[s]["original"]["margins"][f"criterion {k}"], 3)
                for s in ("2022-23", "2024-25")
            ),
        ]
        for k in range(1, 7)
    ]


def table_D4():
    def rows(p):
        for s in NBA_SEASONS:
            x = load("all_opportunities.json")[s]["history_of_four_foul_records"][p].values()
            yield [s, " / ".join(f(v["share"], 1, 100) for v in x), *(ratio(v) for v in x)]

    return (
        "period, season, shares (%): first / continuing / returned, risk ratio at the first decision, continuing, returned",
        with_periods(rows),
    )


def table_D5():
    rows = []
    for k in ("4 fouls, Q3", "4 fouls, Q4OT"):
        for who in ("starters", "non_starters"):
            for base in ("starter_interaction", "flexible_starter_interaction"):
                rows.append(
                    [
                        NAME[k.split(", ")[1]],
                        who.replace("_", "-"),
                        "original" if base[0] == "s" else "flexible",
                        *every_season(lambda x: ratio(x[base]["four_fouls"][who][k])),
                    ]
                )
    return "period, group, baseline, " + ", ".join(NBA_SEASONS), rows


# ---------------------------------------------------------------- E
def table_E1():
    rows = []
    for p in PERIODS:
        for c in (
            "equal and constant",
            "heterogeneous and constant",
            "comparison log increase 0.10",
            "heterogeneous, informative censoring",
        ):
            x = load("diagnostics_simulation.json")["one season"][p][c]
            rows.append(
                [
                    NAME[p],
                    c,
                    *(f(x[k], 3) for k in ("B_above_zero", "V_below_zero", "G4_below_zero")),
                    f(x["mean_G4"], 4),
                ]
            )
    return (
        "period, probabilities, share of intervals: comparison B above 0, comparison V below 0, G4 below 0, mean G4",
        rows,
    )


def table_E2():
    rows = []
    for c in (
        "equal and constant",
        "heterogeneous and constant",
        *(f"third-foul log increase {d}" for d in ("0.10", "0.20", "0.35")),
        "calibrated to observed rises",
    ):
        row = [c]
        for p in PERIODS:
            x = load("diagnostics_simulation.json")["drift bound"][p][c]
            row += [f(x["largest_population_log_ratio"], 2), f(x["above_zero"], 3), f(x["above_0_10"], 3)]
        rows.append(row)
    return "setting, largest log ratio, share of bounds above 0, above .10 in Q3, the same in Q4+OT", rows


def table_E3():
    x = load("all_opportunities_simulation.json")["player_effects"]
    rows = [
        [k, *(f(v[q], 3) for q in ("mean_target", "bias", "coverage"))]
        for part in ("common", "within_120_seconds")
        for k, v in x[part].items()
    ]
    return "quantity, target, bias, coverage", rows


def table_E4():
    rows = []
    for p in PERIODS:
        for k in ("4", "3"):
            x = load("repeated_sequences.json")[p][f"foul {k}"]
            rows.append(
                [
                    NAME[p],
                    k,
                    f(x["sequences"], 0),
                    f(x["player_seasons_with_two"], 0),
                    ", ".join(f(h, 3) for h in x["hazard"]),
                    est(x["log_ratio"][0], x["interval"][0], 2),
                    f(x["lower_limit"][0], 2),
                ]
            )
    return (
        "period, foul, sequences, player-seasons with two or more, hazards, log ratio of the first two, lower limit",
        rows,
    )


def table_E5():
    rows = []
    for p in PERIODS:
        for d in ("0.05", "0.10"):
            rows.append(
                [NAME[p], d, *(f(v, 2) for k in ("0", "log1.5") for v in load(f"pair_model/{p}_{d}_{k}.json")["slack"])]
            )
    return (
        "period, delta, least slack with kappa = 0: fourth foul, comparison, with kappa = log 1.5: fourth foul, comparison",
        rows,
    )


def table_E6():
    rows = [
        [
            k,
            f(x["reference_contrast"], 4),
            f(x["reference_retained"], 2),
            f(x["standard_error"], 3),
            f(x["zero_rejected"], 2),
        ]
        for k, x in load("pair_model_simulation.json").items()
    ]
    return "design, reference contrast, share retained, standard error, share rejecting zero", rows


def selection(p, v, s, rule):
    return load("selection.json")[s][p][v][rule]


def with_intervals(head, r, keys, digits):
    """A row of estimates and a row of 95% intervals; keys may hold None for a value that is not reported."""
    return [
        [*head, *("" if k is None else f(r["estimate"][k], d) for k, d in zip(keys, digits))],
        ["", *[""] * (len(head) - 1), *("" if k is None else ci(r["interval"][k], d) for k, d in zip(keys, digits))],
    ]


def selection_table(rule):
    rows = []
    for p in PERIODS:
        for foul, v in (("4", "threshold"), ("2 or 3", "comparison")):
            for s in (*NBA_SEASONS, "average"):
                r = selection(p, v, s, rule)
                head = (
                    ["", "", ""]
                    if s == "average"
                    else [f(r["counts"]["sequences"], 0), f(r["counts"]["player_seasons"], 0), f(r["estimate"]["q"], 2)]
                )
                share = "share_q" if (p, foul) == ("Q3", "4") else None
                rows += with_intervals(
                    [NAME[p], foul, s, *head], r, ["decline", "statistic_q", share, "change_q"], (3, 3, 2, 3)
                )
    return (
        "period, foul, season, sequences, player-seasons, q, fall in the hazard, lower bound on selection with q, share of the fall, rest of the change",
        rows,
    )


def table_E9():
    rows = []
    for p in PERIODS:
        for foul, v in (("4", "threshold"), ("2 or 3", "comparison")):
            for s in NBA_SEASONS:
                for rule in ("main", "through_further_fouls"):
                    rows += with_intervals(
                        [NAME[p], foul, s, "stop" if rule == "main" else "through"],
                        selection(p, v, s, rule),
                        ["statistic", "share" if (p, foul) == ("Q3", "4") else None, "change"],
                        (3, 2, 3),
                    )
    return (
        "period, foul, season, further fouls, lower bound on selection without q, share of the fall, rest of the change",
        rows,
    )


def table_E10():
    rows = []
    for p in PERIODS:
        for foul, v in (("4", "threshold"), ("2 or 3", "comparison")):
            for s in NBA_SEASONS:
                r = selection(p, v, s, "main")
                n, e = r["counts"], r["estimate"]
                rows.append(
                    [
                        NAME[p],
                        foul,
                        s,
                        *(f(e[k], 3) for k in ("V_cell_uncorrected", "V_cell", "V_pair")),
                        *(f(n[k], 0) for k in ("pairs", "pairs_in_one_cell", "same_game_pairs_excluded")),
                        f(n["median_cell_size"], 1),
                    ]
                )
                rows.append(["", "", "", "", "", ci(r["interval"]["V_pair"], 3), "", "", "", ""])
    return (
        "period, foul, season, variance between cells uncorrected, corrected, between player-seasons, pairs, in one cell, same-game pairs excluded, median cell size",
        rows,
    )


# ---------------------------------------------------------------- F
def table_F1():
    x = load("transfer.json")
    rows = []
    for k in (
        "three fouls, Q3 minus Q4OT",
        "one foul, Q1 minus Q2",
        "control, four fouls in Q3",
        "control, two fouls in Q1",
    ):
        limit = (
            [b["boundary"] for b in x["boundaries"][k].values()] if k in x["boundaries"] else [x["control_limit"]] * 2
        )
        rows.append(
            [
                k,
                *(
                    est(v["estimate"], v["interval"], 3)
                    for v in (x[c]["all_opportunities"][k] for c in ("euroleague", "college_women"))
                ),
                *(f(b, 3) for b in limit),
            ]
        )
    return "log risk ratio, EuroLeague, women's college, boundary, boundary with both states shifted", rows


def table_F2():
    rows = []
    for p in PERIODS:
        for b, r in five(p):
            e = r["estimate"]
            rows.append(
                [
                    NAME[p],
                    b,
                    f(r["sequences"]["threshold"], 0),
                    two(e["threshold.hazard"][0], e["comparison.hazard"][0], 3),
                    f(e["difference.first"], 3),
                    f(e["difference.pooled"], 3),
                    item(r, "difference.G4", 3),
                ]
            )
    return "period, block, third fouls, first hazard T / C, difference at first, pooled difference, G4", rows


def table_F3():
    rows = []
    for p in PERIODS:
        for b, r in five(p):
            e = r["estimate"]
            rows.append(
                [
                    NAME[p],
                    b,
                    f(e["horizon.pooled_to_first_4"], 2),
                    item(r, "threshold.V", 3),
                    item(r, "comparison.B", 3),
                    f(e["horizon.pairs_change"], 3),
                ]
            )
    return "period, block, pooled to first difference, implied variance T, change in C, G over two pairs", rows


TABLES = {
    "2": table_2,
    "3": table_3,
    "A1": table_A1,
    "A2": table_A2,
    "A3": table_A3,
    "B1": table_B1,
    "C1": lambda: hazards("Q3", "main"),
    "C2": lambda: hazards("Q4OT", "main"),
    "C3": lambda: hazards("Q3", "through_further_fouls"),
    "C4": lambda: hazards("Q4OT", "through_further_fouls"),
    "C5": table_C5,
    "C6": table_C6,
    "C7": table_C7,
    "C8": table_C8,
    "C9": table_C9,
    "C10": table_C10,
    "C11": table_C11,
    "C12": lambda: comparisons(
        [((NAME[p], "4 v. 2 or 3"), lambda x, p=p: x[p]["without_large_errors"]) for p in PERIODS]
    ),
    "C13": lambda: comparisons(
        [((NAME[p], k), lambda x, p=p, k=k: x[p]["by_foul_number"][k]) for p in PERIODS for k in ("4 v. 2", "4 v. 3")]
    ),
    "C14": lambda: comparisons(
        [
            ((NAME[p], k.replace("_", "-")), lambda x, p=p, k=k: x[p]["by_starting_status"][k])
            for p in PERIODS
            for k in ("starters", "non_starters", "difference")
        ]
    ),
    "C15": lambda: comparisons(
        [(("", k), lambda x, k=k: x["first_half"][k]) for k in ("second foul, Q1", "third foul, Q2")]
    ),
    "C16": table_C16,
    "D1": table_D1,
    "D2": table_D2,
    "D3": table_D3,
    "D4": table_D4,
    "D5": table_D5,
    "E1": table_E1,
    "E2": table_E2,
    "E3": table_E3,
    "E4": table_E4,
    "E5": table_E5,
    "E6": table_E6,
    "E7": lambda: selection_table("main"),
    "E8": lambda: selection_table("through_further_fouls"),
    "E9": table_E9,
    "E10": table_E10,
    "F1": table_F1,
    "F2": table_F2,
    "F3": table_F3,
}


def text(name):
    columns, rows = TABLES[name]()
    width = np.max([[len(c) for c in r] for r in rows], axis=0)
    return (
        "\n".join(
            [f"Table {name}", f"({columns})", *("  ".join(c.ljust(w) for c, w in zip(r, width)).rstrip() for r in rows)]
        )
        + "\n"
    )


if __name__ == "__main__":
    wanted = sys.argv[1:] or list(TABLES)
    if unknown := set(wanted) - set(TABLES):
        sys.exit(f"no table of results {', '.join(sorted(unknown))}\n{__doc__}")
    whole = "\n".join(text(t) for t in wanted)
    print(whole)
    if not sys.argv[1:]:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "tables.txt").write_text(whole)
