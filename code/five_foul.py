"""Third fouls against first or second fouls in the five-foul competitions (Tables 3, F2, F3; Supplement F.2 and A.4).

Writes five_foul.json: for each block and period class the main analysis, the version that averages over cells still
holding a sequence, and the sensitivity analyses of Supplement F.2; and simple descriptions of each season's records."""

import numpy as np

import estimate as E
import sequences as Q
from paths import save

SEEDS = {"College 2020-21": 20261221, "College 2023-24": 20261222, "EuroLeague A": 20261223, "EuroLeague B": 20261224}
TEAM_SEED = 20261225
CLOCK = 1.2  # ten-minute quarters: clock cut points of 300 and 100 seconds
FOULS = {"threshold": 3, "comparison": (1, 2), "clock_scale": CLOCK}


def g4(L, status, pc, seed, labels=None, **change):
    """G4 with its interval after one change to the analysis."""
    s = E.Comparison(L, status, pc, **{**FOULS, **change})
    reps = [s.estimate(w) for w in E.cluster_weights(L.game_id if labels is None else labels, seed)]
    x = np.array([np.nan if r is None else r["difference"]["G4"] for r in reps])
    return {
        "estimate": s.estimate()["difference"]["G4"],
        "interval": np.nanquantile(x, [0.025, 0.975]),
        "undefined": np.isnan(x).sum(),
        "level_of_merging": s.level,
    }


def analyse(block):
    d, starts, fouls = Q.load_block(block)
    every, _ = Q.find_landmarks(d, starts, fouls, limit=5)
    every = every[every.fouls.isin([1, 2, 3]) & every.period_class.isin([2, 3])].reset_index(drop=True)
    complete = d.five_on_court.to_numpy() if "five_on_court" in d else np.ones(len(d), int)
    every = every.merge(
        fouls.rename(columns={"fouls_after": "fouls"})[["game_id", "player_id", "fouls", "on_court"]],
        on=["game_id", "player_id", "fouls"],
        how="left",
        validate="m:1",
    )
    L = every[complete[every.row] == 1].reset_index(drop=True)
    f = Q.follow(d, L, complete=complete)
    status = f["status"]["main"]
    seed = SEEDS[block]
    out = {
        "landmarks_without_five_on_court": len(every) - len(L),
        "sequences_stopped_at_such_a_record": int((f["reason"]["main"] == "record").sum()),
    }
    for p, pc in Q.PERIODS.items():
        sample = E.Comparison(L, status, pc, **FOULS)
        full = lambda w=None: (
            None
            if (r := sample.estimate(w)) is None
            else E.flat(
                {
                    **r,
                    "horizon": E.horizons(r),
                    "drift": {g: {"log_ratio": E.log_ratios(r[g]["hazard"])} for g in E.GROUPS},
                }
            )
        )
        same = lambda w=None: None if (r := sample.estimate(w, renormalise=True)) is None else E.flat(r)
        reps, again = [], []
        for w in E.cluster_weights(L.game_id, seed):
            reps.append(full(w))
            again.append(same(w))
        point = full()
        interval, undefined = E.percentile(reps)
        drift = {g: [np.full(3, np.nan) if r is None else r[f"drift.{g}.log_ratio"] for r in reps] for g in E.GROUPS}
        o = out[p] = {
            "sequences": sample.size(),
            "level_of_merging": sample.level,
            "estimate": point,
            "interval": interval,
            "undefined": undefined,
            "drift_bound": E.lower_bound_on_drift(drift, {g: point[f"drift.{g}.log_ratio"] for g in E.GROUPS}),
        }
        r_interval, r_undefined = E.percentile(again)
        o["empty_cells_renormalised"] = {"estimate": same(), "interval": r_interval, "undefined": r_undefined}
        two, seen = (L.fouls != 1).to_numpy(), (L.on_court != 0).to_numpy()
        o["sensitivity"] = {
            "through_further_fouls": g4(L, f["status"]["through_further_fouls"], pc, seed),
            "second_fouls_only": g4(L[two].reset_index(drop=True), status[two], pc, seed, comparison=(2,)),
            "without_fouls_off_court": g4(L[seen].reset_index(drop=True), status[seen], pc, seed),
            "nba_clock_cut_points": g4(L, status, pc, seed, clock_scale=1.0),
            "resampling_team_seasons": g4(L, status, pc, TEAM_SEED, labels=L.team_season),
        }
        if (complete == 0).any():
            o["sensitivity"]["with_all_records"] = g4(every, Q.follow(d, every)["status"]["main"], pc, seed)
        if L.season.nunique() > 1:
            o["G4_by_season"] = {
                s: E.Comparison(L, status, pc, only=L.season == s, level=sample.level, **FOULS).estimate()[
                    "difference"
                ]["G4"]
                for s in sorted(L.season.unique())
            }
    return out


def describe(competition, season):
    """Records of one season: games, opportunity times without an independent stoppage, and repeated clock readings."""
    d = Q.read(competition, season, "opportunities")
    d["repeat"] = d.groupby(["game_id", "player_id", "period", "elapsed_sec"], sort=False).cumcount()
    times = d.drop_duplicates(["game_id", "period", "elapsed_sec", "repeat"])  # repeated readings counted separately
    step = d.groupby(["game_id", "player_id", "period"], sort=False).elapsed_sec.diff().dropna()
    x = {
        "games": d.game_id.nunique(),
        "records": len(d),
        "median_seconds_between_a_players_opportunities": step.median(),
        "share_of_consecutive_records_at_one_clock_reading": (step == 0).mean(),
        "share_of_opportunity_times_without_stoppage": 1 - times.strict_stoppage.mean(),
    }
    if "five_on_court" in d:
        x["share_of_records_without_five_on_court"] = 1 - d.five_on_court.mean()
    return x


def main():
    result = {}
    for block in Q.BLOCKS:
        result[block] = analyse(block)
        print(block, "done", flush=True)
    result["seasons"] = {f"{c} {s}": describe(c, s) for c, seasons in Q.BLOCKS.values() for s in seasons}
    save("five_foul.json", E.clean(result))


if __name__ == "__main__":
    main()
