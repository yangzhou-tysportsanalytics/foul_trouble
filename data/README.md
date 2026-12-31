# Data

One folder per competition and season. All tables are Parquet files; `games.csv` and `games_over_120s_error.csv` are plain text.

| Folder | Seasons | Foul limit |
|---|---|---|
| `nba` | 2022-23, 2023-24, 2024-25 | 6 |
| `college_women` | 2020-21, 2023-24 | 5 |
| `euroleague` | 2011-12, 2012-13, 2015-16, 2016-17, 2018-19, 2019-20, 2020-21, 2021-22, 2022-23, 2024-25 | 5 |

Regular-season games only. The five-foul seasons and games are those whose reconstruction agreed with the box score (Supplement A.4).

## opportunities.parquet

One row for each player on court at each opportunity: a clock reading at which the feed records a stoppage or a substitution. The order of the rows is the order of play.

| Column | Meaning |
|---|---|
| `game_id`, `player_id`, `team` | identifiers of the source; `team` for the five-foul competitions only |
| `period` | 1 to 4, then 5, 6, … for overtime |
| `period_class` | 0, 1, 2 = first to third quarter; 3 = fourth quarter and overtime |
| `period_half` | 0 = first half of the period, 1 = second |
| `clock_sec`, `elapsed_sec` | seconds left in the period; seconds played since the start of the game |
| `share_of_regulation` | `elapsed_sec` divided by the length of four quarters |
| `fouls` | the player's personal fouls, including one committed at this stoppage |
| `margin` | score margin from the side of the player's team after all events at this clock reading |
| `margin_band` | 0: −16 or less, 1: −15 to −6, 2: −5 to −1, 3: 0 to 5, 4: 6 to 15, 5: 16 or more |
| `stint_sec` | seconds since the player came on or the period began, whichever is later |
| `stint_band` | 0: under 2 minutes, 1: 2–4, 2: 4–6, 3: 6–8, 4: 8 or more |
| `starter`, `home` | 1 if the player started the game; 1 if the player's team is at home (0 for both teams on a neutral court) |
| `neutral` | college: 1 for a neutral court |
| `substituted` | 1 if the player left at this opportunity |
| `strict_stoppage` | 1 if the feed records a stoppage other than the substitution itself |
| `opportunity_type` | NBA: what the feed records at this clock reading (free throw, foul, timeout, other stoppage, turnover, missed shot or rebound, substitution only) |
| `cannot_be_replaced` | NBA: 1 at a time with a replay review only, and for a shooter whose last free throw was missed with the ball live |
| `five_on_court` | college: 0 if the reconstruction does not have five players of the team on court |

## period_starts.parquet

The players who were on court at the end of a period, one row for each later period start: `game_id`, `player_id`, `period` (the period that starts) and `fouls`. In the NBA files `left_out` is 1 if the player did not start the period.

## fouls.parquet

Every personal foul of a player on court: `game_id`, `player_id`, `period`, `elapsed_sec` and `fouls_after` (the player's count after the foul). The five-foul files include technical fouls that count towards disqualification and fouls charged to a player who was not on court (`on_court` is 0).

## Other files

* `nba/*/games.csv`, `wnba/2024/games.csv`: home and away team of each game.
* `nba/*/games_over_120s_error.csv`: games in which reconstructed and official playing time differ by more than 120 seconds in total over all players.
* `transfer_reference/`: records of the 2023-24 NBA and the 2024 Women's National Basketball Association, used only for the predictions of Supplement F.1. In these two files a technical foul counts as evidence that the player was on court (`reconstruct_nba.py … technical`). The records in `nba/2023-24` do not make that assumption. The log risk ratios differ by at most .005.
* `raw_sources.csv`: address, size and SHA-256 of the public files from which the records were built, as downloaded in October 2026.

## Player identifiers

The NBA, WNBA and EuroLeague files keep the identifiers of the source. The college source identifies players by name. We replaced each name with a code, `team|W` and five digits in random order; a player has the same code in both seasons if the source gives the same team and name. A few records carry the source's own placeholder, `team|team`.

## Sources

| Records | Source | Folder for `reconstruct_*.py` |
|---|---|---|
| NBA and WNBA play-by-play | [shufinskiy/nba_data](https://github.com/shufinskiy/nba_data), a mirror of the league's feed | `raw/nba`, `raw/wnba` |
| NBA and WNBA box scores | [Basketball Reference](https://www.basketball-reference.com/) | `raw/nba/boxscores_2022-23.csv`, … |
| EuroLeague | [JaseZiv/euroleagueR_data](https://github.com/JaseZiv/euroleagueR_data) | `raw/euroleague` |
| Women's college | [sportsdataverse](https://github.com/sportsdataverse/sportsdataverse-data) | `raw/ncaa_wbb` |

`code/download_raw.py` puts the play-by-play files in these folders. The box scores have to be collected by the reader, one CSV file per season with one row for each player who played: `game_id` and `player_id` as in the league's feed, `team` (the feed's abbreviation), `starter` (1 or 0), `seconds` played and personal `fouls`.
