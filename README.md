# When do basketball coaches bench players in foul trouble?

Data, code and results for the article by Tianyu Guan and Yang Zhou.

The article asks how often a coach replaces a player at the stoppage for a foul and at the opportunities that follow. It uses 3,690 National Basketball Association games from 2022–23 to 2024–25, and two competitions with a five-foul limit: 8,708 women's college games and 2,485 EuroLeague games.

```
data/       one record per player and substitution opportunity, with fouls and period starts (data/README.md)
code/       analysis scripts, in Python
results/    output of every script; results/tables.txt holds all tables of results
```

## Quick start

Python 3.11 or later. The versions we used are in `requirements.txt`.

```
pip install -r requirements.txt
cd code
python tables.py C7            # print a table from the supplied results
python main_analysis.py        # repeat the main analysis; writes ../out/main_analysis.json
python tables.py 2             # Table 2, now from the new run
```

A script writes to `out/` and never changes `results/`. `tables.py` and `figure1.py` read a result from `out/` if it is there and from `results/` if not. `sh reproduce.sh` runs all scripts except the long simulations in about 20 minutes, then compares `out/` with `results/`.

## Where each result comes from

| Script | Results | Time |
|---|---|---|
| `main_analysis.py` | Tables 2, B1, C1–C4, C6–C10; Figure 1 (`figure1.py`) | 1 min |
| `further_checks.py` | Tables C5, C11–C15; clustering by player and team | 1 min |
| `fifth_foul.py` | Table C16 | 1 min |
| `five_foul.py` | Tables 3, A3, F2, F3 | 1 min |
| `fixed_time.py` | Table D1; numbers of landmarks | 1 min |
| `all_opportunities.py` | Tables D2–D5 | 10 min, 4 GB |
| `conditional_logit.py` | comparison of team-mates at one stoppage (D.4, D.5) | 1 min |
| `team_slopes.py` | responses that differ between teams (E.2) | 2 min |
| `transfer.py` | Table F1 | 2 min, 5 GB |
| `selection.py`, `selection.py simulate` | Tables E7–E10; check of the estimator (E.6) | 1 min each |
| `repeated_sequences.py` | Table E4 | 1 min |
| `repeated_sequences.py pairs …` | Table E5, one setting at a time | hours |
| `pair_model_simulation.py` | Table E6 | days |
| `diagnostics_simulation.py` | Tables E1, E2 | 1.5 h |
| `all_opportunities_simulation.py` | Table E3 and Supplement E.2 | 15 h |
| `descriptives.py` | intervals between opportunities, types of stoppage | seconds |
| `reconstruct_nba.py`, `reconstruct_college.py`, `reconstruct_euroleague.py` | the records in `data/` from the public feeds; Tables A1, A2 | 1–8 min a season |

Times are for one core of a small machine. The three simulation scripts keep one line per replicate in a `.jsonl` file. The supplied files hold every replicate, `summary` recomputes the results from them, and `run` adds or repeats replicates. The opening lines of each script give its arguments.

The analyses were run from a fresh copy of this repository with the packages in `requirements.txt`, and every result was identical to the supplied file. The simulations behind Tables E1 and E2 were repeated in full. For Tables E3, E5 and E6 and the rest of Supplement E.2, which take longest, a sample of the replicates was repeated. `fifth_foul.py` was added in version 1.1.0. It was run once, and its estimates agree with a second calculation written separately.

`sequences.py`, `estimate.py`, `grouped_time_model.py`, `pair_model.py` and `paths.py` are used by the others. `sequences.py` finds the landmarks and follows them, and `estimate.py` standardises the hazards and forms the summaries and intervals: a reader who wants the method in code should start there.

`results/data_checks.json` holds checks of the source data that these scripts do not repeat.

## Rebuilding the records

The raw play-by-play files are public but not ours to redistribute. `download_raw.py` fetches them. `data/README.md` lists the sources and describes the box-score file that the NBA script needs. `compare_records.py` compares a reconstruction with the supplied records. From the files we downloaded in October 2026 every record is identical. The provider has since changed the college files, so a new download will not reproduce those records exactly.

## Use

Code: MIT License. Data and results: CC BY 4.0. See `LICENSE`. To cite this repository, see `CITATION.cff`.
