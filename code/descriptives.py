"""Description of the NBA records (article Sections 2.1 and 2.2; Supplement A.2 and A.4). Writes descriptives.json."""

import pandas as pd

import sequences as Q
from paths import save


def main():
    out, left = {}, []
    for s in Q.NBA_SEASONS:
        d = Q.load_nba(s)[0]
        times = d.drop_duplicates(["game_id", "period", "elapsed_sec"])
        gap = times.sort_values(["game_id", "elapsed_sec"]).groupby(["game_id", "period"]).elapsed_sec.diff()
        out[s] = {
            "games": d.game_id.nunique(),
            "records": len(d),
            "opportunity_times": len(times),
            "share_of_opportunity_times_without_stoppage": 1 - times.strict_stoppage.mean(),
            "median_seconds_between_opportunities": {
                p: gap[times.period_class == c].median() for p, c in Q.PERIODS.items()
            },
        }
        left.append(d[d.substituted == 1])
    left = pd.concat(left)
    out["substitutions"] = {
        "records": len(left),
        "share_by_opportunity_type": left.opportunity_type.value_counts(normalize=True).to_dict(),
        "share_without_stoppage": 1 - left.strict_stoppage.mean(),
    }
    save("descriptives.json", out)


if __name__ == "__main__":
    main()
