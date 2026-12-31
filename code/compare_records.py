"""Compare reconstructed records in OUT with the supplied data, row by row.

  python compare_records.py nba/2022-23 euroleague/2011-12 ...

Player identifiers count as equal if they correspond one to one, because the college data hold codes in place of names.
"""

import sys

import numpy as np
import pandas as pd

from paths import DATA, OUT


def difference(a, b):
    if len(a) != len(b):
        return f"{len(a)} rows, {len(b)} supplied"
    wrong = []
    for c in b.columns:
        x, y = a[c], b[c]
        if c == "player_id" and x.dtype != np.int64:
            pairs = pd.DataFrame({"x": x.to_numpy(), "y": y.to_numpy()}).drop_duplicates()
            same = pairs.x.is_unique and pairs.y.is_unique
        elif pd.api.types.is_numeric_dtype(y):
            same = np.allclose(x.astype(float), y.astype(float), rtol=0, atol=1e-9)
        else:
            same = (x.astype(str).to_numpy() == y.astype(str).to_numpy()).all()
        if not same:
            wrong.append(c)
    return "different: " + ", ".join(wrong) if wrong else "identical"


for season in sys.argv[1:] or [__doc__]:
    if season == __doc__:
        sys.exit(__doc__)
    for table in ("opportunities", "period_starts", "fouls"):
        a, b = (pd.read_parquet(folder / season / f"{table}.parquet") for folder in (OUT, DATA))
        print(f"{season} {table}: {len(b)} rows, {difference(a, b)}", flush=True)
