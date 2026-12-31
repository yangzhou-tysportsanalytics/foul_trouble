"""Compare every result file in OUT with the supplied file in results/.

  python compare_results.py [TOLERANCE]     default 1e-6

Numbers may differ in the last digits between processors and library versions. The exit status is 1 if a file differs.
"""

import json
import sys

from paths import OUT, RESULTS


def values(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from values(v, f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from values(v, f"{path}/{i}")
    else:
        yield path, x


def read(path):
    text = path.read_text()
    return [json.loads(line) for line in text.splitlines()] if path.suffix == ".jsonl" else json.loads(text)


def main(tolerance=1e-6):
    failed = False
    for new in sorted(p for p in OUT.rglob("*.json*") if (RESULTS / p.relative_to(OUT)).exists()):
        name = new.relative_to(OUT)
        a, b = (dict(values(read(p))) for p in (new, RESULTS / name))
        worst, where = 0.0, ""
        for k in set(a) | set(b):
            x, y = a.get(k, "missing"), b.get(k, "missing")
            number = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (x, y))
            gap = abs(x - y) if number else (0.0 if x == y else float("inf"))
            if gap > worst:
                worst, where = gap, k
        failed |= worst > tolerance
        print(
            f"{name}: {len(b)} values, " + ("identical" if worst == 0 else f"largest difference {worst:.1e} at {where}")
        )
    sys.exit(int(failed))


if __name__ == "__main__":
    main(*map(float, sys.argv[1:]))
