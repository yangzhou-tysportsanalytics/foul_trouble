"""Download the public play-by-play files listed in data/raw_sources.csv to RAW and compare them with the copies we used.

  python download_raw.py                 all folders (nba, wnba, euroleague, ncaa_wbb; about 170 MB)
  python download_raw.py nba euroleague  the folders named

A file that differs from our copy is kept and reported. The college files have changed since October 2026. The NBA and WNBA box
scores come from Basketball Reference and are not downloaded here; data/README.md describes the file that is needed."""

import hashlib
import sys
import tarfile
import urllib.request

import pandas as pd

from paths import DATA, RAW


def main(folders):
    files = pd.read_csv(DATA / "raw_sources.csv")
    for x in files[files.folder.isin(folders or files.folder)].itertuples():
        path = RAW / x.folder / x.file
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            try:
                urllib.request.urlretrieve(x.url, path)
            except OSError as error:
                print(f"{x.file}: {error}")
                continue
        same = hashlib.sha256(path.read_bytes()).hexdigest() == x.sha256
        print(f"{x.folder}/{x.file}: {'identical to our copy' if same else 'DIFFERENT from our copy'}", flush=True)
        if path.name.endswith(".tar.xz"):  # one csv file
            with tarfile.open(path) as archive:
                inside = next(m for m in archive.getmembers() if m.isfile())
                (path.parent / path.name.replace("wnba_", "").replace(".tar.xz", ".csv")).write_bytes(
                    archive.extractfile(inside).read()
                )


if __name__ == "__main__":
    main(sys.argv[1:])
