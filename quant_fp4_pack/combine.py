"""Combine complete sweep CSVs using their first variant as the paired baseline."""

import csv
import sys
from pathlib import Path

from summarize import summarize


def main():
    writer = None
    for path in sorted(Path("sweeps").glob("*.csv")):
        for row in summarize(path):
            assert row["passes"] == 2 and row["rounds"] == 7
            if not writer:
                writer = csv.DictWriter(
                    sys.stdout, fieldnames=["experiment", *row], lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow({"experiment": path.stem, **row})


if __name__ == "__main__":
    main()
