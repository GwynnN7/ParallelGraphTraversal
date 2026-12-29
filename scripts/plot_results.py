#!/usr/bin/env python3
"""Quick starter script to summarize benchmark CSV files produced by `bfs_bench`."""

import csv
import sys
from collections import defaultdict
from statistics import mean


def main() -> None:
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <results.csv>")
        sys.exit(1)

    path = sys.argv[1]
    groups = defaultdict(list)

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (row["graph"], row["algo"], row["omp_threads"], row["omp_schedule"])
            groups[key].append((float(row["elapsed_ms"]), float(row["mteps"])))

    print(f"{'Graph':<24} {'Algo':<20} {'Threads':<8} {'Sched':<9} {'Avg ms':>10} {'Avg MTEPS':>11}")
    print("-" * 88)
    for (graph, algo, threads, sched), vals in sorted(groups.items()):
        avg_ms = mean(v[0] for v in vals)
        avg_mteps = mean(v[1] for v in vals)
        print(f"{graph:<24} {algo:<20} {threads:<8} {sched:<9} {avg_ms:10.3f} {avg_mteps:11.2f}")


if __name__ == "__main__":
    main()
