"""Summarize a KartSim training run from runs/<name>/progress.csv.

Usage:
  python report.py runs/r01/progress.csv
  python report.py --run r01

All times are web-simulator results, not real-client results (see webclone/README).
The report is intentionally read-only: it never touches the model, the checkpoint or the CSV.
"""
import argparse
import csv
import statistics
from collections import Counter
from pathlib import Path


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def summarize(path):
    rows = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
    if not rows:
        print("no rows")
        return
    evaluations = [row for row in rows if (row.get("race_outcome") or "").strip()]
    rounds = len(rows)
    decisions = max((number(row.get("decisions")) or 0 for row in rows), default=0)
    best_values = [number(row.get("best_s")) for row in rows]
    best_values = [value for value in best_values if value is not None and value > 0]
    best = best_values[-1] if best_values else 0
    print(f"run: {path}")
    print(f"web-simulator results only; rounds={rounds} decisions={decisions:.0f} "
          f"best_race={best:.2f} s" if best else
          f"web-simulator results only; rounds={rounds} decisions={decisions:.0f} no finished race yet")
    if not evaluations:
        print("no timed evaluations in this CSV (increase --eval-every or run a race)")
        return
    outcomes = Counter((row.get("race_outcome") or "").strip() for row in evaluations)
    finished = [number(row.get("race_s")) for row in evaluations
                if (row.get("race_outcome") or "").strip() == "finished"]
    finished = [value for value in finished if value is not None and value > 0]
    collisions = [number(row.get("race_collisions")) for row in evaluations]
    collisions = [value for value in collisions if value is not None]
    stuck = [(number(row.get("race_m")), (row.get("race_outcome") or "").strip()) for row in evaluations
             if (row.get("race_outcome") or "").strip() not in ("finished", "")]
    stuck = [(metres, outcome) for metres, outcome in stuck if metres is not None]
    print(f"timed evaluations={len(evaluations)} completion={len(finished) / len(evaluations):.0%} "
          f"outcomes={dict(outcomes)}")
    if finished:
        print(f"race time: best={min(finished):.2f} s median={statistics.median(finished):.2f} s")
    if collisions:
        print(f"collisions per timed race: mean={statistics.mean(collisions):.1f} "
              f"median={statistics.median(collisions):.0f} max={max(collisions):.0f}")
    if stuck:
        print("failed/unfinished evaluations (end progress is where the kart stopped, metres):")
        for outcome in sorted({outcome for _, outcome in stuck}):
            metres = sorted(value for value, kind in stuck if kind == outcome)
            print(f"  {outcome}: n={len(metres)} min={metres[0]:.0f} m median={statistics.median(metres):.0f} m "
                  f"max={metres[-1]:.0f} m")
        bins = Counter(int(metres // 250) * 250 for metres, _ in stuck)
        print("  end-progress histogram (250 m bins): " +
              ", ".join(f"{start}-{start + 249}:{count}" for start, count in sorted(bins.items())))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", nargs="?", help="path to runs/<name>/progress.csv")
    parser.add_argument("--run", help="run name under runs/")
    args = parser.parse_args()
    path = Path(args.csv) if args.csv else Path("runs") / args.run / "progress.csv" if args.run else None
    if path is None:
        parser.error("give a progress.csv path or --run NAME")
    if not path.is_file():
        parser.error(f"no such progress.csv: {path}")
    summarize(path)


if __name__ == "__main__":
    main()
