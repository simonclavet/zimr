#!/usr/bin/env python3
"""Read geno_trainer runs' judgements at equal rounds, from their judge.csv.

    python3 scripts/geno_judge_table.py <run folder>/judge.csv [more judge.csv files]

WHY THIS EXISTS
    A judgement writes two kinds of rows a clip: a row of MANY STARTS along the clip (on the
    one-minute task 20 for the dance, 18 the get-up, 11 the walk, 11 the run: 60 in all) and
    the clip's "/whole" row, ONE episode from its first frame. SuperMimic's success - the bar
    a run is held to - is the whole rows': every clip completed, their mean normalised return
    at the bar. But four episodes are a poor instrument for comparing two runs: a clip's
    whole number moves by tenths from one judgement to the next of the same run. Two runs
    are compared on the starts (src/notes/dynaflow_plan.md, the journal, Dec 18: "THE
    INSTRUMENT").

WHAT IT PRINTS, a judgement a line
    the round; each clip's normalised return over its starts - the SuperMimic return over
    5 x the steps available, 5 a perfect step's - then the same over every start; the starts
    that ended in a fall; and, for reference, the mean of the whole rows' normalised returns.
"""
import csv
import sys

# The most a step earns in SuperMimic's return under the lab's default scales
# (`robot_track.SuperMimicScales.maxStepTracking`); a recipe with other scales needs its own.
PERFECT_STEP = 5.0


def judgements(path):
    """iteration -> {clip name -> its row}, a run's judge.csv."""
    rows = {}
    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            rows.setdefault(int(row["iteration"]), {})[row["clip"]] = row
    return rows


def normalised(row):
    available = float(row["super_mimic_available_steps"])
    if available == 0:
        return 0.0
    return float(row["super_mimic_return_sum"]) / (PERFECT_STEP * available)


def main(paths):
    for path in paths:
        print(path)
        rows = judgements(path)
        for iteration in sorted(rows):
            clips = [name for name in rows[iteration] if not name.endswith("/whole")]
            cells = []
            return_sum = 0.0
            available = 0.0
            falls = 0
            starts = 0
            whole = []
            for clip in clips:
                row = rows[iteration][clip]
                cells.append(f"{clip} {normalised(row):.3f}")
                return_sum += float(row["super_mimic_return_sum"])
                available += float(row["super_mimic_available_steps"])
                falls += int(row["failures"])
                starts += int(row["starts"])
                whole_row = rows[iteration].get(clip + "/whole")
                if whole_row is not None:
                    whole.append(normalised(whole_row))
            over_starts = return_sum / (PERFECT_STEP * available) if available > 0 else 0.0
            whole_mean = sum(whole) / len(whole) if whole else 0.0
            line = f"  round {iteration:4d}   " + "  ".join(cells)
            line += f"   | starts {over_starts:.3f}, {falls} of {starts} fell"
            line += f" | whole {whole_mean:.3f}"
            print(line)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
