#!/usr/bin/env python3
"""Lay the course's judgements of several networks side by side, from what the trainer printed.

    geno_trainer --run=<run> --judge-course --policy=<old .znet> ... > old.log
    geno_trainer --run=<run> --judge-course --policy=<new .znet> ... > new.log
    python3 scripts/geno_course_table.py old.log new.log

WHY THIS EXISTS
    `--judge-course` writes no file: each of its minutes is one long printed line. Two networks
    are compared on five numbers out of the middle of that line, behind the same stick.

WHAT IT PRINTS
    A table for each way he is led and each stick, a row a log, motion matching's own numbers
    last, as the target (the first log's: it begins again from each body, so they differ a little):
      a fall every    how many seconds he stays up; "none in N s" where nobody fell
      1st second      of the way asked, how much he makes in the first second after a new wish
      after           and how much from then on
      step            how long his steps are, the middle one
      toes slide      how fast a toe that is down goes over the floor
      no body could   in how many moments he is pushed from outside his feet
    READ THE MOTION FIRST, THE FALLS LAST: a policy that shuffles falls least of all
    (src/notes/robotgpu_plan.md, 4.23).
"""
import re
import sys
from pathlib import Path

# How a line says who leads him (`Reading.write` in src/robot_course.zig), and what the table calls it.
WAYS = {
    "following motion matching behind": "FOLLOWS a motion matching that does not wait for him",
    "led by motion matching, which begins again from him, behind": "HANDED THE WHOLE MOTION",
    "from noise, led by motion matching, which begins again from him, behind": "TOLD WHERE SIX POINTS OF HIM GO",
    "led by the imaginer, which begins again from him, behind": "LED BY THE IMAGINER",
    "alone, asked": "ALONE",
}
COLUMNS = ("a fall every", "1st second", "after", "step", "toes slide", "no body could")
JUDGEMENT = re.compile(
    r"judged at iteration \d+, (.+?): (\d+) of (\d+) never fell in \d+ s, a fall every ([\d.]+) s(.*)"
)
WAY_MADE = re.compile(r"(-?\d+)% of the way asked in the first second and (-?\d+)% after, it (-?\d+)% and (-?\d+)%")
STEPS = re.compile(r"; steps of ([\d.]+) m, motion matching's of ([\d.]+)")
SLIDES = re.compile(r"toes sliding at (\d+) cm/s, its own at (\d+)")
IMPOSSIBLE = re.compile(r"moves as no body could in (\d+)% of the moments, it in (\d+)%")


def judgements(log_path):
    """(way, stick) -> (his row, motion matching's row), of every minute in a trainer's log."""
    found = {}
    for line in Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines():
        judgement = JUDGEMENT.match(line)
        if judgement is None:
            continue
        led, never_fell, characters, seconds_a_fall, rest = judgement.groups()
        way = next((way for way in WAYS if led.startswith(way)), None)
        if way is None:
            sys.exit(f"{log_path}: a way of leading him that this script does not know: {led}")
        made, steps, slides, impossible = (rule.search(rest) for rule in (WAY_MADE, STEPS, SLIDES, IMPOSSIBLE))

        def cells(whose):
            """A row's cells after the falls: his with 0, motion matching's with 1."""
            return [
                f"{made.group(1 + 2 * whose)} %" if made else "-",
                f"{made.group(2 + 2 * whose)} %" if made else "-",
                f"{steps.group(1 + whose)} m" if steps else "-",
                f"{slides.group(1 + whose)} cm/s" if slides else "-",
                f"{impossible.group(1 + whose)} %" if impossible else "-",
            ]

        seconds = f"{float(seconds_a_fall):,.0f} s"
        nobody_fell = never_fell == characters
        falls = f"none in {seconds}" if nobody_fell else seconds
        found[way, led[len(way):].strip()] = ([falls] + cells(0), ["-"] + cells(1))
    return found


def main():
    log_paths = sys.argv[1:]
    if not log_paths:
        sys.exit(__doc__)
    logs = [(Path(path).stem, judgements(path)) for path in log_paths]
    for name, found in logs:
        if not found:
            sys.exit(f"{name}: no judgement of the course in it")
    minutes = dict.fromkeys(minute for _, found in logs for minute in found)
    for way, stick in sorted(minutes, key=lambda minute: list(WAYS).index(minute[0])):
        rows = [(name, found[way, stick][0]) for name, found in logs if (way, stick) in found]
        target = next(found[way, stick][1] for _, found in logs if (way, stick) in found)
        print(f"\n{WAYS[way]}, {stick}")
        for name, cells in [("", COLUMNS), *rows, ("motion matching", target)]:
            print(f"  {name:<24}" + "".join(f"{cell:>17}" for cell in cells))


if __name__ == "__main__":
    main()
