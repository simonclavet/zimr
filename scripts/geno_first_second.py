#!/usr/bin/env python3
"""Look at the second after a new wish by the tenth: how fast he comes to the new way.

    geno_trainer ... --judge-course --policy=<a .znet> --course-ways=from_noise \\
        --course-sticks=strafing,turning --course-motions=he.json
    geno_trainer ... --judge-course --policy=<the same> --course-ways=answered \\
        --course-strayed=inf --course-apart=inf --course-sticks=strafing,turning --course-motions=target.json
    python3 scripts/geno_first_second.py "he=he.json" "motion matching=target.json:matched"

WHY THIS EXISTS
    The judge says how much of the new way he makes in the first second, and no more: not whether
    he is late, or pushes too little, or whether the target itself waits. This tells them apart
    (src/notes/robotgpu_plan.md, 4.31 i). It is the measure of a target that a body can do.

WHAT IT PRINTS
    For each stick and each speed that was asked often enough, a row a motion: the speed of the hips
    along the new way, in % of the speed asked, at each time after the wish; then the way made in
    the first second, how steeply the speed changed at its steepest, and when 15, 50 and 80 % of the
    change had come - from the speed he had to nine tenths of the speed asked. A wish counts when
    it turns him by 60 degrees or more, or changes his speed by as much.

    A MOTION is a file of `--course-motions`, "his" own body's; ":matched" behind it takes motion
    matching's from the same file. For motion matching use the second command above, where it never
    begins again from him: elsewhere it is set back beside him every 1.1 s, and those jumps would
    count as way lost.
"""
import base64
import json
import math
import struct
import sys

BEFORE = 2  # moments before the wish, for the smoothing
SHOWN = (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 24, 30)  # moments after it
FEWEST_WISHES = 12  # a speed asked for less often than this says nothing


def hips_of(figure):
    """Where his hips are, moment after moment, in metres."""
    raw = base64.b64decode(figure["places"])
    millimetres = struct.unpack(f"<{len(raw) // 4}i", raw)
    return [(x / 1000, y / 1000) for x, y in zip(millimetres[::2], millimetres[1::2])]


def speeds_after_wishes(motions, whose):
    """(stick, speed asked) -> for each wish that sent him another way, his speed along it from
    `BEFORE` moments before it, a share of the speed asked."""
    second = round(1 / motions["seconds_a_moment"])
    found = {}
    for trial in motions["trials"]:
        for character in trial["characters"]:
            places = hips_of(character[whose])
            has_fallen = whose == "own" and character["fell_at"] is not None
            end = character["fell_at"] if has_fallen else len(places)
            asked = character["asked"]
            for before, wish, after in zip(asked, asked[1:], asked[2:] + [None]):
                speed = math.hypot(*wish["velocity"])
                stood_before = math.hypot(*before["velocity"]) < 0.1
                changes_little = math.dist(before["velocity"], wish["velocity"]) < speed
                at = wish["from_moment"]
                until = min(end, after["from_moment"] if after else len(places))
                if speed < 0.1 or stood_before or changes_little or until - at < second + 4:
                    continue
                way = [part / speed for part in wish["velocity"]]
                gone = [
                    [now - then for now, then in zip(places[m], places[m - 1])]
                    for m in range(at - BEFORE, at + second + 3)
                ]
                along = [(x * way[0] + y * way[1]) * second / speed for x, y in gone]
                found.setdefault((trial["stick"], round(speed, 1)), []).append(along)
    return found, second


def main():
    if len(sys.argv) < 2 or not all("=" in named for named in sys.argv[1:]):
        sys.exit(__doc__)
    rows = []
    for named in sys.argv[1:]:
        label, path = named.split("=", 1)
        whose = "own"
        if path.endswith(":matched"):
            path, whose = path[: -len(":matched")], "matched"
        with open(path, encoding="utf-8") as file:
            rows.append((label, *speeds_after_wishes(json.load(file), whose)))
    asked_often = [key for key, wishes in rows[0][1].items() if len(wishes) >= FEWEST_WISHES]
    if not asked_often:
        sys.exit(f"no speed was asked for {FEWEST_WISHES} times in the first file: a stick like strafing or turning")
    for stick, speed in sorted(asked_often):
        print(f"\n{stick}, {speed} m/s: the speed along the new way, in % of that, so many seconds after the wish")
        print(f"  {'':<18}" + "".join(f"{moment / rows[0][2]:5.2f}" for moment in SHOWN))
        for label, found, second in rows:
            wishes = found.get((stick, speed), [])
            if not wishes:
                continue
            mean = [sum(moments) / len(wishes) for moments in zip(*wishes)]
            smooth = [sum(mean[max(0, k - 1):k + 2]) / len(mean[max(0, k - 1):k + 2]) for k in range(len(mean))]
            made = sum(mean[BEFORE + 1:BEFORE + 1 + second]) / second
            steepest = max((smooth[k + 4] - smooth[k]) * speed * second / 4 for k in range(BEFORE, second - 2))
            had = smooth[BEFORE]
            times = []
            for part in (0.15, 0.5, 0.8):
                come = next((k for k in range(BEFORE, len(smooth)) if smooth[k] >= had + part * (0.9 - had)), None)
                times.append("later" if come is None else f"{(come - BEFORE) / second:.2f}")
            print(
                f"  {label:<18}" + "".join(f"{100 * smooth[BEFORE + moment]:5.0f}" for moment in SHOWN)
                + f"   first second {100 * made:.0f} %, steepest {steepest:.1f} m/s2, 15/50/80 % after "
                + f"{'/'.join(times)} s, {len(wishes)} wishes"
            )


if __name__ == "__main__":
    main()
