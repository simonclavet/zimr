"""WHICH FIRST RUN THE NIGHT GOES ON FROM (robotgpu_plan.md 4.27 b): the one that begins on his leader's own pose
(`leans_on_leader`), or the one that does not. The rule was written before either had run, so that nobody chooses by
what he hopes for.

    python -I choose_start.py <01_follow's course.csv> <01_leaning's course.csv> <run.zon> ...

THE RECIPES NAMED are written to go on from 01_follow. Where the rule says 01_leaning they are pointed at it: each is
told to lean, and the one that begins on 01_follow's policy begins on 01_leaning's. Where anything is missing or is not
as it should be, nothing is written, and the night goes on from 01_follow. It says what it did, and always ends well."""

import csv
import os
import sys

STICKS = ("gentle", "wild", "course", "turning")
# Led by motion matching the one that leans falls at most so many times as often, and from noise so many.
MOST_WHEN_LED = 0.6
MOST_FROM_NOISE = 1.2
# Fewer falls than this in the one it is held against say nothing.
FEWEST_FALLS = 20

LEANS_NOT = ".leans_on_leader = false,"
LEANS = ".leans_on_leader = true,"
FOLLOWS_POLICY = "night19_first/01_follow/chunk_policy.znet"
LEANINGS_POLICY = "night19_first/01_leaning/chunk_policy.znet"


def falls_a_minute(path, way):
    """The falls a minute of a run's last judgement over STICKS, how many falls that is, and the judgement's round."""
    with open(path, newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["way"] == way and row["stick"] in STICKS]
    last = max(int(row["iteration"]) for row in rows)
    judged = [row for row in rows if int(row["iteration"]) == last]
    missing = set(STICKS) - {row["stick"] for row in judged}
    if missing:
        raise ValueError(f"{path}: no {way} minutes of {', '.join(sorted(missing))} at round {last}")
    falls = sum(int(row["fell"]) for row in judged)
    minutes = sum(float(row["seconds_watched"]) for row in judged) / 60
    return falls / minutes, falls, last


def leaning_is_better(follow_path, leaning_path):
    """The rule: whether the one that leans falls so much less behind his leader, and hardly more on his own."""
    shares = {}
    for way in ("answered", "from_noise"):
        follow, follow_falls, follow_round = falls_a_minute(follow_path, way)
        leaning, leaning_falls, leaning_round = falls_a_minute(leaning_path, way)
        print(f"{way}: 01_follow {follow:.2f} falls a minute ({follow_falls}, round {follow_round}), "
              f"01_leaning {leaning:.2f} ({leaning_falls}, round {leaning_round}): {leaning / follow:.2f} of it")
        if follow_falls < FEWEST_FALLS:
            raise ValueError(f"{way}: 01_follow fell {follow_falls} times, too few to choose by")
        shares[way] = leaning / follow
    return shares["answered"] <= MOST_WHEN_LED and shares["from_noise"] <= MOST_FROM_NOISE


def pointed_at_leaning(paths):
    """The recipes' texts, pointed at 01_leaning; an error where one is not as it was written."""
    texts = {}
    for path in paths:
        with open(path, newline="", encoding="ascii") as file:
            text = file.read()
        if text.count(LEANS_NOT) != 1:
            raise ValueError(f"{path}: not once {LEANS_NOT}")
        texts[path] = text.replace(LEANS_NOT, LEANS).replace(FOLLOWS_POLICY, LEANINGS_POLICY)
    beginners = [path for path, text in texts.items() if LEANINGS_POLICY in text]
    if len(beginners) != 1:
        raise ValueError(f"{len(beginners)} recipes begin on the first run's policy, not one")
    return texts


def main(arguments):
    try:
        follow_path, leaning_path, *recipes = arguments
        leans = leaning_is_better(follow_path, leaning_path)
        print(f"at most {MOST_WHEN_LED} led and {MOST_FROM_NOISE} from noise: "
              f"from {'01_leaning' if leans else '01_follow'}")
        if leans:
            if not os.path.exists(os.path.join(os.path.dirname(leaning_path), "chunk_policy.znet")):
                raise ValueError("01_leaning left no policy")
            for path, text in pointed_at_leaning(recipes).items():
                with open(path, "w", newline="", encoding="ascii") as file:
                    file.write(text)
                print(f"{path} leans")
    except Exception as problem:  # whatever it is, the night goes on
        print(f"nothing is changed, the recipes stand as they are ({type(problem).__name__}: {problem})")


main(sys.argv[1:])
