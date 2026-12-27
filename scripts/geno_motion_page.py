#!/usr/bin/env python3
"""Make one page that plays judged motions side by side, for a phone or a computer.

    geno_trainer ... --judge-course --policy=<a .znet> --course-ways=from_noise \\
        --course-sticks=gentle,strafing,wild --course-characters=8 --course-motions=now.json
    python3 scripts/geno_motion_page.py page.html "How he walks now" \\
        "now=now.json" "before=before.json" "motion matching=now.json:matched"

WHY THIS EXISTS
    Numbers say how often he falls, not how he looks. Simon looks at him on his phone: the page
    holds everything itself, about half a megabyte a stick, and needs no graphics card.

WHAT IT MAKES
    A button for each stick of the first file; behind it one to three figures, all asked the same,
    each the FIRST character judged and not the best one. The first figure named is large on a
    phone, above those he is compared with. The marks on the floor are where a foot stood; the arrow
    is the way he is asked to go; the darker side is his right.

    A figure is a file of `--course-motions`, "his" own body's; ":matched" behind it takes motion
    matching's from the same file. Judge motion matching alone, as in geno_first_second.py, or it is
    seen to jump back beside him every 1.1 s.
"""
import base64
import json
import sys
from pathlib import Path

BODIES = 25
LONGEST_SECONDS = 24
NAMES = {
    "gentle": "Walk", "wild": "Wild stick", "running": "Run", "strafing": "Strafe", "turning": "Turn back",
    "dancing": "Dance", "lying": "Lie down, get up",
}


def first_character(motions, stick):
    """The first character judged behind `stick`; null where nobody was."""
    return next((trial["characters"][0] for trial in motions["trials"] if trial["stick"] == stick), None)


def cut(figure, count):
    """A figure's first `count` moments, as the page reads them: millimetres, the bodies seen from
    under his hips in 16 bits, the hips' place in 32."""
    bodies = base64.b64decode(figure["bodies"])[: count * BODIES * 3 * 2]
    places = base64.b64decode(figure["places"])[: count * 2 * 4]
    return {"b": base64.b64encode(bodies).decode(), "p": base64.b64encode(places).decode()}


def main():
    is_whole = 4 <= len(sys.argv) <= 6 and all("=" in named for named in sys.argv[3:])
    if not is_whole:
        sys.exit(__doc__)
    out_path, title = Path(sys.argv[1]), sys.argv[2]
    names, sources = [], []
    for named in sys.argv[3:]:
        name, path = named.split("=", 1)
        whose = "own"
        if path.endswith(":matched"):
            path, whose = path[: -len(":matched")], "matched"
        names.append(name)
        sources.append((json.loads(Path(path).read_text(encoding="utf-8")), whose))
    shows = []
    for stick in dict.fromkeys(trial["stick"] for trial in sources[0][0]["trials"]):
        characters = [(first_character(motions, stick), whose) for motions, whose in sources]
        if any(character is None for character, _ in characters):
            print(f"left out, not judged in every file: {stick}")
            continue
        second = round(1 / sources[0][0]["seconds_a_moment"])
        lengths = [len(base64.b64decode(character[whose]["places"])) // 8 for character, whose in characters]
        count = min(LONGEST_SECONDS * second, *lengths)
        asked = [
            [wish["from_moment"], *(round(part, 3) for part in wish["velocity"]), wish["action"]]
            for wish in characters[0][0]["asked"]
            if wish["from_moment"] < count
        ]
        shows.append({
            "name": NAMES.get(stick, stick),
            "count": count,
            "across": 2.2 if stick in ("dancing", "lying") else 2.75,
            "asked": asked,
            "figures": [cut(character[whose], count) for character, whose in characters],
        })
    if not shows:
        sys.exit("no stick was judged in every file")
    page = Path(__file__).with_name("geno_motion_page.html").read_text(encoding="utf-8")
    page = page.replace("/*TITLE*/", title.replace("&", "&amp;").replace("<", "&lt;"))
    page = page.replace("/*DATA*/null", json.dumps({"names": names, "shows": shows}, separators=(",", ":")))
    out_path.write_text(page, encoding="utf-8", newline="\n")
    print(f"{out_path}: {len(page) // 1024} KB, {', '.join(show['name'] for show in shows)}")


if __name__ == "__main__":
    main()
