"""WHO LEADS THE NIGHT'S LAST RUNS BESIDE MOTION MATCHING (robotgpu_plan.md 4.28 l and 4.29 c): the imaginer of the
afternoon, or one that was taught in the night. The rule was written before any of the night's was, so that nobody
chooses by what he hopes for.

    python -I choose_leader.py <the leader's imaginer.znet> <his motions.json> <folder of one of the night's> ...

HOW NEAR AN IMAGINER MOVES TO MOTION MATCHING, as two clouds (the Frechet distance of Cheng et al., "FMP: Flow-Matching
Motion Prior for Humanoid Control", 2026): a point is a third of a second of a character behind a stick - where hips,
chest, hands and toes are at four of its ten moments, seen from the way he faces at the last, and the way he went. How
far the two clouds' middles and their spreads lie apart, over how much motion matching's own varies: 0 is the same
motion, 1 a statue in his mean pose. A motion that has gone to the average is too small a cloud, one that trembles too
large a one.

THE LEADER'S FILE is the afternoon's until this says otherwise: the nearest of the night's that keep the rule is copied
over it. One that is not there, or is not as it should be, is passed over. It says what it did, and always ends
well."""

import array
import base64
import concurrent.futures
import json
import math
import mmap
import os
import shutil
import sys

STICKS = ("dancing", "gentle", "wild", "course", "turning", "lying")
# One of the night's leads where his distances are at most so many times the afternoon's, over all the sticks (their
# geometric mean), and on no stick more than so many.
MOST_OVER_ALL = 0.9
MOST_ON_ONE = 1.5
# Where both are near, a distance goes up and down by itself: this much more is never too far.
NEVER_TOO_FAR = 0.03

BODY_COUNT = 25
LEFT_THIGH, RIGHT_THIGH = 17, 21
# The hips, the chest, the hands and the toes.
READ_BODIES = (1, 4, 12, 16, 20, 24)
WINDOW = 10
READ_MOMENTS = (0, 3, 6, 9)
# The first two seconds he stands as he was put there.
FIRST_MOMENT = 60
MOMENTS_APART = 5


def characters_behind(path, stick):
    """The trial of `stick` alone: the file is a hundred megabytes, and is never read whole."""
    with open(path, "rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as text:
        key = b'{"stick":"' + stick.encode() + b'"'
        begins = text.find(key)
        if begins < 0:
            raise ValueError(f"{path}: nobody behind the stick {stick}")
        after = text.find(b'{"stick":"', begins + len(key))
        is_the_last = after < 0
        trial = text[begins:len(text) if is_the_last else after]
    # The list's comma is after it, or, after the last, the brackets of all.
    trial = trial.rstrip().rstrip(b",")
    trial = trial[:trial.rindex(b"]}") + 2] if not is_the_last else trial[:trial.rindex(b"]}")].rstrip()
    return json.loads(trial)["characters"]


def points_of(figure):
    """What his motion is told by: a list of numbers for every window."""
    bodies = array.array("h")
    bodies.frombytes(base64.b64decode(figure["bodies"]))
    places = array.array("i")
    places.frombytes(base64.b64decode(figure["places"]))
    moment_count = len(bodies) // (3 * BODY_COUNT)
    points = []
    for first in range(FIRST_MOMENT, moment_count - WINDOW, MOMENTS_APART):
        last = first + WINDOW - 1
        left, right = 3 * (last * BODY_COUNT + LEFT_THIGH), 3 * (last * BODY_COUNT + RIGHT_THIGH)
        side_x, side_y = bodies[left] - bodies[right], bodies[left + 1] - bodies[right + 1]
        length = math.hypot(side_x, side_y) or 1.0
        side_x, side_y = side_x / length, side_y / length
        ahead_x, ahead_y = side_y, -side_x
        point = []
        for offset in READ_MOMENTS:
            moment = first + offset
            if moment != last:
                gone_x, gone_y = places[2 * moment] - places[2 * last], places[2 * moment + 1] - places[2 * last + 1]
                point.append((gone_x * ahead_x + gone_y * ahead_y) / 1000)
                point.append((gone_x * side_x + gone_y * side_y) / 1000)
            for body in READ_BODIES:
                x, y, z = bodies[3 * (moment * BODY_COUNT + body):][:3]
                point.append((x * ahead_x + y * ahead_y) / 1000)
                point.append((x * side_x + y * side_y) / 1000)
                point.append(z / 1000)
        points.append(point)
    return points


def product(first, second):
    columns = list(zip(*second))
    return [[sum(map(float.__mul__, row, column)) for column in columns] for row in first]


def cloud_of(points):
    """The middle of a cloud, and how its numbers vary together."""
    count = len(points)
    middle = [sum(column) / count for column in zip(*points)]
    columns = [[number - mean for number in column] for column, mean in zip(zip(*points), middle)]
    return middle, [[sum(map(float.__mul__, one, other)) / count for other in columns] for one in columns]


def axes_of(symmetric):
    """The variances along a cloud's axes and the axes, [axis][number]: Jacobi's rotations."""
    size = len(symmetric)
    rows = [row[:] for row in symmetric]
    axes = [[float(row == column) for column in range(size)] for row in range(size)]
    for _ in range(16):
        if sum(rows[i][j] ** 2 for i in range(size) for j in range(i)) < 1e-18:
            break
        for i in range(size - 1):
            for j in range(i + 1, size):
                if abs(rows[i][j]) < 1e-13:
                    continue
                slope = (rows[j][j] - rows[i][i]) / (2 * rows[i][j])
                tangent = (1 if slope >= 0 else -1) / (abs(slope) + math.sqrt(slope * slope + 1))
                cosine = 1 / math.sqrt(tangent * tangent + 1)
                sine = tangent * cosine
                rows[i], rows[j] = ([cosine * x - sine * y for x, y in zip(rows[i], rows[j])],
                                    [sine * x + cosine * y for x, y in zip(rows[i], rows[j])])
                for row in rows:
                    row[i], row[j] = cosine * row[i] - sine * row[j], sine * row[i] + cosine * row[j]
                axes[i], axes[j] = ([cosine * x - sine * y for x, y in zip(axes[i], axes[j])],
                                    [sine * x + cosine * y for x, y in zip(axes[i], axes[j])])
    return [rows[i][i] for i in range(size)], axes


def distance(leaders, his):
    """The Frechet distance of `his` cloud from `leaders`, over how much that one varies."""
    (leaders_middle, leaders_spread), (his_middle, his_spread) = leaders, his
    size = len(leaders_middle)
    variances, axes = axes_of(leaders_spread)
    roots = [[math.sqrt(max(variance, 0)) * number for number in axis] for variance, axis in zip(variances, axes)]
    root = product([list(row) for row in zip(*axes)], roots)
    both = product(product(root, his_spread), root)
    both = [[(both[i][j] + both[j][i]) / 2 for j in range(size)] for i in range(size)]
    shared = sum(math.sqrt(max(variance, 0)) for variance in axes_of(both)[0])
    middles = sum((one - other) ** 2 for one, other in zip(leaders_middle, his_middle))
    varies = sum(leaders_spread[i][i] for i in range(size))
    spreads = varies + sum(his_spread[i][i] for i in range(size)) - 2 * shared
    return (middles + spreads) / varies


def distances(path):
    """Of an imaginer's measured motions, stick by stick, from motion matching's beside them."""
    found = {}
    for stick in STICKS:
        characters = characters_behind(path, stick)
        clouds = {}
        for who in ("matched", "own"):
            clouds[who] = cloud_of([point for character in characters for point in points_of(character[who])])
        found[stick] = distance(clouds["matched"], clouds["own"])
        if not 0 < found[stick] < 10:
            raise ValueError(f"{path}, {stick}: a distance of {found[stick]}")
    return found


def compared(name, his, leaders):
    """How many times the leader's distances his are, over all the sticks; None where he does not keep the rule."""
    times = {stick: his[stick] / leaders[stick] for stick in STICKS}
    over_all = math.exp(sum(math.log(one) for one in times.values()) / len(times))
    too_far = [stick for stick in STICKS
               if his[stick] > max(MOST_ON_ONE * leaders[stick], leaders[stick] + NEVER_TOO_FAR)]
    keeps_it = over_all <= MOST_OVER_ALL and not too_far
    each = ", ".join(f"{stick} {his[stick]:.3f} ({times[stick]:.2f})" for stick in STICKS)
    print(f"{name}: {each}; {over_all:.2f} times over all, too far on {', '.join(too_far) or 'none'}: "
          f"{'he may lead' if keeps_it else 'no'}")
    return over_all if keeps_it else None


def main(arguments):
    try:
        leader_file, leader_motions, *folders = arguments
        with concurrent.futures.ProcessPoolExecutor(max_workers=1 + len(folders)) as readers:
            leaders = readers.submit(distances, leader_motions)
            nights = {folder: readers.submit(distances, os.path.join(folder, "motions.json")) for folder in folders}
            print("the afternoon's: " + ", ".join(f"{one} {far:.3f}" for one, far in leaders.result().items()))
            print(f"one of the night's leads at {MOST_OVER_ALL} times that or less over all, and on each at "
                  f"{MOST_ON_ONE} times or {NEVER_TOO_FAR} more")
            may_lead = {}
            for folder, reading in nights.items():
                try:
                    over_all = compared(folder, reading.result(), leaders.result())
                except Exception as fault:  # he is passed over
                    print(f"{folder}: {type(fault).__name__}: {fault}")
                    continue
                if over_all is not None:
                    may_lead[folder] = over_all
        if not may_lead:
            print("the afternoon's leads")
            return 0
        chosen = min(may_lead, key=may_lead.get)
        # Whole or not at all: a copy that is broken off leaves the leader's file as it was.
        shutil.copyfile(os.path.join(chosen, "imaginer.znet"), leader_file + ".part")
        os.replace(leader_file + ".part", leader_file)
        print(f"{chosen} leads")
    except Exception as fault:  # whatever it is, the night goes on
        print(f"the afternoon's leads: {type(fault).__name__}: {fault}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
