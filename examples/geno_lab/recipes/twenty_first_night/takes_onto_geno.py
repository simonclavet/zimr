# TAKES OF A CAPTURE SUIT ONTO GENO: every text .fbx of a folder (Xsens MVN writes them) becomes a .bvh of Geno's
# skeleton at 60 frames a second, once for each pace it is to be played at, with the list a training run reads
# (`motions.zon`, src/robot_stream.zig, `readTakeFolder`). Needs nothing but Python; from the repository's root:
#
#     python -I examples/geno_lab/recipes/twenty_first_night/takes_onto_geno.py <folder of .fbx> <new folder> \
#         --shape=<a .bvh of Geno's with his fingers> [--name=lantern] [--paces=0.7,1,1.3] [--stand=001,002]
#
# WHAT IT KEEPS: which way every bone points, exactly as captured. WHAT IT FITS: Geno is smaller, so the whole motion is
# made as much smaller as his legs are shorter, and played faster by the square root of that: so a fall or a flight in
# it still goes by the same gravity. The knees then close each leg onto the captured ankle, so that no foot slides that
# did not slide in the capture.
#
# --stand: the takes, by their last three digits, in which the man only stands: played at pace 1 alone.
import array, collections, math, os, re, sys

FBX_TICKS_A_SECOND = 46186158000.0
FRAMES_A_SECOND = 60
# The capture's first moments: the man still in the T that the skeleton is measured in, then a jump to his place.
SECONDS_LEFT_OUT = 0.2
IDENTITY = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


# ---- vectors and turns, plain lists ----
def times(a, b):
    return [[a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j] for j in range(3)] for i in range(3)]


def turned(a, v):
    return [a[i][0] * v[0] + a[i][1] * v[1] + a[i][2] * v[2] for i in range(3)]


def undone(a):
    return [[a[j][i] for j in range(3)] for i in range(3)]


def plus(a, b):
    return [x + y for x, y in zip(a, b)]


def minus(a, b):
    return [x - y for x, y in zip(a, b)]


def scaled(a, k):
    return [x * k for x in a]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def length(a):
    return math.sqrt(dot(a, a))


def unit(a):
    return scaled(a, 1 / (length(a) or 1))


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def about(axis, degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    if axis == "X":
        return [[1, 0, 0], [0, c, -s], [0, s, c]]
    if axis == "Y":
        return [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    return [[c, -s, 0], [s, c, 0], [0, 0, 1]]


def between(a, b):
    """The shortest turn that takes direction `a` to direction `b`."""
    a, b = unit(a), unit(b)
    v, c = cross(a, b), dot(a, b)
    if c < -0.9999:
        raise SystemExit("two bones that point opposite ways: no shortest turn")
    k = [[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]
    kk = times(k, k)
    return [[IDENTITY[i][j] + k[i][j] + kk[i][j] / (1 + c) for j in range(3)] for i in range(3)]


def degrees_zyx(r):
    """`r` as a .bvh of Geno's writes it: about z, then y, then x."""
    y = math.asin(max(-1, min(1, -r[2][0])))
    return [math.degrees(a) for a in (math.atan2(r[1][0], r[0][0]), y, math.atan2(r[2][1], r[2][2]))]


# ---- the capture: a text .fbx ----
ORDERS = ["XYZ", "XZY", "YZX", "YXZ", "ZXY", "ZYX"]  # the file's numbers for them; the first letter turns first


class Capture:
    def __init__(self, path):
        joints, curves, nodes, links = {}, {}, {}, []
        kind = joint = wanted = numbers = None
        for line in open(path, encoding="latin1"):
            s = line.strip()
            if numbers is not None:
                if s.startswith("}"):
                    curves[joint][wanted] = array.array("d", (float(x) for x in "".join(numbers).split(",") if x))
                    numbers = None
                else:
                    numbers.append(s[2:] if s.startswith("a:") else s)
            elif s.startswith("Model: "):
                parts = s.split(",")
                joint, kind = int(parts[0][7:]), "joint"
                name = parts[1].split("::")[1].rstrip('"')
                joints[joint] = {"name": name, "Lcl Translation": [0, 0, 0], "Lcl Rotation": [0, 0, 0], "order": 0}
            elif s.startswith("AnimationCurveNode: "):
                joint, kind = int(s.split(",")[0][20:]), "node"
                nodes[joint] = {}
            elif s.startswith("AnimationCurve: "):
                joint, kind = int(s.split(",")[0][16:]), "curve"
                curves[joint] = {}
            elif kind == "curve" and s.startswith("KeyTime:"):
                wanted, numbers = "times", []
            elif kind == "curve" and s.startswith("KeyValueFloat:"):
                wanted, numbers = "values", []
            elif kind == "joint" and s.startswith("P: "):
                parts = s[3:].split(",")
                what = parts[0].strip('" ')
                if what in ("Lcl Translation", "Lcl Rotation"):
                    joints[joint][what] = [float(x) for x in parts[-3:]]
                elif what == "RotationOrder":
                    joints[joint]["order"] = int(parts[-1])
                elif what == "PreRotation" and any(float(x) for x in parts[-3:]):
                    raise SystemExit(path + ": a joint with a turn before its own, which this script does not read")
            elif s.startswith('C: "O'):
                parts = s.split(",")
                links.append((parts[0][4:6], int(parts[1]), int(parts[2]), parts[-1].strip('" ')))
        self.joints, self.parent, moves = joints, {}, collections.defaultdict(dict)
        self.moves = collections.defaultdict(dict)
        for how, a, b, what in links:
            if how == "OO" and a in joints and b in joints:
                self.parent[a] = b
            elif how == "OP" and a in curves and b in nodes:
                moves[b][what[-1]] = curves[a]
        for how, a, b, what in links:
            if how == "OP" and a in nodes and b in joints:
                self.moves[b][what] = moves[a]
        # Each joint after its parent.
        self.order = []
        waiting = [j for j in joints if j not in self.parent]
        while waiting:
            joint = waiting.pop(0)
            self.order.append(joint)
            waiting = [j for j in joints if self.parent.get(j) == joint] + waiting
        every = [c for of in self.moves.values() for axes in of.values() for c in axes.values()]
        longest = max(every, key=lambda c: len(c["times"]))["times"]
        self.count = len(longest)
        self.rate = (self.count - 1) / ((longest[-1] - longest[0]) / FBX_TICKS_A_SECOND)

    def at(self, joint, what, index):
        axes = self.moves[joint].get(what) if joint in self.moves else None
        rest = self.joints[joint][what]
        if not axes:
            return rest
        return [
            axes[a]["values"][min(index, len(axes[a]["values"]) - 1)] if a in axes else rest[k]
            for k, a in enumerate("XYZ")
        ]

    def pose(self, index):
        """Where every joint is and how it is turned, by its name, in the world: y up, centimetres."""
        world, named = {}, {}
        for joint in self.order:
            place, turn = self.at(joint, "Lcl Translation", index), IDENTITY
            angles = self.at(joint, "Lcl Rotation", index)
            for axis in ORDERS[self.joints[joint]["order"]]:
                turn = times(about(axis, angles["XYZ".index(axis)]), turn)
            if self.parent.get(joint) in world:
                its_place, its_turn = world[self.parent[joint]]
                place, turn = plus(its_place, turned(its_turn, place)), times(its_turn, turn)
            world[joint] = (place, turn)
            named[self.joints[joint]["name"]] = world[joint]
        return named


# ---- Geno: a .bvh ----
def read_bvh(path):
    """Its joints (name, parent, channels), its lines down to MOTION, and its first frame's place and turn a joint."""
    joints, open_joints, current, head = [], [], None, []
    with open(path) as file:
        for line in file:
            head.append(line)
            words = line.split()
            if not words:
                continue
            if words[0] in ("ROOT", "JOINT"):
                joints.append({"name": words[1], "parent": open_joints[-1] if open_joints else -1})
                current = len(joints) - 1
            elif words[0] == "End":
                current = None
            elif words[0] == "{":
                open_joints.append(current)
            elif words[0] == "}":
                open_joints.pop()
            elif words[0] == "CHANNELS":
                joints[open_joints[-1]]["channels"] = words[2:]
            elif words[0] == "MOTION":
                break
        file.readline()
        file.readline()
        numbers = iter([float(x) for x in file.readline().split()])
    pose = []
    for joint in joints:
        place, turn = [0, 0, 0], IDENTITY
        for channel in joint["channels"]:
            if channel.endswith("position"):
                place["XYZ".index(channel[0])] = next(numbers)
            else:
                turn = times(turn, about(channel[0], next(numbers)))
        pose.append((place, turn))
    return joints, head, pose


SIDES = ("Left", "Right")
MIDDLE = ["Hips", "Spine", "Spine1", "Spine2", "Spine3", "Neck", "Head"]
LIMBS = ["Shoulder", "Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "ToeBase"]
NEXT = {"Shoulder": "Arm", "Arm": "ForeArm", "ForeArm": "Hand", "UpLeg": "Leg", "Leg": "Foot"}


class Geno:
    def __init__(self, stance_path, shape_path):
        standing, _, stance = read_bvh(stance_path)
        self.joints, self.head, shape = read_bvh(shape_path)
        # The stance for every joint it names; the others - his fingers - as the shape's own take holds them.
        stood = {joint["name"]: local for joint, local in zip(standing, stance)}
        self.local = [stood.get(joint["name"], local) for joint, local in zip(self.joints, shape)]
        self.index = {joint["name"]: i for i, joint in enumerate(self.joints)}
        self.world = []
        for joint, (place, turn) in zip(self.joints, self.local):
            if joint["parent"] >= 0:
                its_place, its_turn = self.world[joint["parent"]]
                place, turn = plus(its_place, turned(its_turn, place)), times(its_turn, turn)
            self.world.append((place, turn))

    def place(self, name):
        return self.world[self.index[name]][0]

    def bone(self, name):
        return self.local[self.index[name]][0]


def leg_length(place):
    return length(minus(place("LeftLeg"), place("LeftUpLeg"))) + length(minus(place("LeftFoot"), place("LeftLeg")))


def onto_geno(geno, capture, pace, out_path):
    """`capture` on Geno, played `pace` times as fast; what is worth knowing of it."""
    rest = capture.pose(0)
    rest_place = lambda name: rest[name][0]
    # How each joint of Geno's is turned where the capture's is not turned at all: the capture's rest undone, then his
    # own bone laid along its bone.
    offset = {}
    for name in MIDDLE + [side + limb for side in SIDES for limb in LIMBS]:
        side = name[: 4 if name.startswith("Left") else 5] if name.startswith(SIDES) else ""
        limb = name[len(side):]
        lay = IDENTITY
        if limb in NEXT:
            child = side + NEXT[limb]
            lay = between(minus(geno.place(child), geno.place(name)), minus(rest_place(child), rest_place(name)))
        elif limb == "Hand":
            lay = forearm_lay
        if limb == "ForeArm":
            forearm_lay = lay
        offset[name] = times(times(undone(rest[name][1]), lay), geno.world[geno.index[name]][1])
    scale = leg_length(geno.place) / leg_length(rest_place)
    ankle_raised = geno.place("LeftFoot")[1] - scale * rest_place("LeftFoot")[1]
    hips_raised = geno.place("Hips")[1] - scale * rest_place("Hips")[1]
    first = int(capture.rate * SECONDS_LEFT_OUT)
    step = capture.rate / FRAMES_A_SECOND / math.sqrt(scale) * pace
    count = int((capture.count - 1 - first) / step)
    rows, too_short = [], 0
    for frame in range(count):
        now = capture.pose(int(round(first + frame * step)))
        turn = {name: times(now[name][1], offset[name]) for name in offset}
        # Geno has one joint more in his neck: halfway between the two.
        sum_of_both = [[turn["Neck"][i][j] + turn["Head"][i][j] for j in range(3)] for i in range(3)]
        x = unit([sum_of_both[i][0] for i in range(3)])
        y = [sum_of_both[i][1] for i in range(3)]
        y = unit(minus(y, scaled(x, dot(x, y))))
        z = cross(x, y)
        turn["Neck1"] = [[x[i], y[i], z[i]] for i in range(3)]
        hips = plus(scaled(now["Hips"][0], scale), [0, hips_raised, 0])
        for side in SIDES:
            # THE KNEE CLOSES THE LEG onto the captured ankle, and bends the way it was captured to.
            thigh, shin = geno.bone(side + "Leg"), geno.bone(side + "Foot")
            hip = plus(hips, turned(turn["Hips"], geno.bone(side + "UpLeg")))
            ankle = plus(scaled(now[side + "Foot"][0], scale), [0, ankle_raised, 0])
            away = minus(ankle, hip)
            most = length(thigh) + length(shin)
            too_short = max(too_short, length(away) - most)
            far, way = min(length(away), most * 0.9995), unit(away)
            knee_as_captured = turned(turn[side + "UpLeg"], thigh)
            shin_as_captured = turned(turn[side + "Leg"], shin)
            bend = minus(knee_as_captured, scaled(way, dot(knee_as_captured, way)))
            if length(bend) < 1:
                ahead = turned(turn["Hips"], [0, 0, 1])
                bend = minus(ahead, scaled(way, dot(ahead, way)))
            cosine = (dot(thigh, thigh) + far * far - dot(shin, shin)) / (2 * length(thigh) * far)
            sine = math.sqrt(max(0, 1 - cosine * cosine))
            knee = scaled(plus(scaled(way, cosine), scaled(unit(bend), sine)), length(thigh))
            turn[side + "UpLeg"] = times(between(knee_as_captured, knee), turn[side + "UpLeg"])
            turn[side + "Leg"] = times(between(shin_as_captured, minus(scaled(way, far), knee)), turn[side + "Leg"])
        row, world_turns = [], []
        for joint, (place, local_turn) in zip(geno.joints, geno.local):
            is_root = joint["parent"] < 0
            its_turn = IDENTITY if is_root else world_turns[joint["parent"]]
            world_turn = turn.get(joint["name"]) or times(its_turn, local_turn)
            world_turns.append(world_turn)
            row += hips if is_root else place
            row += degrees_zyx(times(undone(its_turn), world_turn))
        rows.append(" ".join("%.4f" % number for number in row))
    with open(out_path, "w", newline="\n") as out:
        out.write("".join(geno.head))
        out.write("Frames: %d\nFrame Time: %.6f\n" % (count, 1 / FRAMES_A_SECOND))
        out.write("\n".join(rows) + "\n")
    return "%.1f s; %.3f of the size; a leg short by %.1f cm at most" % (count / FRAMES_A_SECOND, scale, too_short)


def main():
    folders = [a for a in sys.argv[1:] if not a.startswith("--")]
    given = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
    if len(folders) != 2 or "shape" not in given:
        raise SystemExit("two folders and --shape=: see the head of this file")
    captures, out_folder = folders
    name = given.get("name", "lantern")
    paces = [float(p) for p in given.get("paces", "0.7,1,1.3").split(",")]
    stands = given.get("stand", "001,002").split(",")
    geno = Geno("assets/mocap/lafan1/geno_stance.bvh", given["shape"])
    os.makedirs(out_folder, exist_ok=True)
    listed = []
    for file_name in sorted(os.listdir(captures)):
        numbered = re.search(r"(\d{3})\.fbx$", file_name)
        if not numbered:
            continue
        capture = Capture(os.path.join(captures, file_name))
        for pace in [1.0] if numbered[1] in stands else paces:
            take = "%s_%s_%03d" % (name, numbered[1], round(100 * pace))
            print(take, onto_geno(geno, capture, pace, os.path.join(out_folder, take + ".bvh")), flush=True)
            listed.append(take)
    with open(os.path.join(out_folder, "motions.zon"), "w", newline="\n") as out:
        out.write("// Takes of a capture suit on Geno, made by takes_onto_geno.py.\n.{\n")
        out.writelines('    .{ .name = "%s", .use = .travel },\n' % take for take in listed)
        out.write("}\n")


if __name__ == "__main__":
    main()
