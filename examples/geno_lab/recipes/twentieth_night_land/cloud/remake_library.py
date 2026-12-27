"""THE NIGHT's LIBRARY, CUT AGAIN FROM LAFAN1. The recordings are not ours to hand on, so the repository holds only where
each piece was cut (`library_*.txt`: a piece's name, its take, its first frame, its count of frames) and what each is
for (`motions_*.zon`).

    python remake_library.py LAFAN_FOLDER LIST OUT_FOLDER            writes the pieces
    python remake_library.py LAFAN_FOLDER LIST OUT_FOLDER --compare  only compares them with a folder that has them

LAFAN_FOLDER holds the 77 `.bvh` files at 60 frames a second, as Ubisoft's repository gives them resampled or not: the
takes this was cut from say `Frame Time: 0.016667`. At 30 a second (0.033333) first and count are halved, and then the
pieces are not the night's to the byte."""
import os
import sys

lafan, list_path, out_folder = sys.argv[1:4]
only_compares = "--compare" in sys.argv
takes = {}


def take_parts(name):
    """A take's skeleton, its frame time's text and its frames' lines."""
    if name not in takes:
        with open(os.path.join(lafan, name + ".bvh")) as file:
            head, body = file.read().split("Frame Time:", 1)
        frame_time, rest = body.split("\n", 1)
        lines = [line for line in rest.split("\n") if line.strip()]
        takes[name] = (head[:head.rindex("Frames:")], frame_time, lines, float(frame_time) > 0.025)
    return takes[name]


same, different = 0, []
if not only_compares:
    os.makedirs(out_folder, exist_ok=True)
for line in open(list_path):
    if not line.strip() or line.startswith("#"):
        continue
    piece, take, first, count = line.split()
    first, count = int(first), int(count)
    skeleton, frame_time, lines, is_at_thirty = take_parts(take)
    if is_at_thirty:
        first, count = first // 2, count // 2
    part = lines[first:first + count]
    assert len(part) == count, piece
    text = skeleton + "Frames: %d\nFrame Time:%s\n" % (count, frame_time) + "\n".join(part) + "\n"
    path = os.path.join(out_folder, piece + ".bvh")
    if only_compares:
        is_same = open(path, newline="").read().replace("\r\n", "\n") == text
        same += is_same
        if not is_same:
            different.append(piece)
    else:
        with open(path, "w", newline="\n") as file:
            file.write(text)
print("%d the same, %d different %s" % (same, len(different), different[:5]) if only_compares else "written")
