# The motion matching page's starter set

What the character of `examples/motion_matching` walks and runs by until a file is dropped on the page
(`src/notes/motion_matching_plan.md`, D3): three minutes of LAFAN1 on Geno, in four takes.

| file | capture | first frame | frames read | seconds | frames kept | what it is |
|---|---|---|---|---|---|---|
| `walk1_subject1_from_3s.ztake` | `walk1_subject1` | 180 | 1,800 | 30 | 900 | strolling, up to 1.1 m/s, 6 s of it standing |
| `walk1_subject1_from_45s.ztake` | `walk1_subject1` | 2,700 | 5,400 | 90 | 2,700 | walking, up to 2.1 m/s, 9 s of it standing |
| `run1_subject2_from_15s.ztake` | `run1_subject2` | 900 | 1,800 | 30 | 900 | jogging, up to 2.4 m/s, 1 s of it standing |
| `run1_subject2_from_120s.ztake` | `run1_subject2` | 7,200 | 1,800 | 30 | 900 | running, up to 4.4 m/s, 9 s of it standing |

The speeds are the anchor's, smoothed as the page smooths it; standing is under 0.3 m/s.

The captures are Holden's **LaFAN resolved** (LAFAN1 on Geno, 60 fps), which the tree does not keep: `walk1_subject1`
alone is 90 MB of text.

## How they were made (Dec 21; compacted Dec 26)

    zig build bvh-trim -- --every=2 --root-positions-only --compact <LaFAN resolved>/walk1_subject1.bvh assets/mocap/lafan1/starter/walk1_subject1_from_3s.ztake 180 1800 Thumb Index Middle Ring Pinky
    zig build bvh-trim -- --every=2 --root-positions-only --compact <LaFAN resolved>/walk1_subject1.bvh assets/mocap/lafan1/starter/walk1_subject1_from_45s.ztake 2700 5400 Thumb Index Middle Ring Pinky
    zig build bvh-trim -- --every=2 --root-positions-only --compact <LaFAN resolved>/run1_subject2.bvh assets/mocap/lafan1/starter/run1_subject2_from_15s.ztake 900 1800 Thumb Index Middle Ring Pinky
    zig build bvh-trim -- --every=2 --root-positions-only --compact <LaFAN resolved>/run1_subject2.bvh assets/mocap/lafan1/starter/run1_subject2_from_120s.ztake 7200 1800 Thumb Index Middle Ring Pinky

* One frame in two is kept (30 fps): the character follows its stick as well as at 60, on half the bytes.
* The fingers are dropped, and every joint but the root keeps its rotations alone: its bone's length is the skeleton's.
* `--compact` writes `ZTAKE001` `encoding = 1` (`codecs.bvh.bakeTakeCompact`: 16-bit root positions `<= 0.15 mm`, 14-bit
  joint angles `<= 0.022 deg`, 2nd-order velocity-predicted deltas in zigzag LEB128), cutting the four takes from
  1.65 MB (1.49 MB gzipped) down to 599 KB (473 KB gzipped).
* A `.ztake` is the pipeline's baked take, checked in because its capture is not. The page's job test reads all four
  (`zig build test-motion-matching-job`), so a change of the format shows there.

## How they were chosen

By steering a character headless along a fixed course - strolling, walking, jogging, running and strafing, with stops -
over candidate sets, six seeds each. The score is the mean over the five of the velocity's relative error, the facing's
error over 60 degrees and the speed left in a stop over 0.5 m/s: lower is better.

| set | seconds | score | over the seeds |
|---|---|---|---|
| these four | 180 | 0.496 | 0.455 to 0.523 |
| `walk1_subject1` alone, whole from 3 s | 257 | 0.612 | 0.558 to 0.682 |
| `walk1_subject1` and `run1_subject2`, whole from 3 s | 491 | 0.477 | 0.439 to 0.504 |

No window opens on a take's binding pose. No aiming take is among them: with one, the character held its rifle arms for
15 to 40 percent of ordinary walking. More of it is in the plan's journal, Dec 21.

## Licence

LAFAN1 is Ubisoft La Forge's, under **CC BY-NC-ND 4.0**, like the clips one folder up.
