# LAFAN1 clips

Motion from Ubisoft La Forge's **LAFAN1** dataset.

## The tracking set: LAFAN1 on Geno (what we learn to track)

Four clips on the **Geno** skeleton - the one the dance examples already use, so they go through
the same retargeting path (`geno_stance.bvh` here as the rest pose, the LAFAN match table):

| file | what it is | frames | seconds |
|---|---|---|---|
| `walk1_subject2.bvh` | walking: forwards, turning, stopping | 1,200 | 20.0 |
| `run1_subject2.bvh` | running, with turns | 1,200 | 20.0 |
| `dance2_subject2.bvh` | dancing | 1,200 | 20.0 |
| `fallandgetup2_subject2.bvh` | standing, falling, lying on the floor, getting up | 1,080 | 18.0 |
| `geno_stance.bvh` | the rest pose for all four (one frame) | 1 | - |

They come from Holden's **LaFAN resolved** (LAFAN1 retargeted onto Geno), cut out of the full
takes and stripped of their forty finger joints - no robot here has fingers, and they were two
thirds of the file. Each clip's window skips the held binding pose at the start of a take - but
`walk1_subject2.bvh` and `run1_subject2.bvh` still open on the arms' way down from it, for their
first 1.1 and 1.4 seconds (found Dec 21, motion_matching_plan.md's F19). The get-up's covers a whole
standing → fall → ground → rise cycle. Regenerate any of them with:

    zig build bvh-trim -- <take>.bvh assets/mocap/lafan1/<name>.bvh <first frame> <frames> Thumb Index Middle Ring Pinky

Retargeted onto `humanoid_flex2` and filtered at 5 Hz, all four audit clean (the "reference set"
test): IK residual 4.9-5.9 cm mean, no hinge out of range, no quaternion sign flips, no
single-frame jump past 0.15 rad. They do put the body through the floor where grounding can't
help - 3 cm for walking, running and dancing, 10 cm for the get-up, which spends its time lying
down.

## LAFAN1 on its own skeleton: made on demand, not kept

Until Dec 21 three takes by subject 5 were here on LAFAN's own 22-bone skeleton, `walk1_subject5.bvh`,
`run1_subject5.bvh` (60 s each) and `pushandstumble1_subject5.bvh` (4.7 s), read by nothing.
`tools/lafan_db.zig` makes them again from the motion-matching database in Holden's Motion-Matching
demo, and verifies every file it writes against it, joint by joint, to 0.001 cm. They are resampled to
60 fps and play 10% faster, by that database's design. Give it a folder outside `assets/`, where every
file needs a row of the asset table:

    zig build lafan-db -- <path to database.bin> <folder> 60

## The starter set: what the motion matching page walks and runs by

`starter/`: three minutes of LAFAN1 on Geno at 30 fps, in four baked takes (1.65 MB), the database the page's
character moves by until a file is dropped on it. How they were chosen, and the commands: `starter/README.md`.

## Licence

The motion is LAFAN1's, licensed by Ubisoft La Forge under **CC BY-NC-ND 4.0** (attribution,
non-commercial, no derivatives); these files are format conversions of it for research use in this
engine. Holden's processing and retargeting code is MIT.

## Moved, Dec 20

Until Dec 20 this folder was `assets/lafan1/`, with three names in capitals: `fallAndGetUp2_subject2.bvh`,
`pushAndStumble1_subject5.bvh` and `Geno_stance.bvh` - now lowercase, as every path of the asset table is
(asset_pipeline_plan.md, D5). Beside them since then: `dance1_subject2.fbx` (the first dance as FBX, the FBX reader's
fixture) and `dance1_subject2_300.bvh` (its first 300 frames as text, the BVH reader's), both from `assets/`. The
clip once kept here, `walk1_subject2.zclip`, is `assets/baked/flex2_walk.zclip`.
