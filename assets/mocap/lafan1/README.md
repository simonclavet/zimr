# LAFAN1 clips

Motion from Ubisoft La Forge's **LAFAN1** dataset, in two forms.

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
thirds of the file. Each clip's window skips the binding pose at the start of a take; the get-up's
covers a whole standing → fall → ground → rise cycle. Regenerate any of them with:

    zig build bvh-trim -- <take>.bvh assets/mocap/lafan1/<name>.bvh <first frame> <frames> Thumb Index Middle Ring Pinky

Retargeted onto `humanoid_flex2` and filtered at 5 Hz, all four audit clean (the "reference set"
test): IK residual 4.9-5.9 cm mean, no hinge out of range, no quaternion sign flips, no
single-frame jump past 0.15 rad. They do put the body through the floor where grounding can't
help - 3 cm for walking, running and dancing, 10 cm for the get-up, which spends its time lying
down.

## The motion-matching take: LAFAN1 on its own skeleton

`walk1_subject5.bvh`: 60 s of a walk by subject 5 on LAFAN's own 22-bone skeleton, converted from
the motion-matching database in Holden's Motion-Matching demo by `tools/lafan_db.zig` (which
verifies every file it writes against the database, joint by joint, to 0.001 cm). It is resampled
to 60 fps and plays 10% faster, by that database's design. The motion matching page's second
skeleton is tried with it (the asset table's row `walk1_subject5_bvh`).

The tool writes two more takes from the same database, `run1_subject5.bvh` and
`pushandstumble1_subject5.bvh`. They were here until Dec 21, read by nothing.

    zig build lafan-db -- <path to database.bin> assets/mocap/lafan1 60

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
