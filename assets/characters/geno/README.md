# Geno

The skinned character of GenoView (`GenoView-InverseKinematics`, the raylib app geno_dance follows): the rig LaFAN
resolved puts LAFAN1 on - 75 joints, the same names as `assets/mocap/lafan1/`'s captures, so a capture drives him
with no retargeting (src/notes/mocap_plan.md, section 11).

| file | was | what it is |
|---|---|---|
| `geno.fbx` | `assets/Geno.fbx` | the character: mesh (9,332 vertices), skin weights, the 75-joint rig in its bind pose |
| `geno_stance.bvh` | `assets/Geno_stance.bvh` | his stance on his own skeleton, one frame: the T-pose retargets start from |

Moved here and lowercased on Dec 20 (asset_pipeline_plan.md, D5). Read through the asset table's rows `geno_fbx` and
`geno_stance`. His bind pose (`src/tests/fixtures/robot/geno_bind.bvh`) stays where robot_geno's tests hold it.
