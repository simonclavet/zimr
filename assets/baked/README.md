# Baked clips, kept in the tree

The asset table's clips (assets/assets.zon, `clips`): each a capture copied onto Geno or retargeted onto
humanoid_flex2 by `src/robot_bake_clip.zig`, kept here because their baker needs the robot family - in the zig cache,
every change to it would rebake them before anything could build (asset_pipeline_plan.md, D2). One file per row, named
for it. `zig build asset-corpus` (in tripwires) fails a file here that is not its row's fresh bake;
`zig build asset-corpus-refresh` rebakes them in place.

Until Dec 20 they lived beside the pages that first used them: examples/geno_ppo/ (the eight `geno_*`),
examples/geno_train/dance.zclip (`geno_train_dance`), examples/getup_train/{getup,dance}.zclip (`flex2_getup`,
`flex2_dance`), and assets/lafan1/walk1_subject2.zclip (`flex2_walk`).
