# A flow's rollouts

Motion no actor performed: sampled from noise by a flow (flow matching on motion capture) that learned LAFAN1's walks,
runs, dances and get-ups. `examples/flow_player` plays it on Geno, through the asset table's row `flow_rollouts`.

| file | what it is |
|---|---|
| `rollouts.bin` | six rollouts of 20 s, 30 frames a second, 35 joints, every channel a 16-bit step (1.5 MB; the format is in `tools/flow_pack.zig`) |

It is a sample, of Dec 6: the flow behind it had trained a quarter of an hour, and fails every test of
`tools/flow_judge.zig`. It is here so that the page has something to play.

## Another run's rollouts

A run's folder holds its rollouts as BVH (`flow_rollout_00.bvh` and on). Packed, from the repository's root:

    zig build flow-pack
    zig-out\bin\flow_pack --run=<run folder> --out=assets/mocap/flow/rollouts.bin

`examples/flow_player/build_night_page.ps1` does this and builds the page into the run's folder. Either way the run's
rollouts lie over the sample afterwards: `git restore assets/mocap/flow/rollouts.bin` puts it back.

## Licence

The flow is zimr's own, but it learned from LAFAN1, licensed by Ubisoft La Forge under **CC BY-NC-ND 4.0**
(attribution, non-commercial, no derivatives), and it moves Holden's Geno: see `../lafan1/README.md`.

## Moved, Dec 22

Until Dec 22 the file was `examples/flow_player/rollouts.bin`, embedded by its path.
