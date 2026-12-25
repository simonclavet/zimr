# `fluid_3d` & `kompute` Upgrade Plan and Journal

Author: Neon3 (fluid sim programmer, Dec 2026)

## Goal

1. Build `examples/fluid_3d/`: a 3D Clavet, Beaudoin & Poulin (2005) double-density relaxation viscoelastic fluid demo
   that starts in a 3D glass tank (`dam_break`, `double_wave`, `water_drop`, `zero_g_orb`) and scales seamlessly to a
   **moving local box around the player** for local (non-networked) 60 fps phone whitewater rafting in Outfirst Trails
   (`examples/cubyz/`).
2. Upgrade `src/kompute.zig` with reusable GPU primitives that benefit every particle and physics simulation in zimr.
3. Upgrade `src/notes/tutorials/gpu-compute-tutorial.html` with a live `fluid_3d/` opening embed, inline SVG diagrams,
   7 captured screenshots (`src/notes/tutorials/fluid_3d_pictures/`), 3D fluid & moving-box rafting chapters, real
   measured timings & parity tables, and auto-generated `doc-folds` API reference.

## Key Design Decisions

- **Strict 8-storage-buffer ceiling (WebGPU guarantee):** Pack 65,532 water particles + 4 tail GPU raft slots
  (`raft_slot = 65532..65535`), smoothed outward surface normals (`b_ahead` dual-use), race-free post-pressure
  velocities (`b_before` dual-use), 4,096 depth-sort slices (`k.slices` reusing `.counts`/`.places`), and a 30 KB
  packed 8-bit 3D voxel SDF (`40x24x32` = 7,680 `u32` words at `places[131073..]`) inside 8 storage buffers (6.78 MiB).
- **Portable uniform workgroup collectives (`k.group`):** Branchless double-barrier Hillis-Steele `inclusiveSum`,
  `exclusiveSum`, `reduceAdd` (`u32`/`f32`), and chunked `exclusivePrefixSum` compile cleanly to WebGPU WGSL (Tint/Naga),
  Vulkan SPIR-V, and the CPU twin with zero subgroup extensions.
- **Sliding world-space `k.room_grid.Layout.origin` + exact 3D EDT (`k.voxel_field`):** `origin` snaps to `voxel_size`
  as the raft moves downstream without re-centering particle coordinates. Host-side separable 3-pass exact `O(V)` EDT
  (`bakeFromSolids`) packs 4 bias-128 `u8` distances per `u32`; `k.voxel_field.sample` returns both trilinear distance
  and exact analytical unit normal from one 8-corner read, shared by `pressure`, `stepRaft`, and `fluid_bg_fs`.
- **2-way GPU raft coupling with zero CPU readback:** `pressure` displaces water around the rounded-box hull SDF to
  raise bow waves; `stepRaft` runs 1 workgroup over 64 wetted outer-keel/waterline points, sums force/torque/submerged
  fraction with 7 calls to `k.group.reduceAdd`, and writes the updated pose/velocity/quaternion/angvel into
  `b_position[raft_slot..+4]`, which `fluid_bg_fs` ray-traces directly.

## Lessons Learned & Bugs Fixed

1. **SPIR-V `BuiltIn Position` storage-field collision (`VUID-Position-Position-04320`):** Naming a `shader.StorageBuf`
   field `position` collided with SPIR-V `BuiltIn Position`. Renaming the field to `bodies` (bound to
   `pipe.deviceField(.position)`) cleared all validation errors.
2. **Wetted-skin buoyancy cavity:** Clearing a dry cavity in `pressure` while sampling fluid density inside the hull
   made the raft read near-zero water and sink. Sampling on the wetted outer keel skin (`-raft_half.y - 0.35`, `-0.05`)
   lifted the raft cleanly onto the wave crests.
3. **Polka-dot droplet speculars:** Blending sphere normals with smoothed fluid surface normals (`surf_w = 0.90 * skin`)
   and gating Fresnel/specular by `0.08 + 0.92 * skin * skin` turned discrete spheres into continuous glossy waves.
4. **Zero-readback `pipe.element_count`:** Initializing `pipe.element_count = most_particles` (and `twin.element_count`)
   prevented empty slices on diagnostic/timing readbacks.

## Verification Log (Cloud Linux VM, lavapipe + Vulkan Validation)

- `test-kompute`, `test-fluid-sort`, `test-fluid-3d` (6/6), `test-particle-life`: all pass.
- `vk-host-test -Dtest-filter="fluid"`: 2/2 pass, 0 Vulkan validation errors; `fluid_3d` GPU-vs-CPU parity in
  moving-box voxel-SDF river rapids mode: `density 0.0e0`, `normal 0.0e0`, `pos 9.5e-7`, `vel 9.2e-7`, `raft 9.3e-10`,
  bit-exact prefix sums and depth slices.
- `fluid-3d -Dplatform=web -Dmode=release`: 432/432 steps, all 12 compute kernels + 4 graphics shaders pass `spv2wgsl`
  + Naga + wasm32-wasi.
- `fluid-3d-headless -Dmode=release` + `examples/fluid_3d/tutorial_shots.script`: 390 frames, 0 validation errors,
  all 7 tutorial screenshots visually inspected and archived in `src/notes/tutorials/fluid_3d_pictures/`.
- Lavapipe release timings (16,384 particles): Dam Break = `17.18 ms/step` + `1.09 ms` depth sort; River Rapids
  (`62,730` cells + 30 KB voxel SDF + 2-way raft) = `18.85 ms/step` + `1.01 ms` depth sort (`pressure` SDF + raft
  overhead only `+227 us`). Real RTX/Radeon/phone timings queued for Leader Alex on the message board.
