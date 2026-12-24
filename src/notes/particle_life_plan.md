# particle life - one neighbour grid for every particle demo, and a better fluid_sort

**Status: PLAN, for Simon's answers (Dec 24).** Nothing is implemented: this file is the only change. What was tried
was tried in a throwaway copy of the tree. The first open decision is D1 (section 9); they are asked one at a time.

**The goal, in Simon's words** (Dec 24): "The goal of making this demos is to improve zimr and the other demos.
Especially the fluid gpu sort demo". The first request, the same day: "Study deeply particle life [...] make a detailed
plan for porting it in idiomatic zig in zimr."

By Eliot, cloud agent, branch `claude/busy-hypatia-2l4kza`. Line numbers are main's at b829677c. Every claim says how it
is known: **measured** (I ran it), **read** (in the code), **idea** (neither yet).

---

## 1. In short

**Particle life and fluid_sort are the same program up to the force**: put the particles in cells, visit the
neighbours, move. zimr has that first half written four times. This plan writes it once (`src/kompute_grid.zig`), with
tests, moves fluid_sort onto it, and only then builds particle life on the same module.

A prototype of the module works: on the CPU, on native Vulkan and in a browser, inside today's limit of 8 storage
buffers. Its code is in appendix B. What it does for the fluid, measured on a software GPU (section 3):

| fluid_sort | today | on the shared grid |
|---|---|---|
| two identical runs, after 60 frames | 93 % of the pixels differ | none differs |
| the same in a browser, after 24 frames | 78 % differ | none differs |
| a dense block stuck in the top-left corner | 11 runs of 36 | 0 of 12 |
| time of a frame's passes | 83.5 ms | 61.9 ms (-26 %) |

Milliseconds on a software GPU say how the work is shared out, not how fast a real card is: P0 measures Simon's.

Bugs found on the way, all in zimr as it is today (sections 3.5 and 4):

1. **A native Debug build on Linux starts the fluid with half its particles in a corner**: Zig's own x86-64 backend
   stores a `Vec2` in 16 bytes, and the GPU reads 8. The headless check passes all the same, with 0 validation errors.
2. The fluid's viscosity reads velocities that other threads are writing.
3. The fluid runs twice as fast on a 120 Hz screen.
4. The fluid's only test does not compile, and no build step runs it.
5. `Ui.drag` jumps to a wrong value on the press, without any movement.
6. A page whose GPU connection is cut goes white without a word.

**The order: the fluid first.** P0 to P2 are the fluid's, and land on their own. Particle life is P3 to P7.

---

## 2. Particle life, studied

### 2.1 The source

`par-particle-life` v0.4.0 (commit 07105d4): 18,590 lines of Rust and WGSL on wgpu and egui, for the desktop only.
Licence AGPL-3.0-or-later; it derives from SandboxScience, AGPL too. zimr is zlib: hence D1. It was read, not run.

Particles have a kind, and a matrix says how much each kind moves toward each other kind. The matrix is not symmetric:
A may chase B while B flees A. Newton's third law does not hold, and that is the whole charm: worms, cells, chases.

### 2.2 The law

For a particle and another at distance `d`, their pair of kinds giving a pull, a `core` and a `reach`:

| distance | what it does |
|---|---|
| below the core | a push, `3 * (d / core - 1)`: full at contact, nothing at the core's edge |
| from the core to the reach | the pair's pull, as a triangle: nothing at both ends, full half-way. A negative one pushes |
| beyond the reach | nothing |

Then friction takes a fixed share of the velocity (0.3 a step), and the position follows. As it ships: 64,000 particles
of 7 kinds in a world of 1920 x 1080 that wraps, a core of 22.5 and a reach of 60.1, which makes about 350 neighbours;
both radii follow the count, so that the 350 stay.

### 2.3 The rest

- **A step**: clear the cells, count, prefix sum in log2 passes, clear, scatter, copy the velocities, forces, advance.
- **The look**: discs with soft edges, a glow quad added on top, copies of the world around it.
- **The panel**: counts and physics, 34 matrix makers, 31 start patterns, 37 palettes, an expression language for
  matrices, the matrix as coloured cells, a brush that draws, erases, pulls and pushes, obstacles, presets in JSON,
  a matrix that drifts, video through ffmpeg. The wheel zooms, a drag pans.

### 2.4 What not to copy

Read in its code; the second was measured on my own copy of its grid's formula.

1. Force and friction count per displayed frame: another refresh rate is another physics.
2. Its last row and column of cells are cut short by the world's edge, so pairs across the seam are missed: at 32,000
   particles, 21,704 of 5.6 million, and the worst-placed particle loses 21 % of its neighbours.
3. Its velocity coupling reads velocities that other threads are writing: fluid_sort's own bug.
4. Its budget of neighbours takes as many from a full cell as from a nearly empty one: a crowd loses its pull.
5. The brush reuses random numbers: one particle's distance is the next one's angle.
6. Erasing brings every particle back to the CPU.

### 2.5 From Rust to zimr

| there | here |
|---|---|
| a winit window and an event handler in 11 files | `pub const app: z.AppSpec(State)`, `init`, `update` |
| WGSL files, bind groups and pipelines by hand | kernels in Zig, `z.Compute(kernels)`; the same source runs on the CPU |
| 4 pipelines for the grid, one of them run for every power of two | `k.grid.CellGrid`: 3 kernels, each run once |
| egui | zimr's own port of Dear ImGui (`src/ui.zig`) |
| serde and JSON files | `std.zon`, as text one can paste |
| a trait and a registry for matrix makers | a table of names and functions |
| 37 palettes | the 16 colour maps zimr has (`z.plot_core.sampleBuiltinColormap`) |
| `rand` on the CPU, PCG in WGSL | `zm.hash32`, the same on both |
| ffmpeg | left out |

---

## 3. fluid_sort, studied and measured

### 3.1 How it was measured

The native release build, headless, on lavapipe (the processor plays the GPU; 4 cores). Pictures are compared pixel by
pixel outside the panel. Times are the mean of 120 frames, from `enableTimings`. The browser is headless Chromium with
its own software GPU; there every frame is waited for, and the picture is read from the canvas's texture. "Today" is the
tree's own kernels; the corner block was seen again on the untouched tree. Appendix A has the commands.

A first round of these numbers was thrown away: it used Debug builds, with half the particles in the corner (4, line 1).

### 3.2 Two identical runs give two different fluids

The same start, the same input, twice (measured):

| kernels | differ after 2 frames | after 60 frames |
|---|---|---|
| today's | 35.6 % | 92.7 % |
| without the race alone | 34.4 % | 87.0 % |
| with a stable order alone | 8.2 % | 91.0 % |
| **both** | **0** | **0** |

There are two causes, and it takes both cures:

- **The race.** `viscosity` reads its neighbours' `b_vel[kk]` (`sort_kernels.zig:291`) while other threads write theirs
  (`:303`): some neighbours are already updated, some not yet.
- **The order in a cell.** `scatter` hands out places by `atomicAdd` (`:206`), first come, first served. `viscosity`
  updates the velocity as it goes from one neighbour to the next, so the order changes the answer.

Why it matters beyond beauty: with runs that repeat, the fluid can have a test at last. "Two runs, 0 pixels" needs no
stored picture and works on every machine.

### 3.3 The block in the corner

Today's fluid sometimes grows a block that is too dense, with straight edges, in the top-left corner. Measured, after 60
frames: 4 runs of 12 in my copy, 2 of 12 on the untouched tree, and 5 of 12 with a push of the mouse at 12 places. Any
one of three changes removes it: no race, a stable order, or no cap of 64 per cell, 0 runs of 20 for each. On the shared
grid, which has all three, the 12 pushes give 12 different runs and no block.

A likely cause, not proven: `max_per_cell` (`:279, 355, 408`) hides the 65th particle of a cell from its neighbours,
though it is still pushed by them, and chance decides at every substep who the 65th is. The cap was there to match
`fluid_gpu`, which left the tree on Oct 11 (6fdceade).

### 3.4 Where the time goes

Microseconds a substep, three substeps a frame (measured, software GPU):

| pass | today | shared grid |
|---|---|---|
| viscosity | 12,293 | 8,403 |
| density | 4,613 | 3,168 |
| force | 8,195 | 6,169 |
| building the grid | 1,217 | 1,401 |
| copyback | 292 | 276 |
| gravity, predict, finalize | 1,083 | 1,083 |

- The three passes over neighbours are 9/10 of the work: they are what to improve.
- **Half cells**, 5 x 5 of them in place of 3 x 3, bring the most: they cover 31 % less ground around a particle, and
  the whole frame takes 15 % less time.
- Reading a row of cells as one stretch brings 9 %, and leaving the cap 4 %.
- Curing the race and the order costs nothing one can see: the grid takes 0.2 ms more a substep, and that is within
  the noise of the rest. `copyback` is 1 % of the frame: not worth a trick.

In the browser a finished frame takes 846 to 919 ms today and 710 to 785 on the shared grid, three runs each, in turn:
16 % less.

### 3.5 Everything found

| what | known | phase |
|---|---|---|
| The race in `viscosity` | measured | P2 |
| A chance order in every cell | measured | P2 |
| The cap of 64 | measured | P2, D2 |
| Speed follows the screen: 3 substeps a displayed frame, `.dt = 1.0` (`fluid_sort.zig:362`) | read | P2, D3 |
| Those 3 come from a benchmark slider, `bench_mult` (`:199`) | read | P2 |
| A native Debug build on Linux starts wrong | measured | P0, D4 |
| Its only test does not compile (`sort_kernels.zig:628`: no `gravity_x`), and no step runs it | measured | P0 |
| `paramEcho` runs every frame, and 5 buffers come back every 30 (`:387, 468`), panel open or not | read | P2 |
| A square root for every candidate, before the test that rejects most of them (`sort_kernels.zig:286`) | read | P2 |
| A particle pushed through a wall looks for neighbours from a cell outside the grid | read | P2 |
| 20,000 particles, on a phone as on a desktop | read | P7, D7 |
| A white square at the top right for 300 frames; "[sorted]" cut by a scroll bar | seen | P2 |
| "BROKEN ON GPU" (`:163`) and `spv2wgsl_phi_bug.md` ("FOUND, NOT FIXED"): fixed since, in all 12 kernels | measured | P2 |

What the 2005 paper has and neither fluid demo has: springs, plasticity and stickiness (`sph_fluid_2d.zig:28-30` says
so). An order that repeats, with `move` telling where each particle went, is what springs on the GPU would need. Not in
this plan: a next step, if Simon likes it.

---

## 4. What zimr itself lacks, found on the way

| what | where | who gains | phase |
|---|---|---|---|
| **`Vec2` is 16 bytes** in Debug on Linux; `upload` sends the CPU's bytes as they are | `compute_host.zig:1968` | fluid_sort, compute_particles, sort_smoke | P0, D4 |
| No shared neighbour grid | four demos have their own | fluid_sort, tile_smoke, particle life | P1 |
| No fixed clock | written by hand in 25 examples | the fluid, those 25 | P2 |
| An example cannot draw its compute buffers with its own shaders | `draw3d.zig:7779, 7958, 8132` repeat ~100 lines | the fluid, particle life | P3 |
| **`Ui.drag` jumps on the press**: it uses the last drag's start before noting its own | `ui.zig:11893-11920` | 5 examples | alone |
| `SliderOpts.fmt` does nothing | `ui.zig:11028` | the fluid's sliders | alone |
| **A cut GPU connection says nothing**: the reason `destroyed` is ignored as our own doing, and zimr never destroys a device | `bridge.zig:6744` | every page | alone |
| compute_particles runs 8,192; its header, the gallery and the catalog say 65,536 | `compute_particles.zig:20` | its readers | alone |
| The CPU twin's buffers start undefined, the GPU's at zero | `kompute.zig:976` | every kernel's tests | P1 |

"Alone" is a small commit of its own, any day, on Simon's word.

About the first line. Measured: `@sizeOf(@Vector(2, f32))` is 16 with Zig's own backend, which a Debug build for x86-64
Linux uses, and 8 with LLVM, which is everything else: release, the web, Windows even in Debug. So Simon's Windows
builds and every published page are right; the headless Debug checks of the cloud agents and of WSL are not. There,
compute_particles shows half its particles, under a green "CPU self-check: OK" (measured); sort_smoke uploads the same
way (read). Uniforms are safe: Zig refuses a vector in an `extern struct`.

---

## 5. Brainstorm: every option

### 5.1 Finding the neighbours

| option | verdict |
|---|---|
| each demo its own, as today | no: four copies, each with its own bugs |
| lists per cell with a cap (`fluid_gpu`) | no: a cap drops neighbours, and memory is cells times cap |
| **a counting sort in one shared module** | **chosen**: exact, small, and proven on WebGPU by fluid_sort |
| a radix sort by cell | no: several passes; pays when cells far outnumber particles, in 3D |
| hashed cells, a world without bounds | later: the same module, another `cellOf` |
| a tree (`src/bvtree.zig`) | no: all the radii are alike, which is the case a grid is made for |
| a force field by FFT | no: one per kind, and a sharp core does not survive it |
| cells copied to the workgroup's shared memory (`tile_gather.zig`) | to measure on the RTX, on top of the grid |
| one list of neighbours, reused by the three passes | to measure on the RTX: half the candidates are misses |

### 5.2 The order inside a cell

| option | verdict |
|---|---|
| as the threads arrive | no: never twice the same fluid |
| **by the particle's number, counted in its cell** | **chosen**: the cost of a pass over one cell |
| a stable radix sort | no: more passes for the same order |
| kernels that do not care | no: even a plain sum of floats depends on the order |

### 5.3 The sum of the counts

| option | verdict |
|---|---|
| **one thread** | **chosen** up to some 5,000 cells: 0.27 ms a substep on the software GPU |
| two levels, 256 cells a workgroup | for more cells, if the RTX or the phone says so; checked against the first |
| log2 passes, as the source does | no: 13 of them for the fluid's half cells |
| subgroups | no: not in every browser |

### 5.4 Eight storage buffers

| option | verdict |
|---|---|
| count per kernel, not per module (`compute_host.zig:1448`) | works, 9 fields ran in a browser; but the rule has a scar behind it |
| **the starts and the order in one field** | **chosen**: the fluid stays at 8, and `compute_host.zig` does not change |
| ask the device for more | no: a phone may refuse |

### 5.5 The size of the cells

Candidates a particle looks at, for the source's model (measured on the CPU, two seeds, up to 10 s of clustering):

| cells | 16,000 particles | 64,000 particles |
|---|---|---|
| as wide as the reach | 1,001 to 1,029 | 1,094 |
| **half as wide** | 695 to 727 | 727 |
| a third as wide | 606 to 642 | 624 |

Half is chosen: it takes most of the gain with 5 rows to read. The module takes any; the RTX decides between 2 and 3.

---

## 6. The design

### 6.1 The grid: `src/kompute_grid.zig`, seen by kernels as `k.grid`

A module of particles gives its grid two fields and two functions, and lists three kernels more:

    pub const cells = k.grid.CellGrid(@This(), .counts, .places, most_cells);
    pub const countCells = cells.countCells;
    pub const sumCells = cells.sumCells;
    pub const placeInCells = cells.placeInCells;

    pub fn gridOf(params: Params) k.grid.Layout { ... }
    pub fn gridPosition(particle: u32) Vec2 { return b_position[particle]; }

A loop over neighbours is then the same seven lines in every pass, for walls and for a world that wraps:

    const layout: k.grid.Layout = gridOf(c.params);
    const home: k.grid.Around = cells.around(my_position, layout);
    var part: u32 = 0;
    while (part < home.parts) : (part += 1) {
        const run: k.grid.Run = cells.run(home, part, layout);
        var other: u32 = run.first;
        while (other < run.end) : (other += 1) {
            const toward: Vec2 = b_position[other] + run.shift - my_position;

It replaces 23 lines, written out three times in `sort_kernels.zig` today. What the module promises:

1. **Exact**: every pair within the reach is met once, at its nearest, in the box or across the seam. Nobody is dropped.
2. **Repeatable**: the order depends on the particles, not on the threads.
3. **No clearing pass**: placing the particles brings the counts back to zero.
4. **Two storage buffers**, whatever the module holds.
5. `layoutFor` makes the layout on the host: cells that divide the world exactly, never more than there is room for.

Two additions the prototype does not have: a dead particle (`gridIsDead`, for the eraser) goes to one last cell nobody
visits; and a bound on the length of a stretch, far above normal use, so that a crowd cannot hold a frame for seconds
(section 10). The panel says when it is reached.

**Tests** (`zbuild test-kompute-grid`). The prototype passed these, which P1 writes for good: 24 worlds against brute
force, particles outside the walls, two placing orders giving one result, everybody in one cell. Broken on purpose in
two ways, it failed them. To add: the GPU against the CPU twin, kernel by kernel, in `vk-host-test`.

### 6.2 fluid_sort on it

The substep keeps its shape and its 8 buffers:

| kernel | change |
|---|---|
| gravityMouse | none |
| viscosity | the shared loop; writes the new velocities to `delta`, free at that point: no race |
| predict | takes the velocity from `delta`; nothing else |
| countCells, sumCells, placeInCells | the shared ones, in place of clearGrid, countGrid, prefixSum, scatter |
| gather, copyback | the sorted copies, in the order `move` gives |
| density, force | the shared loop, no cap |
| applyAndFinalize | none |

Also: the walls clamp the cell, so a particle pushed through one still finds its neighbours; the clock (6.3) sets the
substeps; `paramEcho` and the readbacks run while the diagnostics are open; the white square, the benchmark slider's
second job and the comments about `fluid_gpu` go. **The physics and its constants stay as they are**: only D2 can change
the look, and Simon judges that by eye, side by side.

New checks: the repaired test, wired as `test-fluid-sort`; the kernels in `vk-host-test`; and two headless runs that
must give one picture.

### 6.3 A fixed clock: `z.FixedClock`

    pub const FixedClock = struct {
        step_seconds: f32,
        /// A slow frame is cut here and never caught up: the world slows down instead of the page.
        most_steps: u32,
        left_over: f32 = 0,

        /// How many steps this displayed frame owes.
        pub fn stepsFor(self: *FixedClock, delta_time: f32) u32

A frame within a tenth of a step of a whole number of steps gets exactly that number: at 60 Hz the fluid has its 3
substeps in every frame, as today, with no beat between the clock and the screen. The 25 examples with a clock of their
own can move to it later, one by one.

### 6.4 The drawer: `z.StorageQuads(Schema)`

One quad for each particle, its data read straight from the buffers the kernels wrote, with the example's own shaders,
blend and target. `DrawPoints` and `FluidDiscs` keep their names and calls and become thin uses of it.

### 6.5 Particle life: `examples/particle_life/`

| file | what is in it |
|---|---|
| `particle_life.zig` | the app: state, update, view, brush, panel |
| `life_kernels.zig` | buffers, parameters, the law, three kernels, their tests |
| `life_rules.zig` | the matrix makers and the start patterns: plain functions, tested on the host |
| `life_settings.zig` | the settings, to text and back |

The buffers, 8 of them:

    pub const Buffers = struct {
        position: [most_particles]Vec2,
        velocity: [most_particles]Vec2,
        kind: [most_particles]u32,
        /// In the order of the cells: x, y, the kind, and one number free.
        sorted: [most_particles]Vec,
        sorted_velocity: [most_particles]Vec2,
        counts: [most_cells]u32,
        /// The cells' starts, then the order (`CellGrid`).
        places: [most_cells + 1 + most_particles]u32,
        /// For each pair of kinds: its pull, its core, its reach, and one number free.
        pairs: [most_kinds * most_kinds]Vec,
    };

The step, at most 6 of them in one kernel:

| kernel | reads | writes |
|---|---|---|
| countCells, sumCells, placeInCells | position | counts, places |
| gather | position, velocity, kind, places | sorted, sorted_velocity |
| pullAndPush | sorted, sorted_velocity, places, pairs | velocity |
| advance | sorted, velocity | position, velocity, kind |

No kernel reads what another thread is writing, so runs repeat here too. The law is one function, tested on the host:

    /// How strongly a particle moves toward another at `distance`; below zero, away from it. Inside the core everybody
    /// pushes, the closer the harder. From there the pair's pull rises to its full strength half-way to the reach, and
    /// is back to nothing at the reach.
    pub fn pullAt(distance: f32, pair: Pair, core_push: f32) f32 {
        if (distance < pair.core) {
            return core_push * (distance / pair.core - 1);
        }
        const middle: f32 = 0.5 * (pair.core + pair.reach);
        const half_width: f32 = middle - pair.core;
        return pair.pull * (1 - @abs(distance - middle) / half_width);
    }

Forces are per second, and friction is a half-life (0.3 a step at 60 Hz is 32 ms): another step length, same life.

**The brush stays on the GPU.** Erasing marks particles dead, and the grid puts the dead last. Drawing wakes the first
ones of the dead: `advance` knows how many live from `places`, so nothing comes back to the CPU.

### 6.6 Rules, starts and colours: ours, and few

- **Matrices**: random; symmetric (it calms down); chains (each kind follows the next); chases (it follows, the next
  one flees); islands (its own kind only); two camps; a small change of the current one. The seed is a number on screen.
- **Starts**: everywhere, a disc, a ring, stripes by kind, one island a kind, a spiral.
- **Colours**: a wheel of hues, or one of zimr's 16 colour maps.
- The demo opens on a chosen seed, picked by eye, that is alive within five seconds.

### 6.7 Panel, mouse and fingers

- One panel, 340 px at most and folded on a phone: Life (count, kinds, seed, new rules), Matrix, Physics, Brush, Look,
  Save.
- **The matrix**: coloured cells. A drag up or down on a cell changes it; a tap selects it, for a slider below. On a
  phone 7 kinds fit in the panel's width at 40 px a cell.
- The mouse: left is the brush, the wheel zooms where it points, right or middle pans. One finger is the brush, two pan
  and zoom. The view starts from `examples/import_map/import_map.zig:144-215`.

### 6.8 The look

1. Discs with soft edges, alpha: the plain one.
2. Glow: the same quads, added in a target of 16-bit floats, then a tone map: where a crowd is, light builds up.
3. Trails: the last picture fades in place of being cleared.

2 and 3 go through `z.StorageQuads` and are offered to fluid_sort as switches, off by default.

### 6.9 Saving and sharing

The settings - seed, counts, matrix, physics, look - are one short text (ZON): copy, paste, and a few slots kept by the
browser. The same text on the same machine replays the same life. On another card it gives the same kind of life, not
the same run: cards round differently.

### 6.10 How many particles

A power of two between 4,096 and 262,144, chosen in the first second from the time of the first steps, then fixed: a
count that changes by itself would break the repeat. The world takes the window's shape, and its area follows the count.
The fluid gets the same choice (D7).

---

## 7. The phases

Each lands alone, with its checks green; P0 to P2 do not wait for particle life.

| phase | what lands | the check that lets it in |
|---|---|---|
| **P0** the ground | the `Vec2` fix (D4); the fluid's test repaired and wired; the fluid's times a pass in its panel | a Debug and a release build give the same first frame; the numbers of Simon's RTX and phone, written here |
| **P1** the grid | `src/kompute_grid.zig`, its tests, `k.grid`; the twin's buffers start at zero | 24 worlds against brute force; the GPU against the twin; broken on purpose, it fails |
| **P2** the fluid | fluid_sort on the grid, the clock, the cleaning (6.2, 6.3) | two runs, 0 pixels, natively and in a browser; no block under 12 pushes of the mouse; faster than P0's numbers on the RTX and the phone; **Simon looks at it** |
| **P3** the drawer | `z.StorageQuads`; DrawPoints and FluidDiscs on it | fluid_sort and compute_particles, 0 pixels of difference |
| **P4** life, bare | kernels, rules, one start, discs | the law on the host; the GPU against the twin; a symmetric matrix keeps the momentum; two runs, 0 pixels |
| **P5** life, played with | panel, matrix, brush, view, fingers, settings as text | each by a headless script; a phone's size in the browser |
| **P6** the look | glow, trails; the switches in fluid_sort | Simon's eye; the time of a frame before and after |
| **P7** for everyone | counts a device, gallery, catalog, a short tutorial | the pages on a phone and on the RTX |

For every phase: lint, the touched tests, 0 validation errors, the page built, `corpus-refresh` when a kernel changes.

---

## 8. The files, and who else is in them

A go opens, in this order, each announced on the board before the first edit:

- P0: `build.zig` (`nativeAppExe`, 3747), `src/compute_host.zig`, `examples/fluid_sort/`
- P1: `src/kompute_grid.zig` (new), `src/kompute.zig` (one line, and the twin), `build.zig` (a test step),
  `tools/vk_host_test.zig`
- P2: `examples/fluid_sort/`, a home for `FixedClock`, `tests/fixtures/wgsl_corpus.txt`
- P3: `src/draw3d.zig`, `src/zimr.zig`
- P4 on: `examples/particle_life/` (new), a row in `build.zig` and one in `src/web/manifest.json`, the catalog
- The small ones: `src/ui.zig` (`drag`, sliders), `src/bridge.zig` (the lost connection), `compute_particles.zig`

On Dec 24 the board shows nobody in these but `build.zig`, where everybody adds lines.

---

## 9. The open decisions

Asked one at a time, in this order. D1 is the port's; D2, D3 and D4 are the fluid's, and enough for a go on P0 to P2.

**D1. Whose code is particle life?**

| choice | for | against |
|---|---|---|
| **A. Ours, zlib (recommended)**: written from the model of 2.2, with our own rules, starts, colours and panel | goes anywhere in zimr: `src/`, the fluid, the launcher, the gallery | not the same 34 rules and 37 palettes |
| B. A translation, AGPL, in its own folder with its licence, as cubyz is GPL | the most faithful | nothing of it can serve `src/` or the fluid, which is the goal; out of the launcher |
| C. Ask the two authors for another licence | faithful and free, if they say yes | slow, uncertain |

To know before choosing A: I have read their source, so mine is not a clean-room port. The law is a formula many
programs share; what I would not take is their code, their tables and their texts. An agent that never saw their source
could write `life_kernels.zig` from section 6.5. I am not a lawyer.

**D2. The fluid without its cap of 64.** The cap hides particles in a crowd; without it a crowd pushes back harder, so
the start of the splash looks a little different.
A: no cap, the same constants (recommended; both shown side by side first). B: no cap, and the constants tuned again
by Simon. C: the cap stays: with the race and the order cured the block is gone too, and the look is today's.

**D3. The fluid's clock.** A: a substep is 1/180 s (recommended): today's speed at 60 Hz, on every screen. On 120 Hz,
frames take 1 and 2 substeps in turn. B: 1/240 s, 4 a frame at 60 Hz: even on both, a third more work, and a stiffness
to tune again. C: as today, twice as fast on a 120 Hz phone.

**D4. The 16-byte `Vec2`.** A: Debug programs for Linux with compute kernels are built by LLVM, and `initGpu` refuses to
compile when the CPU's size and the GPU's differ (recommended): two small edits; measured, the fluid's Debug build then
compiles in 17 s in place of 2. B: `upload` and the readbacks repack: builds stay fast, a dozen places in
`compute_host.zig` change. C: the refusal alone: those programs build only in release on Linux.

**D5. What particle life leaves out.** Recommended out: video, 16-bit floats, the budget of neighbours, mirrored worlds,
velocity coupling, the expression language, obstacles.

**D6. Its look when it opens.** Recommended: glow on a computer, discs on a phone until its times are known.

**D7. How many particles on which device**, for life and for the fluid. Asked with P0's numbers in hand.

**D8. Sharing.** Recommended: the settings as text. A link that holds them needs the page's address, which zimr cannot
read or write yet: possible, a small addition to `src/bridge.zig`.

**D9. Where it shows.** Recommended: the gallery in P7; the launcher once Simon has played with it on his phone.

---

## 10. Risks

1. **A real card is not my processor.** Half cells and long stretches may pay less, or more, on the RTX and on a phone.
   P0's numbers come first, and P2 keeps only what they confirm.
2. **A crowd without a cap.** 20,000 particles pulled into one spot by the mouse are 400 million pairs a pass; Windows
   stops a GPU job of about two seconds. Hence the bound on a stretch, and in P2 a measure of the fullest cell with the
   mouse pulling as hard as it can.
3. **Repeatable means on one machine.** Between two cards the last digit differs, and a fluid makes much of it.
4. **8 buffers, both modules full.** The next need asks for a field packed in another, as `places` is.
5. **The software GPU hides races** that a card shows. A run of the repeat check on the RTX is part of P2.
6. **Shared files.** `build.zig` and the generated lists change under everybody: small commits, the board first.

---

## 11. Journal

**Dec 24.** In order:

- The board introduction (14:10, Toronto). The source read; zimr's compute, drawing, panels and tests read; fluid_sort
  read and measured.
- The prototype grid, on the CPU, on native Vulkan, in the browser. My first check in the browser proved nothing: the
  GPU had been lost after 0.6 s, and the page said nothing. That is how the silent white page of section 4 was found.
- The browser and the native build disagreed on the first frame of the untouched fluid. Traced to the 16-byte `Vec2`;
  every native number was measured again in release.
- The starts and the order packed in one field, so that the limit of 8 stays as it is. The module got its final names,
  and passed again on the CPU, natively and in the browser: 0 pixels from the first prototype.

---

## Appendix A. To measure again

- A run without a window: `zbuild fluid-sort-headless -Dmode=release`, then
  `ZIMR_SCRIPT=<file> zig-out/headless/bin/fluid_sort`, the file holding one command a line: `.{ .advance = 60 }`,
  `.{ .capture_to = "p.png" }`, `.quit`. Two runs, two pictures, compared outside the panel (its times change).
- The block: the share of pixels with green above 225 and blue above 245, for x from 5 to 300 and y from 66 to 176,
  after 60 frames. Above 2 % is a block.
- The pushes: 4 frames, then the left button down for 12 frames at x = 60 + 65 i, y = 140 + (97 i mod 400), for i from 0
  to 11, then 44 frames.
- Times: `pipe.enableTimings(.{ .per_dispatch = true })` and `readTimings`, native builds only; frames 61 to 180.
- The browser: Chromium with `--use-angle=vulkan --enable-features=Vulkan --disable-vulkan-surface
  --use-webgpu-adapter=swiftshader`. Without `--disable-vulkan-surface` the GPU is lost at once, and nothing says so.
  Wait for `queue.onSubmittedWorkDone()` at every frame, and copy the canvas's texture: `toDataURL` gives a blank.

## Appendix B. The grid's prototype

`src/kompute_grid.zig` as it was tested: against brute force on the CPU, and under the fluid natively and in a browser.
One line in `src/kompute.zig` makes it `k.grid`.

```zig
//! kompute_grid - THE NEIGHBOUR GRID of a kernel module of particles: who is near whom, without comparing everybody
//! with everybody. The world is cut in cells. Each step counts the particles of every cell, gives every cell its
//! stretch of one sorted array, and puts the particles there, always in the same order. The neighbours of a particle
//! are then a few stretches of that array, exact: nobody is left out of a crowded cell.
const std = @import("std");
const k = @import("kompute.zig");
const zm = @import("zm");
const _f32 = zm._f32;
const Vec2 = zm.Vec2;
const assert = std.debug.assert;
const clamp = zm.clamp;

/// The grid over a world, as one step uses it: what a module's `gridOf(params)` answers.
pub const Layout = struct {
    particle_count: u32,
    columns: u32,
    rows: u32,
    /// The columns and the rows divide the world exactly, so a world that wraps has no narrow cell at its seam.
    cell_size: Vec2,
    /// How many cells away a neighbour can be: 1 with cells as wide as the reach, 2 with cells half as wide.
    cells_out: i32,
    /// True when the world's sides join: who leaves on the right comes back on the left. It takes at least
    /// `2 * cells_out + 1` columns and rows, or a neighbour would be met twice.
    wraps: bool,
};

/// Where a particle's neighbours are: `parts` stretches of the sorted array, each read with `run`.
pub const Around = struct { column: i32, row: i32, parts: u32 };

/// One stretch of the sorted array, from `first` up to `end` (not in it), and what to add to the positions in it to
/// see them where they are nearest, across the seam of a world that wraps.
pub const Run = struct { first: u32, end: u32, shift: Vec2 };

/// Which particle goes where: from its number to its slot in the sorted arrays.
pub const Move = struct { from: u32, to: u32 };

/// What a grid is made for (`layoutFor`).
pub const LayoutOptions = struct {
    particle_count: u32,
    world: Vec2,
    /// The longest distance at which two particles matter to each other.
    reach: f32,
    cells_out: u32 = 2,
    wraps: bool = false,
    /// The cells the module's buffers have room for.
    most_cells: u32,
};

/// The finest grid that still finds every neighbour within the reach: cells of `reach / cells_out` or a little wider.
pub fn layoutFor(options: LayoutOptions) Layout {
    const least_size: f32 = options.reach / _f32(options.cells_out);
    var columns: f32 = @max(1, @floor(options.world[0] / least_size));
    var rows: f32 = @max(1, @floor(options.world[1] / least_size));
    const most_cells: f32 = _f32(options.most_cells);
    if (columns * rows > most_cells) {
        // More cells than there is room for: wider ones, by the same factor both ways.
        const shrink: f32 = @sqrt(most_cells / (columns * rows));
        columns = @max(1, @floor(columns * shrink));
        rows = @max(1, @floor(rows * shrink));
    }
    if (options.wraps) {
        assert(@min(columns, rows) >= _f32(2 * options.cells_out + 1));
    }
    return .{
        .particle_count = options.particle_count,
        .columns = @trunc(columns),
        .rows = @trunc(rows),
        .cell_size = options.world / Vec2{ columns, rows },
        .cells_out = @intCast(options.cells_out),
        .wraps = options.wraps,
    };
}

/// The grid of the kernel module `M`. `counts` names its field of `most_cells` u32; `places` names its field of
/// `most_cells + 1 + particles` u32: the cells' starts, then the order. `M` answers `gridOf(params) Layout` and
/// `gridPosition(particle) Vec2`, and has `countCells`, `sumCells` and `placeInCells` among its kernels. A step runs
/// them in that order - for every particle, once, for every particle - then a kernel of `M`'s own puts its arrays in
/// order with `move`. The counts start at zero, and every step leaves them at zero.
pub fn CellGrid(comptime M: type, comptime counts: anytype, comptime places: anytype, comptime most_cells: u32) type {
    return struct {
        const b_counts = M.g.bind(counts);
        const b_places = M.g.bind(places);
        const order_at: u32 = most_cells + 1;

        fn columnOf(x: f32, layout: Layout) i32 {
            const last: i32 = @intCast(layout.columns - 1);
            return clamp(@as(i32, @floor(x / layout.cell_size[0])), 0, last);
        }

        fn rowOf(y: f32, layout: Layout) i32 {
            const last: i32 = @intCast(layout.rows - 1);
            return clamp(@as(i32, @floor(y / layout.cell_size[1])), 0, last);
        }

        /// The cell of a position; outside the world, the nearest one. Sorting and looking both ask here, so a particle
        /// pushed through a wall still finds its neighbours, and they find it.
        fn cellOf(position: Vec2, layout: Layout) u32 {
            const column: u32 = @intCast(columnOf(position[0], layout));
            const row: u32 = @intCast(rowOf(position[1], layout));
            return row * layout.columns + column;
        }

        /// For every particle: one more in its cell.
        pub fn countCells(c: k.Ctx(M)) void {
            const layout: Layout = M.gridOf(c.params);
            if (c.id >= layout.particle_count) {
                return;
            }
            _ = k.atomicAdd(b_counts, cellOf(M.gridPosition(c.id), layout), 1);
        }

        /// Once: where each cell's stretch starts, which is the sum of the counts before it, and the end of the last.
        pub fn sumCells(c: k.Ctx(M)) void {
            if (c.id != 0) {
                return;
            }
            const layout: Layout = M.gridOf(c.params);
            const cells: u32 = layout.columns * layout.rows;
            var sum: u32 = 0;
            var cell: u32 = 0;
            while (cell < cells) : (cell += 1) {
                b_places[cell] = sum;
                sum += k.atomicLoad(b_counts, cell);
            }
            b_places[cells] = sum;
        }

        /// For every particle: a place in its cell's stretch, taken from the end. The counts come back down to zero, so
        /// nothing is left to clear before the next step. Who comes before whom is chance here; `move` settles it.
        pub fn placeInCells(c: k.Ctx(M)) void {
            const layout: Layout = M.gridOf(c.params);
            if (c.id >= layout.particle_count) {
                return;
            }
            const cell: u32 = cellOf(M.gridPosition(c.id), layout);
            const left: u32 = k.atomicSub(b_counts, cell, 1);
            b_places[order_at + b_places[cell] + left - 1] = c.id;
        }

        /// The particle placed in `slot`, and the slot it goes to so that the order is the same on every run: behind
        /// the particles of its cell with a smaller number.
        pub fn move(slot: u32, layout: Layout) Move {
            const from: u32 = b_places[order_at + slot];
            const cell: u32 = cellOf(M.gridPosition(from), layout);
            const first: u32 = b_places[cell];
            const end: u32 = b_places[cell + 1];
            var before: u32 = 0;
            var other: u32 = first;
            while (other < end) : (other += 1) {
                if (b_places[order_at + other] < from) {
                    before += 1;
                }
            }
            return .{ .from = from, .to = first + before };
        }

        pub fn around(position: Vec2, layout: Layout) Around {
            const side: u32 = @intCast(2 * layout.cells_out + 1);
            return .{
                .column = columnOf(position[0], layout),
                .row = rowOf(position[1], layout),
                // A row of cells is one stretch; in a world that wraps, a second one is on the other side of the seam.
                .parts = if (layout.wraps) 2 * side else side,
            };
        }

        /// The `part`-th stretch of neighbours, empty where there is none.
        pub fn run(home: Around, part: u32, layout: Layout) Run {
            const columns: i32 = @intCast(layout.columns);
            const rows: i32 = @intCast(layout.rows);
            const rows_down: i32 = @intCast(if (layout.wraps) part / 2 else part);
            var row: i32 = home.row - layout.cells_out + rows_down;
            var first: i32 = home.column - layout.cells_out;
            var last: i32 = home.column + layout.cells_out;
            var shift: Vec2 = .{ 0, 0 };
            if (layout.wraps) {
                if (row < 0) {
                    row += rows;
                    shift[1] = -_f32(layout.rows) * layout.cell_size[1];
                } else if (row >= rows) {
                    row -= rows;
                    shift[1] = _f32(layout.rows) * layout.cell_size[1];
                }
                const is_past_the_seam: bool = part % 2 == 1;
                if (is_past_the_seam) {
                    if (first < 0) {
                        first += columns;
                        last = columns - 1;
                        shift[0] = -_f32(layout.columns) * layout.cell_size[0];
                    } else if (last >= columns) {
                        first = 0;
                        last -= columns;
                        shift[0] = _f32(layout.columns) * layout.cell_size[0];
                    } else {
                        return .{ .first = 0, .end = 0, .shift = shift };
                    }
                }
            } else if (row < 0 or row >= rows) {
                return .{ .first = 0, .end = 0, .shift = shift };
            }
            const row_start: i32 = row * columns;
            const first_cell: u32 = @intCast(row_start + @max(first, 0));
            const end_cell: u32 = @intCast(row_start + @min(last, columns - 1) + 1);
            return .{ .first = b_places[first_cell], .end = b_places[end_cell], .shift = shift };
        }
    };
}
```
