# particle life - one neighbour grid for every particle demo, and a better fluid_sort

**Status: GO (Simon, Dec 24).** In his words, in order: "Study deeply particle life [...] make a detailed plan for
porting it in idiomatic zig in zimr"; "The goal of making this demos is to improve zimr and the other demos. Especially
the fluid gpu sort demo"; "The port does not have to be faithful. We want it simple, zig idiomatic, more powerful and
performant. We want to integrate deeply into zimr when it makes sense"; "Finalise the plan and start implementing. Write
a nice tutorial alongside, in the style of the raytracing tutorial".

**So**: particle life is ours, written for zimr, under zimr's own licence. The pieces it shares with other demos go in
`src/`, and fluid_sort moves onto them. Section 9 lists what was decided, by whom; section 11 is the journal.

**Built** (Dec 24): P0 to P6, in main since bb71d92e. Section 6 describes what is there now. The tutorial came after
them, on the branch, and with it the launcher's and the readme's part. What is left: Simon's look at the fluid and the
life, and the numbers of his RTX and his phone.

By Eliot, cloud agent, branch `claude/busy-hypatia-2l4kza`. Line numbers are main's at b829677c. Every claim says how it
is known: **measured** (I ran it), **read** (in the code), **idea** (neither yet).

---

## 1. In short

**Particle life and fluid_sort are the same program up to the force**: put the particles in cells, visit the
neighbours, move. zimr had that first half written four times. This plan writes it once (`k.grid`, in
`src/kompute.zig`), with tests, moves fluid_sort onto it, and only then builds particle life on the same module.

A prototype of the module worked on the CPU, on native Vulkan and in a browser, inside today's limit of 8 storage
buffers. What it did for the fluid, measured on a software GPU (section 3):

| fluid_sort | today | on the shared grid |
|---|---|---|
| two identical runs, after 60 frames | 93 % of the pixels differ | none differs |
| the same in a browser, after 24 frames | 78 % differ | none differs |
| a dense block stuck in the top-left corner | 11 runs of 36 | 0 of 12 |
| time of a frame's passes | 83.5 ms | 61.9 ms (-26 %) |

Milliseconds on a software GPU say how the work is shared out, not how fast a real card is. The version that was built
does a little better: a step takes 19.5 ms, and took 28.1 (-31 %).

Bugs found on the way, all in zimr as it is today (sections 3.5 and 4):

1. **A native Debug build on Linux starts the fluid with half its particles in a corner**: Zig's own x86-64 backend
   stores a `Vec2` in 16 bytes, and the GPU reads 8. The headless check passes all the same, with 0 validation errors.
2. The fluid's viscosity reads velocities that other threads are writing.
3. The fluid runs twice as fast on a 120 Hz screen.
4. The fluid's only test does not compile, and no build step runs it.
5. `Ui.drag` jumps to a wrong value on the press, without any movement.
6. A page whose GPU connection is cut goes white without a word.

**The order**: the ground and the grid first (P0, P1), then the fluid on it (P2), then particle life (P3 to P6). Every
phase writes its chapter of the tutorial while the reasons are fresh.

---

## 2. Particle life, studied

### 2.1 The source

`par-particle-life` v0.4.0 (commit 07105d4): 18,590 lines of Rust and WGSL on wgpu and egui, for the desktop only.
Licence AGPL-3.0-or-later; it derives from SandboxScience, AGPL too. It was read, not run, and nothing of it is copied:
no code, no table, no text. The idea is older than both - Jeffrey Ventrella's Clusters, then Tom Mohr's Particle Life -
and a law of motion is nobody's property. The rules, the starts, the colours and the shaders here are our own.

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
| 34 matrix makers, each a function with its own two loops | one function of a seed and three sliders (6.6) |
| egui | zimr's own port of Dear ImGui (`src/ui.zig`) |
| serde and JSON files | `std.zon`, as text one can paste |
| 37 palettes | a wheel of hues, turned by one slider |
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
| 20,000 particles, on a phone as on a desktop | read | later, D7 |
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

### 6.1 The grid: `k.grid`, a section of `src/kompute.zig`

A module of particles gives its grid two fields and two functions, and lists three kernels more:

    const cells = k.grid.CellGrid(@This(), .counts, .places, most_cells);
    pub const countCells = cells.countCells;
    pub const sumCells = cells.sumCells;
    pub const placeInCells = cells.placeInCells;

    pub fn gridOf() k.grid.Layout { ... }
    pub fn gridPosition(particle: u32) Vec2 { return b_ahead[particle]; }

A loop over neighbours is then the same five lines in every kernel, for walls and for a world that wraps:

    var near: cells.Near = cells.near(position, gridOf());
    while (near.next()) |stretch| {
        var other: u32 = stretch.first;
        while (other < stretch.end) : (other += 1) {
            const toward: Vec2 = b_sorted[other] + stretch.shift - position;

It replaces 23 lines, written out three times in the fluid before. What the module promises:

1. **Exact**: every pair within the reach is met once, at its nearest, in the box or across the seam. Nobody is dropped.
2. **Repeatable**: the order depends on the particles, not on the threads.
3. **No clearing pass**: placing the particles brings the counts back to zero.
4. **Two storage buffers**, whatever the module holds.
5. `layoutFor` makes the layout: cells that divide the world exactly, never more than there is room for. A module whose
   world never changes calls it while compiling, and has the grid as a constant.

`sumCells` is one thread, and a GPU's thread waits long for what it reads: it asks for 64 counts at a time.

A row of cells is **cut to the reach**: how far off the row begins says how far along it the circle still comes, for one
square root a row. In an even crowd, a particle looks at 5.39 of the ground instead of 6.25, 14 % less, and in a room
at 10.5 of the space instead of 15.6, 33 % less (**computed**, by the code's own rule).

The module is written once for any kind of place (`GridIn`): `k.grid` is the one for a flat world, with `Vec2`, and
`k.room_grid` the one for a room, with `Vec`.

It is a section of `kompute.zig`, not a file beside it, because the two would import each other (`dag-check`).

**Tests** (`zbuild test-kompute`): worlds against brute force, with walls and without; particles outside the walls; two
placing orders giving one result; everybody in one cell. On the device, kernel by kernel, against the CPU
(`zbuild vk-host-test`).

### 6.2 fluid_sort on it

Twelve kernels became eight, with the same eight buffers:

| kernel | what it does |
|---|---|
| accelerate | gravity and the pointer |
| viscosity | the velocities, read as the last step left them, and where each particle is headed: `ahead`. No race |
| countCells, sumCells, placeInCells, gather | the shared grid, over `ahead` |
| density | how crowded each particle is; no cap |
| pressure | the pushes, the walls, and the velocity that really came of it |

There is no copy back at the end: the particles are written where the grid put them, and stay there.

**The physics and its constants stay as they were**: only D2 can change the look, and Simon judges that by eye, side by
side. The two files go from 1,662 lines to about 720, tests apart.

Its checks: `test-fluid-sort` (each kernel against a look at everybody, and the threads run backwards against forwards);
its kernels on the device against the CPU; two runs, 0 pixels, natively and in a browser.

**It can shine**: a switch, off by default, draws the particles as lights on the canvas of 6.8, and they add up to one
smooth body of water.

### 6.3 Two clocks: `z.FixedClock` and `z.FastestClock`

**A world with a right speed**, such as water:

    clock: z.FixedClock = .{ .step_seconds = 1.0 / 180.0, .most_steps = 4 },
    ...
    for (0..s.clock.stepsFor(f.time.delta_time)) |_| {

A frame within a tenth of a step of a whole number of steps gets exactly that number, so there is no beat between the
clock and the screen. `left_over` is what a drawing needs to show the moment between two steps. The 25 examples with a
clock of their own can move to it later, one by one. `z.Pace`, beside it, counts frames and steps a second.

**A world without one**, such as a life (`src/fastest_clock.zig`):

    clock: z.FastestClock = .{},
    ...
    for (0..s.clock.stepsFor(f.time.raw_delta_time)) |_| {

As many steps a frame as the machine can take at 60 frames a second, from 1 to `most_steps` (64). It looks at one thing,
when the frames come: a page is not told how long the kernels took. It doubles the steps until the frames are two and a
half behind, takes eight tenths of what would have fit, and tries a sixteenth more after 2 seconds, then 4, 8, and at
most 120. A headless run always takes one step, so that every run is the same run. The time it wants is the raw one: in
`delta_time`, late frames are smoothed away. A trail then has to fade in the world's time (`LightCanvas.Look.seconds`),
or 32 steps a frame drown in it.

### 6.4 The drawer and the view

`z.DrawStorage(io)` (`src/draw3d.zig`): shapes whose corners come straight from the buffers the kernels wrote, with any
shaders, blend and target. `io` is the shader's own interface file: its `Ubo` is what `draw` takes, and its `Storage`
names the buffers. `DrawPoints`, `FluidDiscs` and `DrawComputeImage` each repeated the same hundred lines around their
own shaders; they are thin uses of it now.

`zm.Camera2D` gained `fitting` (a whole world in the window's middle), `zoomAbout` (what is under the finger stays under
it) and `slide`.

### 6.5 Particle life: `examples/particle_life/`

| file | what is in it |
|---|---|
| `particle_life.zig` | the app: state, view, brush, panel, picture |
| `life_kernels.zig` | the buffers, the parameters, the law, two kernels beside the grid's three |
| `life_kernels_tests.zig` | each kernel against a look at everybody |
| `life_rules.zig` | the rules from a seed and three sliders: plain functions |
| `life_settings.zig` | the physics, the look, and a life as a line of text |
| `shaders/` | one vertex and one fragment shader for the lights |

**Lengths are in reaches, times in seconds.** 1 is the longest distance at which two particles matter. The world is as
big as its particles ask for: its area is `count * pi / neighbours`. So more particles are more world with the same life
in it, never another physics, and "neighbours" is the one slider of density.

Seven buffers of the eight allowed: `bodies` (place and kind, what the lights are drawn from) and `velocity`, the same
two in the order of the cells, the grid's two, and the table of pairs. The step is five kernels, each run once:

| kernel | reads | writes |
|---|---|---|
| countCells, sumCells, placeInCells | bodies | counts, places |
| gather | bodies, velocity, places | sorted, sorted_velocity |
| live | sorted, sorted_velocity, places, pairs | bodies, velocity |

`live` does the rest at once: the pulls of the neighbours, the brush, friction, the move. No kernel reads what another
thread is writing, so runs repeat here too. And it writes the particles in the order of the cells: neighbours in the
world stay neighbours in memory, which is most of the speed.

The law is one function, `pullAt(distance, pair, core_push)`, without a branch: inside the core everybody pushes, the
closer the harder; from there the pair's pull rises to its full strength half-way to the reach, and is back to nothing
at the reach. A pair is packed for it (`packPair`) so that the loop that asks it a billion times a second divides
nothing.

The sum of the pulls is divided by the neighbours a particle normally has, so the sliders keep their meaning at any
density. Forces are per second, and friction is a half-life (32 ms): another step length, same life.

**A hard core is beauty and speed at once** (measured, 5 seeds, 6,000 particles, 14 s). With a weak one crowds collapse
into white blobs, and every particle in them has thousands of neighbours:

| core push | 2 | 5 | **10** | 20 |
|---|---|---|---|---|
| neighbours, mean over the particles, worst seed | 2,191 | 1,337 | **607** | 287 |
| the most one particle has, worst seed | 3,689 | 2,533 | **1,481** | 505 |

At 10 to 20 one still sees every particle of a cell: striped worms, cells with a skin and a nucleus. 12 is the default.

**The brush** pulls, pushes, stirs, or paints: whoever is under it takes the chosen kind. It never makes or removes a
particle, so nothing comes back to the CPU and no slot is ever empty.

### 6.6 The rules: a seed and three sliders

No list of recipes. A pair of kinds draws its numbers from the seed, and three sliders say what to do with them:

| slider | at 0 | at 1 |
|---|---|---|
| **chase** | the two agree: crystals, cells at rest | one follows, the other flees: a churning soup |
| **kinship** | a kind is to itself as to any other | it gathers with its own |
| **variety** | every pair has the same reach and core | each pair has its own |

`chase` is an angle: it turns from what two kinds agree on to what they disagree on, so the pulls stay as strong all
the way. At 0 a world falls asleep, at 1 nothing holds together, and creatures that live and move are between about 0.33
and 0.6. The demo opens at 0.45 with six kinds, on seed 5, picked by eye from 24.

- "New rules" goes to the next of twelve lively seeds, and "<" beside it to the one before (6.12). "<" and ">" in the
  panel's last part go through all the seeds there are, one by one. The seed is told on the picture, so a good one can
  be told to a friend. The numbers come from `zm.hash32`, the same on every machine.
- The table can be changed by hand, pair by pair. A change lies over the seed's table, so the sliders go on acting on
  all the other pairs.
- Everybody starts at a random place. Painting makes any other start.

### 6.7 Bar, panel, mouse and fingers

Simon, Dec 25: "Make the ui better. Maybe reset and newrules buttons at the top. Think about what is the most useful and
make it more accessible". So everything has its place by how often one wants it, in both worlds alike
(`life_panel.zig`):

| how often | what | where |
|---|---|---|
| all the time | another world, the one before, the same from its beginning, a pause | the bar at the top |
| now and then | the brush or the dust, the speed, how many, chase and kinship | the panel, `play` |
| now and then | who likes whom | `likes` |
| seldom | the look, variety and the physics | `look`, `laws` |
| once | copy, paste, all as at first, any seed there is, the times | `more` |

- **The bar** is always there: the panel's sign, "<", **new rules**, reset, pause. All five fit in 340 pixels, and on a
  phone they are 44 high. The world's number and the frame rate are words on the picture itself, under the bar or beside
  it, with a line that says what a finger does here, until one has done it.
- **The panel** is closed at first. It is beside the life in a wide window, under it in a high one, and never takes more
  than 0.55 of that, or 345 pixels. It shows one part, and is no higher than the part asks for. In a high window the
  parts' names are at the very bottom, where the thumbs are. They leave the corner free in which a page has its
  fullscreen button.
- **A line of words** under the rows says what the thing one touches does: "one goes after, the other flees". A finger
  cannot hover, and a name like "kinship" says nothing to somebody new. The words stand beside the two ends of each
  number's range, in the settings of both worlds, and more than 34 letters do not compile: a narrow phone has no room
  for them. The launcher's pill, which lay over every part's last slider, lies over just this line now.
- The speed and the number of particles are rows of buttons: a finger cannot set a slider that goes from 1 to 64, or
  from 4 thousand to 256.
- Other rules, and a new start, end a pause. With it, one would see nothing of them, and think the button broken.
- **The table**: a row for each kind, a disc for who it likes, a ring for who it flees, larger for more. A press picks a
  pair, a drag changes it. The pair is told beside the table in words, and three sliders under it have its numbers.
- The mouse: left is the brush, the wheel zooms where it points, right or middle pans. One finger is the brush, two pan
  and zoom.
- **A view without edges.** The world wraps, so the vertex shader puts every particle at its copy nearest to the middle
  of the view. One draws each particle once, and pans for ever.
- The picture is drawn between two steps, so it runs smoothly on a screen faster than the steps.

### 6.8 The look: `z.LightCanvas`

Every particle is a small light, whole in its middle and gone at its rim. The lights add up on a canvas of 16-bit floats
(`src/light_canvas.zig`), where nothing is cut off at 1, and one pass makes the window's picture of it:

- **It keeps the hue.** It brings the strongest of the three colours down along a film's curve and scales the other two
  with it, so a crowd shines in its own colour. Adding and clipping, as usual, turns every crowd white; the two were
  compared side by side on the same worlds.
- **The glow** is the same light blurred five times over, down a stair of pictures each half as large, and back up. The
  two filters are Marius Bjorge's (SIGGRAPH 2015), in our own words and code; three other pairs were compared with them.
  Its price does not depend on the number of lights.
- **The trail** lets an earlier frame's light fade by half in a given time, in place of clearing it. What is shown is
  the mean of the frames held, so what stands still looks the same with any trail.
- The canvas has at most 1.5 pixels for each of the window's lengths: light is soft, and a phone's screen has three.

It is a piece of zimr, not of the demo: any drawer can add its light to it, and fluid_sort does.

To make it possible: `z.nextTextureModeRaw` goes from one offscreen picture to the next without going back to the
window's in between, and `UiHost.begin` may now come before `beginDrawing`, so an app that draws offscreen first no
longer shows its interface one frame late.

### 6.9 Saving and sharing

The settings - seed, count, sliders, the pairs changed by hand, physics, look - are one short line of text (ZON) with
only what is not as usual in it: copy, paste. Every number of a pasted text is kept within its range. The same text on
the same machine replays the same life. On another card it gives the same kind of life, not the same run: cards round
differently.

### 6.10 How many particles

As many as make the window a good sight, 45 pixels a reach: 65,536 on a large screen, 16,384 on a phone, 262,144 at
most. Simon's RTX and phone settle the defaults, for life and for the fluid. A count that changed by itself would break
the repeat, so none does.

### 6.11 The tutorial: `src/notes/tutorials/particle-life-tutorial.html`

"Particle Life on the GPU, from Scratch", in the style of the raytracer's. It opens with the room itself, live (Simon,
Dec 25: "make the tutorial about particle life start with this embeded demo. Then explain with good simple diagrams and
discuss the extreme philosophical awesomeness of this"), in the landing page's kind of box, with the landing page's
loader. Then, from easy to deep:

1. **How a ship is made**, in drawings: one ball, the table, the three things two kinds can do, a rocket.
2. **What to make of it.** Five old questions with a drawing each, and a measurement of ours wherever one can be made:
   where is the ship, what keeps it going, a hair to the side, is it alive, thirty-one numbers.
3. **How the computer does it**: a tour, without code or formulas.
4. **The full course**: every function shown as it is in the source (`tools/doc_folds.zig` copies it, so it cannot
   drift), measured tables and an API reference.

Simon, 12:28, after he had read the first version: "In the philosophical discussion there is a lot of repetition. Dont
separate the expert sections. Make it sound less ai. Mix freely intuitive and expert wordings. Dont over explain
emergence and just let the reader come up with conclusions". So, for 1 to 3:

- A thing is said once.
- An expert's word stands in the sentence that tells the thing itself, with the number of the chapter behind it as a
  link, and never in a box of its own.
- A piece ends with something seen, measured or quoted, or with something to try. What it means is for the reader.
- No sentence is there for its sound: no moral at the end, no question that answers itself. A drawing asks nothing
  either.
- Somebody who has not written it reads it once more before it goes out, and says what comes twice, what sounds like a
  machine and what tells the reader what to think.

### 6.12 Which rules make creatures: `zig build life-search`

Two blobs A and B, of a and b particles, side by side: they hold together while b x pull_AB + a x pull_BA is above 0,
and run at a speed proportional to (pull_AB - pull_BA) x a x b / (a + b). Measured with the kernels, two blobs alone: on
a line within 1.4 % of its top speed; blobs of 100 and 300 at 0.64 to 0.79 of the speed of two of 200, where the formula
says 0.75; and 300 lose the 100 they go after where it says so. What it does not say: a chaser that wants the other
nearly as much as its own kind flows around it, and the two come to rest. So a runner needs a one-sided couple, and
kinds that like their own. A test in `life_search.zig` holds the kernels to all of this. Three kinds in a ring, each
after the next, make a wheel.

In a full world that is a good guess and no more. The share of worlds with fast creatures (4,096 particles, 8 seconds to
settle, 10 or 12 watched):

| worlds | fast |
|---|---|
| seeds 1 to 200 | 12 % |
| the 48 best of 20,000 tables by their couples alone | 33 % |
| by how much the kinds like their own, alone | 46 % |
| by both (`runnerPromise`) | **65 %** |

So a table proposes and a life decides: `examples/particle_life/life_search.zig` reads 20,000 tables, lets the 200 most
promising live as plain Zig on all the cores (43 minutes of work for one), and measures how far one gets in two seconds
in the company it has, how well a motion comes back, and what a step costs. Then somebody looks. Tried and left out: a
sharper rule for couples, with the swallowing in it, foretold no better in a full world. A neural network as the judge,
and breeding, are not needed to find a dozen. With kinship under 0.2 nothing was fast, whatever the seed.

On the list (`life_rules.lively_seeds`): 5, 1757, 4093, 8846, 9297, 11816, 14, 14779, 3405, 4587, 847, 13987. 5 opens
the example and 14 is Simon's; the other ten were found, and `life-search` names them all. Each lived from three
different starts, and was fast or beat in at least two of them. After a minute all twelve were livelier than at first:
the runners at 0.9 to 3.8 reaches a second, and the wheels with a clear beat. Three that are as fast are not on it
(4977, 6686, 19603): by then nearly everybody is in one giant comet, and a step has 3.5 to 4.5 times as much to feel as
in an even world. On the list it is 1.4 to 3.1 times. They are for the usual sliders; the sliders stay where one has put
them.

---

### 6.13 The same life in a room: `examples/particle_life_3d/`

Simon, Dec 25: "make a new example particlelife3d, that brings this to 3d. For rendering it will be like a space sim,
with more passive particles more transparent, so we can see the active ships".

**What the two demos share**, as files of `particle_life`: the law and the rules (`life_rules.zig`), a life as text
(`life_settings.zig`), the panel with its bar, table and times (`life_panel.zig`, new, and the flat app is 270 lines
shorter for it). The room's own kernels and settings lie beside them (`life_kernels_3d.zig`, `life_settings_3d.zig`),
because a file belongs to one module and the launcher has both apps. The app and its two shaders are 708 lines.

**A step** is the flat world's, with `k.room_grid`. 60 neighbours, not 250: a particle then looks at 163 others in a
phone's room of 16,384, and at 242 with whole rows (**computed**).

**The picture**: who hardly moves is dust, a light that adds up. Who goes somewhere is a ball that hides what is behind
it. One premultiplied blend does both, and what decides is the particle's own smoothed speed, between 0.3 and 1 of
`ship_speed`. Each particle knows which way is out of its creature, from where its nearest are: it lights a hundred
balls as one body, and says who burns, those at the back. One draws from the back to the front, so every picture sorts
the particles into 8,192 slices, by the same grid module with a single row, in the step's own two buffers. 8 storage
buffers in all, as many as WebGPU gives.

**A top speed**, `v /= sqrt(1 + v^2 / top^2)` at every step. Without one the fastest ships went 8.7 reaches a second,
and a phone's room is 8 by 17: they crossed it in one. With weaker pulls (50 instead of 140) most rooms were still
crumbs after 24 seconds (travel 0.1 to 1.2). Film strips at 2.5, 4, 5 and 12: calm, gentle, lively, and rockets that
lose a trail of particles. It is 5.

**Three steps a frame at most**, unless one asks for more ("speed", in `play`): with as many as the machine takes, one
would not see a ship cross. That is the one place where the room does not follow Simon's "as much as 60fps allows".

**Its seeds** (`life_rules.lively_seeds_3d`): 78 worlds of 8,192 particles for 26 seconds each, by the app's own kernels
on the processor. Travel above 0.8 reaches a second: 10 of the flat world's 12 favourites, 30 of the other 54 with the
most promising tables, and 0 of 12 ordinary ones. So the theory of 6.12, which knows nothing of directions, holds in a
room. The twelve were then picked by eye among the fast ones, without those that end in one dear crowd: 8846, 4587,
847, 13987, 4114, 1757, 13666, 980, 14779, 19985, 4271, 9149.

**On real cards** (Alex, Dec 25): 960 frames on a Radeon and on an RTX without a word from the validation layer. A frame
of the room takes 4.2 ms on the first and 0.9 ms on the second. `vk-host-test` runs the room's eight kernels on whatever
card is in the machine beside their twins on the processor (`life_twins.zig`), as it does the flat world's. Not known
yet: how a phone likes it.

---

## 7. The phases

Each landed alone on Eliot's branch, with its checks green; main waits for Simon's word.

| phase | what landed | commit |
|---|---|---|
| **P0** the ground | the `Vec2` fix (D4) | 89d28d1a |
| **P1** the grid | `k.grid`, its tests | 66189920 |
| **P2** the fluid | fluid_sort on the grid, the clock, its test repaired and wired, the cleaning | 235f8480 |
| **P3** the drawer | `z.DrawStorage`; the three drawers on it | a0c9df19 |
| **P4** life, bare | kernels, rules, lights | 8ddf2f98 |
| **P5** life, played with | panel, table, brush, view, fingers, settings as text | 958a4b6e |
| **P6** the look, for everyone | `z.LightCanvas`: glow, trails, the fluid's switch | 55372481 |
| **the tutorial** | the tour, the course, 34 pictures taken by scripts | the last one |

---

## 8. The files

- New: `examples/particle_life/`, `examples/particle_life_3d/`, `src/fixed_clock.zig`, `src/light_canvas.zig`, `src/shaders/light_*.zig`,
  `examples/fluid_sort/sort_kernels_tests.zig`, `src/notes/tutorials/particle-life-tutorial.html`
- Changed: `src/kompute.zig` (the grid), `src/compute_host.zig` (the refusal of D4, `deviceField`,
  `kernelMicroseconds`), `src/draw3d.zig` (the drawer), `src/wgpu_app.zig` (offscreen passes, the interface before the
  drawing), `src/zimrmath.zig` (the camera, `hash32`, `colorWheel`, screen colours on the GPU), `tools/vk_host_test.zig`,
  `examples/fluid_sort/`, `build.zig`
- A change to `src/compute_host.zig` goes into main only with `geno-trainer-check`, `imaginer-trainer-check` and
  `test-compute_host` green on it (the leader, Dec 24).

---

## 9. The decisions

Simon settled D1 and gave the go. The others follow what this plan recommended; each is one small change away from its
other choice, and what changes a look is shown to him, side by side, before it goes to main.

| | decided | instead of |
|---|---|---|
| **D1** whose code | **ours, zlib, not faithful** (Simon, Dec 24) | a translation under AGPL, kept apart from the rest |
| **D2** the fluid's cap of 64 | no cap, the same constants: a crowd pushes back harder, so the splash starts a little differently | the cap kept: today's look, and a particle hidden from its neighbours |
| **D3** the fluid's clock | a substep is 1/180 s: today's speed at 60 Hz, on every screen | 1/240 s and new constants; or today's, twice as fast on a 120 Hz phone |
| **D4** the 16-byte `Vec2` | Debug programs for Linux with compute kernels are built by LLVM, and `initGpu` refuses to compile when the two sizes differ | repacking every upload and readback; or the refusal alone |
| **D5** left out of life | video, 16-bit floats, a budget of neighbours, mirrored worlds, velocity coupling, a language for matrices, obstacles, birth and death | |
| **D6** when it opens | glow and a short trail, on a phone too: the canvas is no larger than 1.5 pixels a length, and at 0 both cost nothing | plain discs on a phone until its times are known |
| **D7** how many | 65,536 and 16,384 on a phone, until Simon's numbers | |
| **D8** sharing | the settings as text | a link: zimr cannot read or write the page's address yet |
| **D9** where it shows | the gallery, the launcher, and a section of the readme with the life running in it (Simon, Dec 24) | the gallery alone, until he has played with it on his phone |
| **D10** steps a frame | **as many as 60 frames a second allow** (Simon, Dec 24), at most 64, and fewer by the buttons of "speed"; the fluid keeps its 180 a second, as water has a right speed | one step a frame, 60 a second on any screen |

---

## 10. Risks

1. **A real card is not my processor.** Half cells and long stretches may pay less, or more, on the RTX and on a phone.
   The panel shows the time of each kernel ("more"), so that one look on each machine settles it.
2. **A crowd without a cap.** 20,000 particles pulled into one spot by the mouse are 400 million pairs a pass; Windows
   stops a GPU job of about two seconds.
3. **Repeatable means on one machine.** Between two cards the last digit differs, and a fluid makes much of it.
4. **8 buffers.** The fluid has all 8, life 7. The next need asks for a field packed in another, as `places` is.
5. **The software GPU hides races** that a card shows. Two runs on the RTX, compared, are still to do.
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
- **The go** (Simon, 16:50, Toronto): not faithful, simple, fast, deep in zimr, with a tutorial.
- A trial of our own rules on the CPU: 40 worlds from a seed and sliders, then 20 with a harder and harder core (6.5,
  6.6), and two ways to show a crowd (6.8). Birth and death left the design with it: a brush that paints kinds does the
  same with nothing to manage.
- **P0, P1** (17:12). The twin's buffers starting at zero left the plan: the tests fill what they read.
- **P2** (17:45). A step of the fluid: 28.1 ms before, 19.5 now, on the software GPU. Nine faults planted on purpose,
  nine caught. Found on the way: a reset left the old grid in place; a change of count showed the top rows of the fluid;
  the pointer pushed the fluid through the panel. A correction to that commit's words: the old fluid took three steps a
  frame, not one, so it ran twice as fast on a 120 Hz screen.
- **P3** (18:12). compute_particles, the fluid and the raytracer: 0 pixels of difference, natively and in a browser.
- **P4** (18:27). 14 planted faults, each caught. On the device the sort is the CPU's to the bit, and a step ends within
  6e-8 of it. Two runs of 120 frames are the same to the pixel.
- **P5** (19:01). The matrix changed by hand was to stop the sliders; a change over the seed's table is simpler, and
  nothing stops. Pinch, wheel and drag keep what is under the finger under it, within a pixel.
- **P6** (evening). charlie3 measured on Simon's phone that reading an array of a shader's settings by a running
  number costs more than all the rest; the kinds' colours came from such an array, and are worked out now. Blur
  filters compared by numbers: Bjorge's pair keeps the light to 1.0000, its halo is round to 1 part in 100 from 8
  pixels on (the cheapest other pair: 1 in 10), and changes by at most 2 % as its light moves on. Two mistakes that a
  paused world showed: the glow piled up its own alpha, and a trail made a still picture brighter; now it changes it
  by at most 2 steps of 255. The three shaders have tests that run them on the processor; 6 planted faults, 6 caught.
  A frame on the software GPU, 16,384 particles, 960 x 600: 28.8 ms with plain discs, 39.9 with the canvas, 56.4 with
  glow and trail too.
- **The tutorial** (night). What it says was measured for it, or measured again. New: with the order in a cell left to
  the threads, two runs of one start are 71 % different after 10 seconds and 99 % after 30; with the order settled, 0 at
  every time. Old against new fluid, in turn: 28.3 and 19.5 ms a step. The life's 14 faults, planted again in the final
  files: 14 caught. Over all phases 48 faults were planted, and 4 of them got through at first: each has its test now.
- **The launcher and the readme** (Dec 24, 22:15; Simon: "Include and describe this example in the readme. And in the
  laucher."). The launcher's thirty-eighth app, after the fluid. All of them run in turn (`flagships-check`): 1,557
  frames, 0 validation errors. Its page in a browser, 412 x 800 and 960 x 600, by finger and by key: the life opens, and
  goes on where it was after a look at the next app. The readme has a section after the fluid's. In a box as small as a
  phone's, 347 x 195, the bar with "new rules" and the frames a second was cut off half-way: it takes 340 pixels now
  wherever the window has them.
- **As many steps as 60 frames a second allow** (Dec 24, 23:30; Simon: "We should by default do as much as 60fps
  allows"). `z.FastestClock`, tried first on made-up machines: displays of 60 to 144 Hz, a browser one or two frames
  ahead of the GPU, steps of 0.5 to 6.5 ms. It takes 82 to 92 % of the steps that fit, at 59.4 to 59.9 frames a second.
  The first rule stopped at 47 % where a frame that is a little late waits for the display's next beat; it remembers now
  what was fine a moment ago. 22 mistakes planted, 22 caught. In a browser on the software GPU, with a small world and
  20 frames a second to hold: 1, 2, 4, 8, 16, 32, back to 16 and 12, a trial after 12 seconds, then 10, at 20 frames a
  second. Looked at from 1 to 64 steps a frame: lovely from 4 to 8, fast but readable at 16, and from about 30 on a
  boil, as a particle then moves 13 pixels and more between two pictures. "most steps" holds it back.
- **A bug found on the way.** With the fewest particles, 1,000, and a phone's narrow window or many neighbours, the
  world was smaller than the grid's five cells. A development build stopped there; a released page went on, with some
  neighbours felt twice. A world is 2.6 reaches wide and high now at the least; a test asks for the smallest ones, in
  windows of any shape. And the bar never told less than 10 frames a second, as `delta_time` holds a long frame to a
  tenth of a second: it counts the measured time now, in the fluid too.
- **Rules that make creatures** (Dec 25; Simon, of seed 14: "This rule is cool. Is there a theory somewhere of which
  rules result in fun creatures? Could we do something to find them automatically? [...] just lets try 200 rules,
  procedurally find the 10 that result in fast creatures or oscillating blobs and choose one of them when we press new
  rules?"). 6.12 is the answer. My first measure of a beat took every change for one, and the next fell for a wave
  through an even mist: the tests are made-up worlds with a known answer now. Every particle carries its own number in
  the fourth of its four, which was left over, so that one can follow it.
- **The panel on his phone** was more than three times as long as its place, and the interface's own check said so right
  over it. In a high window one part is open at a time now.
- **On real cards** (Dec 25). Alex ran the three GPU tests on a Radeon and on an RTX. The sort is the processor's to the
  bit on both; after a step the life's places are within 9.5e-7 of the processor's and its velocities within 2.8e-6, the
  fluid's densities within 6.1e-5.
- **In a room** (Dec 25; Simon: "After that make a new example particlelife3d, that brings this to 3d. For rendering it
  will be like a space sim, with more passive particles more transparent, so we can see the active ships"). 6.13 is the
  design. With the flat world's strength of 50, most rooms were loose crumbs after 24 seconds; 140 makes ships. Then the
  fastest of them flew 8.7 reaches a second and crossed a phone's room in one, so there is a speed now that nobody
  reaches. 78 worlds were let live in a room: 10 of the flat twelve travel, 30 of 54 others with promising tables, and
  none of 12 ordinary ones. 21 mistakes planted: 19 caught, and the last two, velocities taken from another's slot and a
  liveliness that forgets, by a test written for them. The first pictures were taken after 6 seconds of life, and
  showed mist: ships need some 15.
- **Rows cut to the reach** (6.1). In a room a particle looks at 163 others in place of 242, in the flat world at 436 in
  place of 506. On the software GPU a step of the flat world takes 12 % less time with 65,536 particles, 8 % less with
  4,096, and the same with 16,384, within what two runs differ by. The water's step takes the same.
- **Found on the way.** The test of `zm.colorWheel`, moved with it into the math library, had never been compiled: a
  tuple does not compare with a vector. And a room's least side had a guard that the allowed ranges make needless: it is
  gone, and a test asks that every allowed room is at least five cells wide.
- **The interface** (Dec 25, 11:14; Simon's words are in 6.7). Built in windows of six shapes, from 328 x 184 to 960 x
  600, and every part of both worlds opened and used there by a finger that a script moves. What that showed: the words
  over the flat world's crowd could not be read (a dark plate lies behind them now), "physics" was cut off on a phone
  ("laws"), and a rounding brought a scrollbar that scrolled nothing. And a flaw of the interface library: in a group
  beside a widget, the second line began at the window's edge, and what followed the two did not come right below the
  higher one. `beginGroup` and `endGroup` of `src/ui.zig` keep to the group's corner now; 5 mistakes planted, 5 caught.
- **The tutorial's opening** (Dec 25, 10:54; Simon's words are in 6.11). Measured for it by the app's own kernels on the
  processor, on seed 8846 in a phone's room:
  - One-sided feelings: the mean speed grows from 0.20 to 1.96 reaches a second within a minute. Mutual ones (chase 0):
    it falls from 0.21 to 0.013. All twelve worlds of the room fall asleep so, to between 0.003 and 0.012.
  - One particle of 16,384 moved by 4.8e-7 of a reach, and nothing else: 97 % have felt it after 5 seconds, and after 20
    a particle is 2.6 reaches from where it would have been. Both worlds have ships with pink noses and yellow tails, 62
    lumps and 53. Without the push, the second run is the first one to the last bit.
  - Of 85 lumps, 34 are still themselves after 10 seconds, 5 after 30. Among some 52 larger ones there are 87 meetings
    and 87 partings in a minute.
- **The opening, written anew** (Dec 25, 12:28; Simon's words are in 6.11). The discussion has 1,250 words in place of
  2,200, and the sixteen paragraphs "In the experts' words" are gone: what they held stands in the text. Measured for
  it, in room 8846 after 40 seconds: at one and the same moment there are 15, 12, 6 or 4 ships under way, by whether
  balls belong together within 0.15, 0.2, 0.3 or 0.5 of a reach (DBSCAN with 6 neighbours; a ship is 40 balls and more,
  faster than a reach a second). And the hair's difference grows 3.8-fold a second, from the 5th second to the 13th.
- **The room on a card beside its twin** (Dec 25; Alex asked for it, after he had run the room on both of his). The
  picture's order is held to what it is for, everybody once and the farthest first, and not to the processor's: within a
  slice who comes first is chance. On the software GPU the places and the velocities are the processor's to the bit.
  4 mistakes planted, 3 caught at first: a card that pushed a thousandth harder got through. The limits lie between
  that and what rounding does now, in both worlds (velocities: 3.4e-3 and 6e-6, so 1e-4), and it is caught.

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
