# molecule life - a copy of particle life where the atoms are little pairs at a fixed distance

**Status: done.** `examples/molecule_life/` is built and registered: the app is `molecule_life.zig`, the kernels and their tests are `molecule_life_kernels.zig` and `molecule_life_kernels_tests.zig` (renamed, so their compiled WGSL names do not collide with particle_life's), and the other files keep particle_life's names. `pullOn` skips a particle's partner (`id ^ 1`), and the bond is enforced every step: after `live`, the `link` kernel records where each particle's number sits in the sorted order (`slot` buffer), and the `bond` kernel (one thread per molecule, so no thread reads another's writes) moves the two halves of each molecule back to `bond_length` apart along the short way round, half the error each, keeping their middle; `Params` carries `bond_length`. `life_settings.zig` has the `Molecules` table (all pairs on as the default), `bond_length` (default 0.2 / 3, range 0.005..0.5, on a slider in both the play part and the molecules part), `hasMolecule`/`moleculeKindCount`/`moleculeCount`/`particleCount`/`toggleMolecule`/`chooseMolecules`, and `scatter` makes many molecules of each active kind pair, going round the pairs so all have as many as each other, each partner `bond_length` away; the panel's "choose molecules" / "choose strength" toggle shows the lower-triangle molecule table (tap to toggle, the world begins again), the molecule counts and the bond length slider. `Physics.count` is the number of particles again (and is chosen in the play part, with `usualCount(window)` at first, as in particle_life); `particleCount()` is that count rounded down to even, or 0 when no kind of molecule is on (and an empty world runs no kernels). At first `beginAsAtFirst` chooses 10 of the 21 pairs at random from the rules seed (`first_molecule_kinds`), so there are many molecules of each of those ten kinds. `zig build test-molecule-life`, `zig build molecule-life -Dplatform=windows`, and a headless run all pass; `src/web/manifest.json` has its catalog entry. `life_twins.zig` and `life_search.zig` were not copied; the 3D files were left behind.

## 1. In short

`particle_life` (examples/particle_life) is a GPU demo: a few kinds of particles, and for each pair of kinds one number: how much the first goes after the second. Particles live in a neighbour grid; a step is countCells/sumCells/placeInCells/gather/live; each particle has a light of its own, coloured by kind.

The request: an extended particle-life simulation where the atoms no longer attract and repel each other, we have little pairs of particles. From the list of kinds, we make some number of molecules, each composed of 2 particles of different or same kind. The two particles of a molecule do not interact with each other. The distance between the two particles of a molecule is tweakable with some slider, but it is much smaller than the interaction distance of particles. Make a new example, a copy of particle_life, called molecule_life.

## 2. What particle_life is (read in the code)

### 2.1 The app, `examples/particle_life/particle_life.zig`

- `State`: pipe (the compute pipelines), lights (the light canvas), font, ui_host, scratch (room for bodies), settings, world, layout, clock, pace, view, gestures, brush, panel, times.
- `spawn`: count = settings.physics.count; kinds = settings.rules.kinds; world = settings.world(); layout = life.layoutOf(count, world); bodies scattered (random positions, kind = particle % kinds, id = particle); velocities zero; the kind-pair table uploaded.
- `advance`: steps from the clock (as many as the frame allows); params from settings (count, columns, rows, cell sizes, step_seconds, keep, strength, core_push); a brush touch overrides brush position/radius/push/stir/kind; then the step loop runs the kernels countCells, sumCells, placeInCells, gather, live.
- The brush: pull, push, stir, paint. Keys: space pauses, r restarts, n brings new rules.
- The panel: play (brush tools, count slider), likes (the rules: kinds, chase, kinship, variety), look (brightness, size, glow, trail), laws (strength, core_push, glide, neighbours), more.

### 2.2 The kernels, `examples/particle_life/life_kernels.zig`

- Buffers: bodies [most_particles]Vec (x, y, kind, id), velocity, sorted, sorted_velocity, counts, places, pairs [most_kinds*most_kinds]Vec (the packed kind-pair law).
- Params: count, columns, rows, cell sizes, step_seconds, keep, strength, core_push, brush fields.
- countCells/sumCells/placeInCells: the neighbour grid (k.grid.CellGrid).
- gather: moves the bodies into the sorted order.
- live: per particle (in sorted order): me = sorted[particle]; velocity += pullOn(particle) * (strength*step_seconds); pullOn sums over the grid neighbours the pulls; the brush adds swept velocity; velocity *= keep; speed is clamped to most_speed; position += velocity*step_seconds; the position is wrapped into the world.

### 2.3 The pull, `pullOn`

For me, iterate the grid neighbours; for each other: toward = pos(other) + shift - pos(me); distance = |toward|; pair = pairs[kind(me)*most_kinds + kind(other)]; pull += toward * (pullAt(distance, pair, core_push) / distance). The self is there but contributes nothing.

### 2.4 The law, `examples/particle_life/life_rules.zig`

- most_kinds = 8; the table is drawn from a seed (lively_seeds); Pair{pull, core, reach}; packPair/pullAt.

### 2.5 The settings, `examples/particle_life/life_settings.zig`

Settings{ rules, physics, look, shape, changes }; physics{ count = 65536, neighbours = 250, strength = 250, core_push = 12, glide = 0.032 }; the world is sized from count and neighbours.

### 2.6 The look

The shaders draw one light, per particle (instance = particle), coloured by kind.

## 3. The molecule idea, restated

- A molecule type is an unordered pair of kinds (a, b) with a <= b (the lower triangle of the kind matrix, including the diagonal). Each active molecule type contributes one molecule: a pair of particles, one of kind a and one of kind b (if a == b, both of kind a).
- The set of active molecule types is chosen in a little UI (see 4.3). The number of molecules is the number of active types; the total particle count is twice that.
- The two particles of a molecule do not interact with each other: in pullOn, skip the neighbour whose id is my id ^ 1.
- The distance between the two particles of a molecule is a setting `bond_length` (in reaches), tweakable by a slider; it is much smaller than the interaction distance. The pair is placed at that distance when the world is spawned, and every step the `bond` kernel puts it back at that distance (a constraint, not a force).

## 4. Decisions

### 4.1 Do molecules interact with each other?

Yes. The kind rules still act between particles of different molecules.

### 4.2 The pair distance

A setting `bond_length` (in reaches), a slider in the panel. Much smaller than the interaction distance. The pair is placed at that distance at spawn and kept there every step by the `bond` kernel (each half moved half the error along the short way, so the middle stays put; if they sit on one spot they part along a direction of their own).

### 4.3 The UI to choose the molecules

A toggle in the panel, say "choose molecules" or "choose strength". When the mode is "choose molecules", the kind matrix squares are toggles: only the lower triangle (a <= b) is shown, and tapping a square toggles the presence of that molecule type. Tapping changes the set of active types; the number of molecules changes (it is the number of active types), and the world resets automatically (because the number of molecule types is an important thing that cannot be changed while continuing to play).

### 4.4 Kinds of the molecules

From the active types; the particles of a molecule get the kinds of its type.

## 5. What will happen (guesses)

- The world is a set of dimers (molecules), each a pair of particles at distance bond_length, with the kinds of its type.
- The kind rules still make worms, packs, etc. - the world is like particle_life, but the atoms are dimers, and only the selected molecule types are present.
- Since bond_length is much smaller than the interaction distance, the two particles of a pair are far too close to be neighbours in any meaningful sense, but the skip of the partner is still explicit in pullOn.

## 6. Implementation, file by file

Copy examples/particle_life -> examples/molecule_life, with renames:

| old | new |
| particle_life.zig | molecule_life.zig |
| life_kernels.zig | molecule_kernels.zig |
| life_rules.zig | molecule_rules.zig |
| life_settings.zig | molecule_settings.zig |
| life_panel.zig | molecule_panel.zig |
| life_search.zig | molecule_search.zig |
| life_twins.zig | molecule_twins.zig |
| shaders/life_light_vs.zig | molecule_light_vs.zig (and the other shader files) |

Skip: life_kernels_3d.zig, life_settings_3d.zig (the 3D variant is a separate example).

Changes:

- molecule_kernels.zig:
  - pullOn: skip the neighbour whose id is my id ^ 1.
  - spawn placement: the world is made of one molecule per active type; each molecule is a pair placed at distance bond_length.
- molecule_settings.zig: add bond_length (with a range), and the set of active molecule types.
- molecule_life.zig and molecule_panel.zig: add the choose-molecules / choose-strength toggle, the matrix toggles (lower triangle only), and the bond_length slider.
- Tests: molecule_kernels_tests.zig (copy of life_kernels_tests.zig, adapted: the pull test must exclude the partner; add tests for the molecule placement and the toggle set).

## 7. Build registration (build.zig)

grep for particle_life finds (line numbers at the time of writing):

- ~3334: the life import (source examples/particle_life/life_kernels.zig, entry live, twin life_twins.zig).
- ~4444: the gallery frames row.
- ~5088: configureParticleLife (the shader dir).
- ~10607: the app list entry (name, title, compute_kernels entries countCells..live, configure).
- ~11000: the name list.
- ~12118: the test step root (life_kernels_tests.zig).
- ~14508: the entry roots (life_search.zig).
- ~14628: the standalone test roots (life_kernels_tests.zig).

## 8. Testing

- zig build test (host tests + example typechecks).
- a test step like test-particle-life (test-molecule-life).
- a headless script run to see frames.

## 9. Open questions

1. Do molecules interact with each other via the kind rules? (recommend yes)
2. What is the default bond length? (decided: 0.2 / 3 of a reach, a third of the first 0.2; range 0.005..0.5)
3. Is the pair distance only the spawn distance, or should it be continuously enforced? (decided: enforced every step by the `bond` kernel)
4. How should the choose-molecules UI look exactly (which panel, how the matrix squares are toggled)?
5. The default set of active molecule types?
