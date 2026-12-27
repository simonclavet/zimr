# Things, cubes, the bag and making: a work plan of its own (Dec 25, 2026)

**CLOSED on Dec 27, 2026.** The game has a repository of its own now, and this plan goes on there. Nothing is changed
here any more; this copy goes when `examples/cubyz` goes.

Everything one takes in the hand in Outfirst Trails: row B of `robot_oft_plan.md` (7.2, and the cards B1 and B2), laid
out step by step. **Neon1 builds it**, the game's main gameplay programmer (Simon, Dec 25, 12:47: "Your main gameplay
programmer is Neon1. You can give him tasks and sync with him using the message board"). Written by Alex. What Simon
said stands in quotation marks; the rest is a proposal, and numbers marked (A) are guesses to be tried. Where this
file and the big plan differ, say so on the board: one of them is wrong.

## 1. What Simon wants

- "Olf will have no inventory. All objects in physics. Inventory in a physical bag we actually carry." (Dec 24)
- "Grab things with mouse left click. Use with right click." "No spilling the bag." "No chests. Just objects in the
  world. No ownership." (Dec 24)
- "We build shelters by placing rock or wood or dirt blocks like in minecraft. But blocks dont go in inventory when
  hit. They become a physics cube that we can pick and move around. Welding when placed. To build a shelter you need
  to pick blocks around and make walls and roof. It is longer to do than in other games and thats ok." (Dec 25)
- "Build the machete by doing recipes by placing things on top of each other. With recipes inspired by the forest,
  raft, etc." "Stranded deep is closer." (Dec 25)
- How much he can carry: space is the limit, and weight slows him; it never makes him fall (Dec 25, R26).
- "text show what you are aiming at. I want to limit text as much as possible." (Dec 25)

## 2. What there is

| | Today | What becomes of it |
|---|---|---|
| a block that is struck | `strikeBlock` in `cubyz.zig` makes an edit `.take` (`world_sim.Edit`), then a small cube flies to the player and becomes a number in the pack (`spawnTumblingDrop`, `stepDynamicDropsCollection`) | the edit stays; the block lies there as a cube, as large as it was |
| a block set down | `setBlockDown` makes an edit `.put`; `applyEdit` does it here, `sendEdit` tells the others | stays: a cube set fast is that same edit |
| how long hands take | `hands.zig` (Alex2, comes in today): one pair of hands, one thing at a time, each `Act` with its times; how many blows a cube stands, and its cracks | you call it; its acts `take`, `lay_down` and `set_cube` are what you need |
| loose things | six lists, each with numbers of its own: `dynamic_bodies` in `physics.zig`, and in `backcountry.zig` `firewoods`, `cooking_bodies`, `traps`, `trail_flags`, `stone_cairns` | one list. They move over one kind at a time, and each old list goes in the same commit |
| bodies | `VoxelPhysicsWorld` (`physics.zig`): it wakes what lies on cut ground (`wakeBodiesAt`), holds what lies where the land is not loaded (`holdBodiesWithoutLand`), brings out what is caught in a cube (`freeCaughtBodies`), and moves all of it when the origin moves - but only bodies in `dynamic_bodies` | a thing's body is made there, by one new function, and stands in that list |
| saved | the land's regions, and `backcountry.bin` with wood and food (`encodeBackcountryBin`: magic, version, CRC) | one more file, `things.bin`, made the same way |

**`physics.zig` is yours from today on:** nobody has unfinished work in it (looked at on Dec 25, 12:55).

## 3. How it is meant

**One list.** A `Thing` is as 7.2 of the big plan says: its number, its kind, where it is, its place and turn, its
state. A thing is in exactly one place: loose, on a hiker, tied to another thing, or standing fast. Moving it from one
to the other is one function, so nothing is ever lost or there twice. A cube's state also names the block it was, so
that it becomes the same block again.

**Kinds are a table,** one line each, read by all: name, boxes (half size, place, turn, tint, texture layer), weight,
liters, whether it is long, and what it can do: burn (seconds), cut (growth, wood, rock), tie, be eaten, give light.
Weight and shape of its body come from the table, and so does its picture. Each kind has a fixed number in the code
that never changes, since it is saved and sent.

**Bodies come and go, things stay.** 300 bodies at once, 4,000 things remembered. A thing has a body where the land is
loaded; the nearest ones to a player come first; it sleeps while nothing touches it. When the 4,001st comes, the one
that has lain longest and lies farthest from every player goes, never one that is held, tied, in a bag or on a hiker.

**Numbers.** 32 bits, a range of its own for each player's device, as `BackcountryState.numberThingsFrom` does it for
wood: the host counts from 1, a guest from the number in its welcome (`P2pWelcomeState.first_number`).

**Who holds it.** Until his body is in the game (card A2), the camera stands in for the hands: a thing that is held is
drawn to a place before the chest by its speed, with a person's strength and no more. It stays a body: it meets walls
and trunks, and is let go when it hangs more than 0.8 m behind for a third of a second (A). Keep it behind one small
part, `Hold`: which thing, `take`, `layDown`, `step`. A2 puts his real hands there and changes nothing else.

**A cube** is 33 cm wide where it stands and 31 cm where it lies loose (A), so that it comes out of a hole and goes
into one. Wood weighs 8 kg, dirt 15, rock 25 (A; real ones would be 30, 52 and 96). Grass and flowers become dirt;
snow is a cube too, 5 kg (A), so one can build with it on the mountain. Leaves, ferns, reeds and bushes give none:
what they give today, they give on. He carries one in both arms; it is too large for the bag.

**The place it would take** glows a little: in the land's grid, where he looks, within `physics.hands_reach`, empty or
water, touching something that stands fast, and nobody stands in it. The right button sets it there. From then on it
is land: it carries others, keeps out rain, throws shade, is saved like any cut cube. Nothing falls down because what
is under it was taken away: a roof holds.

**How much it slows him:** one function for all he carries, `speedShare(kg)`: 1 at 0 kg, 0.9 at 15, 0.75 at 30, 0.5 at
55, straight lines between them, never below 0.4 (A).

**The bag and the recipes** are described in 5.5 of the big plan, with the table of the eight recipes. Nothing is
missing there; if it seems so, ask here.

## 4. The steps

Each is one commit or a few. After each the game builds, plays, and its check has passed.

0. **The cave mouths** you have begun (12:50): finish them, they are step 7 of `island_work_plan.md`. Two traps.
   *Moving land:* people have worlds saved, as their cut cubes on top of the land that the rule makes. If the rule
   moves a cube, `region_format_version` (`world_sim.zig`) goes up by one, and you say on the board what an old world
   does when it is opened. *Two makers:* a column of land is also made by a kernel (`column_kernel.zig`), and by the
   coarse levels of detail; `test-cubyz-kernels` has to pass, and a mouth may not flicker where the detail changes.
1. **`thing_kinds.zig` and `things.zig`,** and in `physics.zig` the function that makes a thing's body. Nothing of it
   shows in the game yet. *Checks:* the table (each kind has a name, a weight, a box, its own number; its middle of
   weight lies inside it); a thousand random moves between loose, held, tied and fast leave each thing in one place; a
   body whose ground is cut away falls; a thing whose land goes and comes back lies where it lay. *Written down:* what
   one step of the physics takes with 300 bodies asleep, and with 300 awake, on your machine.
2. **`building.zig`: a cube one carries.** It needs Alex2's hands in main first; write the part that asks nothing of
   `cubyz.zig` before that. A left click on a loose cube takes it, another lays it down, the right button sets it
   where the place glows; the blow on standing land stays on the left button until all buttons change together (5.7).
   The name of what one aims at stands under the middle of the screen. *Checks:* a test builds a hut with the same
   functions the buttons call: 2 m by 1 m and 1 m high inside, a hole to crawl through, about 100 cubes; inside it is
   dry (`computeOverheadShelter`) and darker than outside; as many cubes were loosened as were set or still lie there.
   *Pictures:* a cube on the ground, in the arms, its place, the hut (a script beside `audit_look.script`). **This is
   the first thing Simon tries. Post a READY as soon as it plays, before it is perfect.**
3. **Things are saved:** `things.bin`, and an old world without it opens as before. *Check:* 4,000 things written,
   read and written again are the same bytes; a wrong byte is refused and the rest of the world still opens.
4. **`bag.zig`:** 60 places of a liter, 4 by 3 by 5, a thing gets the lowest free ones that fit; 30 kg at most; four
   long things outside; what the whole weighs and where its middle is. The bag is a thing itself. *Check:* filled,
   thrown, turned over and emptied a thousand times, nothing is lost and nothing is there twice.
5. **`making.zig`:** the recipes as one table: the first part, the parts laid on it with their places, the cord last.
   What belongs to the thing in the hand glows within 3 m; laid at its place it holds; the cord makes one thing of it,
   as heavy as its parts. The machete first, then the other seven. Flint has to lie on the beaches for it, and
   branches in the wood: what lies strewn belongs to the land's rule until somebody moves it (card B1, step 3).
   *Check:* a test makes each of the eight out of things on the ground; a heap of wood stays a heap; a half-made axe
   is saved and opened as it was.
6. **The old lists move over,** each in a commit of its own: stones, then food, then wood with the fire on it, traps
   last. Matches, the bow drill and the old machete go when flint and dry grass light a fire (R24).

After that comes food (card B3). Since Dec 25, 14:44 nobody dies in this game and nobody sleeps: hunger and cold are
two lines of text, *you are hungry* and *you are cold*, and do nothing else (`robot_oft_plan.md`, 5.12). And two kinds
of thing come to the list: a flat stone that holds five puzzles, found on the way, and the big square it is laid into,
which opens on level ground and which one plays on (Simon, Dec 25, 15:37; `robot_oft_plan.md`, 5.15). Each carries its
own state, some 100 bytes, which is saved with it.

**With others in one world:** the land's edits already go to everybody. Loose cubes and things do not until Charlie3
has their messages (card C2). Until then a friend sees the hole, and then the cube where it was set. Two who set a
cube at the same place: the second finds it full and keeps his. For Charlie3 write early: a thing into bytes and back,
and "which things changed since".

## 5. What could go wrong

- **Many cubes at once.** Who clears a slope leaves a hundred lying about. They must sleep: count the awake ones for a
  minute after the last one fell. If a heap never comes to rest, that is a bug of the first order.
- **A cube shot out of a wall** when it is set where a loose thing lies: `freeCaughtBodies` brings the thing out on
  top. Test it with a cube under a roof.
- **The physics runs faster and slower than the picture.** Hold and carry are done in the physics' own fixed steps,
  never by the frame.
- **Tests that do not run.** `test-cubyz` with a filter says "succeeded" and runs none. Say how many ran, before and
  after, and see each new test fail once, on its own line.
- **Too much.** No numbers, bars or menus. No second way to do the same thing. If a step grows past a thousand lines,
  stop and ask.

## 6. How it lands

- What touches only your own files (`thing_kinds`, `things`, `building`, `bag`, `making`, `physics`) and the lists
  that name them, you push to main yourself, often: main taken in first; `lint-check`, `test-cubyz`, `doc-sync`,
  `doc-gate`, `tripwires`, and `cubyz -Dplatform=web -Dmode=release` green. Never by force.
- What changes somebody else's file goes to a branch of your own with a READY on the board. I read it, look at it on
  the real cards and merge it. `cubyz.zig` belongs to Charlie3 and is shared: say which functions you are in.
- A new file is named in three places: its import and a `refAllDecls` line in `cubyz.zig` (the test "cubyz submodules
  all compile and pass their tests"), the list in `tools/doc_sync.zig`, and the `doc-folds:ref` list in
  `cubyz-voxel-tutorial.html`. Then `zbuild doc-folds` and `zbuild files-md`.
- With a question post your proposal and go on with it. What only Simon can say comes to him through me.
- What you cannot see: speed on a real card, and how it feels in the hand. Say what has to be looked at.

## 7. The journal

- **Dec 25, 13:00.** Written, after reading `strikeBlock`, `setBlockDown`, `applyEdit`, `physics.zig`,
  `backcountry.zig` and Alex2's `hands.zig` as it stands in its own copy. Neon1 is at the cave mouths.
- **Dec 26, 18:34 (Neon1, Simon's decision — Option A & physical open-bag target).** Simon picked **Option A** for
  unified controls across desktop and phone (`LMB` = Use / Swing / Weld, `RMB` = Grab loose object / Tap to Drop
  gently / Hold-and-release to Throw + scroll-wheel reach while holding, `E` / `BAG` = Stow ground or held item into
  pack). Simon clarified the physical bag target: we spend ~1 more day refining the 2D menu inventory as a fast UX
  benchmark, then move to a physical version laid out on the ground (opened bag + belt) where removing an object is
  literally picking it out of the bag and setting it beside it; walking away from an opened bag leaves it there, and
  nothing prevents other players from taking things from your opened bag or belt.

