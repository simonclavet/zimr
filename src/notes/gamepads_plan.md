# Gamepads: every make, on Windows, Linux and the web

PAUSED by Simon on 2026-12-29 at 18:18. The code is written and compiles for all three, and a page works in Chromium
with made-up gamepads; nobody has yet held a real one to it. This note says what works, what is left, in which order,
and what took long to find out.

Simon, 2026-12-29 16:59: "Lets try to get zimr to support all the gamepads. I know we have simplified before, but I feel
like we have an opportunity for doing more, and supporting as many pads as possible. I have all xbox ps switch types and
I would be very happy if all worked on windows, linux, web".

## 1. What is there

- `src/gamepads.zig`: names, layouts, how a page's gamepads are read, what Sony's and Nintendo's say and want to hear,
  the whole talk with one gamepad (`converse`) over a platform's `link`, and `Pool`, who sits in which slot.
- `src/gamepad_table.zig`: 1,932 gamepads of other makers and what is printed on 524, from SDL 3's and its community's
  tables. Written by `tools/gamepad_table_gen.zig`: `zbuild gamepad-table-gen -Dsdl-joystick=<SDL 3's src/joystick>
  -Dgamepad-tables=<gamecontrollerdb.txt>`.
- An app asks as before, for eight slots now, and has new questions: `z.getGamepadKind`, `getGamepadButtonName`
  ("Cross", "A" or "B" for the same place), `getGamepadPress` (a button that went down; a drifting stick is none),
  `hasGamepadArrived`, `hasGamepadLeft`, `getGamepadId`. One gamepad is one plain value, `runtime.input.GamepadState`,
  so a player can get an `InputState` of their own in which their gamepad is number 0.
- The contract (`src/platform/contract.zig`): `gamepads()` gives all slots at once, `stopGamepads()` ends it.
- Scripts: `.gamepad_kind = .{ .slot = 0, .kind = .playstation_5 }` beside the older gamepad commands.

| | How | Checked by | Not checked |
|---|---|---|---|
| Linux | evdev, by the tables or the kernel's code meanings; inotify; rumble | tests with the codes that the kernel's drivers give for Xbox, PlayStation and Switch gamepads | a real or made-up device |
| Windows | a thread talks with each HID gamepad; XInput for the Xbox ones | it compiles; the talk itself by tests with pretend gamepads | the reading of HID reports (`HidReader`, `HidLine`), all of it running |
| Web | one call reads all; those the browser does not know go by the tables | tests with what Chrome, Firefox and Safari say; Chromium 159 with two made-up gamepads (below) | a real gamepad, Firefox, Safari |

In Chromium 159, `examples/input_gamepad`'s page was given two gamepads through a `navigator.getGamepads` of our own: a
DualSense, which Chrome reads itself ("standard"), and a DragonRise (0079:0006) by its bare numbers. The page shows both
as they were set, the second one by the table: its third button is the south one, its last axis the cross. Pressing
south reached each one's motors. The DualSense went away, came back under another number, and was gamepad 0 again.

A mended fault: on Linux X and Y were swapped on Xbox gamepads.

## 2. What is left, in this order

1. **`examples/input_gamepad` as the test page**: written on 2026-12-29. Eight slots, the kind, the name, each button
   with what is printed on it, who came and who left. The left shoulder button runs the heavy motor, the right one the
   light motor (it was the south button, for both). It compiles for Windows and the web; nobody has seen it drawn yet.
   LEFT: Simon tries the real ones, first on the web: it needs no download.
2. **Windows**: tests of `HidReader.number` and `take` with made-up capabilities, then the program on Simon's computer
   with each gamepad. Wine can stand in for a part of it.
3. **Linux** with a real kernel: made-up devices through uhid in a virtual machine, or a computer with Linux.
4. **Landing in main**: `lint-check`, `test-engine`, `platform-contract-test`, `native-input-test`, `smoke-test`, a run
   with `-Dsanitize=thread` (Windows' part has threads; on Linux the pool alone). Measure what the table adds to a page
   (47 KB before compression); a page could do with leaner rows. Then the notes that describe gamepads:
   `platform_api.md`, `platforms_plan.md` (D11, C8), `linux_port_plan.md` (L7), `web/readme.html`,
   `native-bootstrap-tutorial.html`.
5. **Switch 2** (Pro, Joy-Cons, GameCube) by cable: section 5. Nobody can test it without one.

Gaps that are known: on Windows a gamepad that reports only when something changes is shown from its first button on; a
motor of an Xbox gamepad runs on while the main loop stands still. Left out on purpose: motion sensors, the touchpad,
paddles, adaptive triggers, colors of the light bar, the battery.

## 3. Decisions

- A gamepad keeps its slot while it is connected, and finds it again when it comes back. Its id is its radio address
  where it says one, else the socket. Connected by cable and by radio at once it is one gamepad, and the cable speaks.
- Two Joy-Cons are one gamepad. SL and SR held take one out, to be played by itself; the shoulder and the trigger of
  both held put them together, as on the console.
- Steam's own gamepads are let in only where Steam started the program (`Filter`, SDL's variables), and in a page only
  where there is no other.
- Buttons go by their places: `.south` is A on Xbox, Cross on PlayStation, B on Switch. The names say what is printed.

## 4. Limits to tell people

- Windows gives a program at most four Xbox gamepads (XInput). Chrome gives a page at most four of any kind.
- A PlayStation 3 gamepad on Windows needs the driver DsHidMini, in its XInput mode.
- DS4Windows shows a gamepad twice: close it.
- Safari and iPhones know the usual ones only. A Firefox on Linux of 2024 or 2025 may swap X and Y of an Xbox gamepad.

## 5. What took long to find out

**The numbers in the tables** are DirectInput's on Windows, confirmed in Wine's sources (`dinput/joystick_hid.c`): axes
X, Y, Z, their rotations, sliders, only those that exist; buttons in the order of the capabilities. On Linux they are
SDL's: buttons from code 0x120 on first, then the lower ones; axes by code, the hats left out.

**Browsers**, read in Chromium 102, Firefox 140 and by reports on Safari: on Windows and on a Mac an axis has the number
of its usage less 0x30, missing ones stay at exactly 0, a hat is axis 9 (-1 up, 2/7 for each eighth of a turn clockwise,
above 1 at rest). On Linux a page gets joydev's order, the hat as the last two axes. Firefox on a Mac counts axes as
they come. Ids: "Name (STANDARD GAMEPAD Vendor: 054c Product: 0ce6)" in Chrome, "054c-0ce6-Name" in Firefox, "Name
Extended Gamepad" in Safari; every XInput gamepad is "Xbox 360 Controller (XInput STANDARD GAMEPAD)" or "xinput".

**Switch 2** (057e: 2069 Pro, 2073 GameCube, 2066 and 2067 Joy-Cons) speaks by bulk transfers on interface 1, on Windows
through WinUSB on `MI_01`, whose GUID stands in the registry (`DeviceInterfaceGUIDs`). It is woken by ten packets
(`SDL_hidapi_switch2.c`). Its sticks' calibration is read by `02 91 00 01 00 08 00 00 00 00 00 00` and an address,
0x13080 and 0x130C0 plus 0x28, a person's own at 0x1FC040 and 0x1FC080; the answer's data begins at 0x10.

**Sources to read** without leaving the allowed hosts: Ubuntu's archive has those of SDL 3, Wine, Chromium (in
`qt6-webengine`) and Firefox (in `thunderbird`); `tar -x --wildcards '*/device/gamepad/*'` on the stream takes only what
is needed.
