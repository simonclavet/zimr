THE PROJECTION's BENCH

Three runs of two and a half hours each, one after another on this machine's GPU - about 8 hours in all with their dry
runs, starts and last judgements. They fit in the day between two nights. The bench tests one thing: what the world
model's output is. SuperTrack's policy learns by imagining twenty decisions through a learned world model; the three
runs train the same tracker on the minute's four clips and their mirror images, and differ only in how that model
writes the next state.


TO START

1. Copy this folder to a local disk outside OneDrive, for example C:\geno_bench. A synced folder can lock or move a
   run's files while they are being written. If Windows marked the downloaded zip, unblock it first (right-click,
   Properties, Unblock), then extract it.
2. Prepare the machine (below).
3. Double-click run_bench.bat. It dry-runs every recipe first - each at its smallest, a few minutes each - and starts
   the runs only when every dry run has finished. The runs then go on for about 8 hours and end by themselves; the
   report and the packing take a few minutes after them.
4. Lock the computer (Windows+L). Do not sign out, shut down or close the window.


PREPARING THE MACHINE

- Plugged in. The trainer keeps the computer awake while it runs; where the work policy allows it, also set the
  power settings' sleep "when plugged in" to Never.
- Windows Update paused for the day, so that no restart comes during the runs.
- No NVIDIA driver update. Close the NVIDIA app and every other program that uses the GPU: browsers, video calls,
  games, editors.
- The trainer turns off the console's QuickEdit, so a click inside the window does not pause it.


THE RUNS (runs\, in this order)

  01_change         the control: the world model says the change of the state over a decision - the foundation's
  02_projected_3    the world model says where the state is heading three decisions on, and each step goes a third
                    of the way there: two thirds of the state kept, a third of the projection added
  03_own_pace       the same, each feature's projection as far on as its own motion reaches - a velocity's two or
                    three decisions, a position's nine, a height's twenty-five

Every run's world model learns alone for its first thirty rounds before the policy rolls through it. Each run is judged
at iterations 1,000 and 2,000 and at its end: the four clips tracked, pushes of 1 to 4 m/s, and the returns' probe.
The bars a projected run must pass to beat the control are in 01_change's run.zon, written before the bench ran.


WHEN IT IS OVER

Send results.zip, beside run_bench.bat. It holds every run's logs, judgements and report - a few megabytes; the
weights stay in runs\.
