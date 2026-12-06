THE FOURTH NIGHT

Training runs of Geno, one after another, for 15 hours on this machine's GPU, then a short profile of the first run's
rounds. Every learning run is the third night's best (its run 2): SuperMimic's reward as the loss without its critic,
the action filter, the imagined actions noisy. The night asks how far it comes back from pushes - pushed in training
from the moment it learns to stand, its falls lived on and learned from - and what planning, a switching reference
and a wider exploration under trouble add.


TO START

1. Copy this folder to a local disk outside OneDrive, for example C:\geno_night_4. A synced folder can lock or move a
   run's files while they are being written. If Windows marked the downloaded zip, unblock it first (right-click,
   Properties, Unblock), then extract it.
2. Prepare the machine (below).
3. Double-click run_night.bat. It dry-runs every recipe first - each at its smallest, a minute or two each - and
   starts the night only when every dry run has finished. The night then runs for 15 hours and ends by itself; the
   profile and the packing take about 5 minutes after it.
4. Lock the computer (Windows+L). Do not sign out, shut down or close the window.


PREPARING THE MACHINE

- Plugged in. The trainer keeps the computer awake while it runs; where the work policy allows it, also set the
  power settings' sleep "when plugged in" to Never.
- Windows Update paused (Settings, Windows Update, Pause updates), so that no restart comes in the night.
- No NVIDIA driver update tonight. Close the NVIDIA app and every other program that uses the GPU: browsers, video
  calls, games, editors.
- The trainer turns off the console's QuickEdit, so a click inside the window does not pause it.


THE RUNS (night\, in this order)

The first five train to iteration 3,000 (about two hours each, with their judgements); the search's two for 20
minutes each; the last three to iteration 1,000 (about 40 minutes to an hour each). The most important runs come
first: if the night runs long, the last ones are the ones cut short.

  01_control              the control: the third night's run 2, with a student flow learning beside it
  02_push_control         the control pushed in training from its take-off, its falls lived on for 2 s and learned
  03_push_teacher         run 2 with planners on the true physics for the characters in most trouble, teaching it
  04_push_skipping        run 2 with the reference jumping 0.1 to 0.4 s along its clip every 4 s or so
  05_push_exploration     run 2 exploring more where a character is in trouble
  06_p0_search            every character a planner on the true physics, acting from its plans alone
  07_p0_pushed            run 6's planners pushed, the pushes growing while they come back
  08_horizon_26           the control with the policy's horizon at 26 decisions
  09_imagined_noise_off   the control without noise on the actions it imagines
  10_control_seed_2       the control at a second seed, to iteration 1,000: the noise every verdict is read against

Every learning run is judged at iterations 100, 200, 300, 500 and 1,000 - the first five at 2,000 and 3,000 too -
and each time pushed at 1, 2, 3, 4 and 5 m/s; a character that loses its reference is followed 5 s more, to see
whether it comes back - holding its reference again for half a second - and how smoothly. Runs 1, 2 and 10 each have
a student flow that learns beside the policy without ever acting; it is judged alone too, into student_judge.csv and
student_recovery.csv.


THE PROFILE (profile\, after the night)

Run 1's recipe for 30 rounds of training with every GPU dispatch timed, about 3 minutes: where a round's time goes.
It runs after the night and its report, so that nothing of it can delay the night.


IN THE MORNING

The window ends with the reports, and the results packed as results.zip beside run_night.bat. Send results.zip: it
holds the queue's log, every run's console, logs and judgements, the profile's kernel times and the reports - not the
weights.


IF THE NIGHT IS INTERRUPTED

Double-click run_night.bat again. The dry runs are repeated, every finished run is skipped, and the interrupted one
carries on from its last save; the 15 hours count again from then.


TO STOP EARLY

An empty file named stop in the running run's folder: that run saves and ends, and the queue goes on to the next
(delete the file before starting again). To stop everything: Ctrl+C in the window, or close it; the next start
carries on from the last saves.
