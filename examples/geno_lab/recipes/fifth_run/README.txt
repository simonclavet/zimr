THE FIFTH RUN

Five training runs of Geno, six hours each, one after another on this machine's GPU - about 31 hours in all with
their dry runs, starts and last judgements - then a short profile of run 2's rounds. Every run is the fourth night's
push control as V13 decides it: pushed from the first round, its losses lived on and learned from, its reference
playing at its own speed within a fifth and blended into another clip's moment every few seconds - and, new, seeing
where its reference is (the root target). A student flow learns beside the policy and acts alone for some of the
characters. The question: what it takes to get up and walk back to the reference.


TO START

1. Copy this folder to a local disk outside OneDrive, for example C:\geno_fifth. A synced folder can lock or move a
   run's files while they are being written. If Windows marked the downloaded zip, unblock it first (right-click,
   Properties, Unblock), then extract it.
2. Prepare the machine (below).
3. Double-click run_fifth.bat. It dry-runs every recipe first - each at its smallest, a few minutes each - and starts
   the runs only when every dry run has finished. The runs then go on for about 31 hours - six each, and a last
   judgement at each one's end - and end by themselves; the report, the profile and the packing take about 10 minutes
   after them.
4. Lock the computer (Windows+L). Do not sign out, shut down or close the window.


PREPARING THE MACHINE

- Plugged in. The trainer keeps the computer awake while it runs; where the work policy allows it, also set the
  power settings' sleep "when plugged in" to Never.
- Windows Update paused (Settings, Windows Update, Pause updates) for at least two days, so that no restart comes
  during the runs.
- No NVIDIA driver update. Close the NVIDIA app and every other program that uses the GPU: browsers, video calls,
  games, editors.
- The trainer turns off the console's QuickEdit, so a click inside the window does not pause it.


THE RUNS (runs\, in this order)

Each trains for six hours. The most important runs come first: if the runs go long, the last one is cut short.

  01_control           the control: V13 with the root target, its student flow acting on a sixteenth of the characters
  02_plans             the control with the physics' planners for the characters in most trouble, teaching the policy
  03_lane_quarter      the control with the student flow acting on a quarter of the characters
  04_long_return       the control with every lost reference lived on for 6 s instead of 2
  05_root_target_off   the control blind to where its reference is, as every earlier night was

Every run is judged at iteration 1,000, then every 3,000, and at its end. Each judgement pushes every judged start at
1, 2, 3 and 4 m/s in four directions against its heading, a character that loses its reference followed 5 s more for
its return (recovery.csv); and probes the returns (returns.csv): every start begun fallen as the get-up lies, its
reference standing over it; drifted, its reference moved 1, 2 or 3 m ahead, left, behind or right; or blended into
another clip's moment - each followed 6 s beside its twin left on the reference, and measured on whether it stayed
up, got up, came back to its pose and to its place, and how directly and smoothly. The student flow is judged alone
too, into student_judge.csv and student_recovery.csv.


THE PROFILE (profile\, after the runs)

Run 2's recipe for 30 rounds of training with every GPU dispatch timed, a few minutes: where a round's time goes.
It runs after the runs and their report, so that nothing of it can delay them.


AT THE END

The window ends with the reports, and the results packed as results.zip beside run_fifth.bat. Send results.zip: it
holds the queue's log, every run's console, logs, judgements, probes and returns, the profile's kernel times and the
reports - not the weights.


IF THE RUNS ARE INTERRUPTED

Double-click run_fifth.bat again. The dry runs are repeated, every finished run is skipped, and the interrupted one
carries on from its last save; the hours count again from then.


TO STOP EARLY

An empty file named stop in the running run's folder: that run saves and ends, and the queue goes on to the next
(delete the file before starting again). To stop everything: Ctrl+C in the window, or close it; the next start
carries on from the last saves.
