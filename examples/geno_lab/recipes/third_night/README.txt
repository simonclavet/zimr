THE THIRD NIGHT

Twelve training runs of Geno, one after another, for 12 hours on this machine's GPU, then a short profile of the
first run's rounds.


TO START

1. Copy this folder to a local disk outside OneDrive, for example C:\geno_night_3. A synced folder can lock or move a
   run's files while they are being written. If Windows marked the downloaded zip, unblock it first (right-click,
   Properties, Unblock), then extract it.
2. Prepare the machine (below).
3. Double-click run_night.bat. It dry-runs every recipe first - each at its smallest, a minute or two each, about 20
   minutes in all - and starts the night only when every dry run has finished. The night then runs for 12 hours and
   ends by itself; the profile and the packing take about 5 minutes after it.
4. Lock the computer (Windows+L). Do not sign out, shut down or close the window.


PREPARING THE MACHINE

- Plugged in. The trainer keeps the computer awake while it runs; where the work policy allows it, also set the
  power settings' sleep "when plugged in" to Never.
- Windows Update paused (Settings, Windows Update, Pause updates), so that no restart comes in the night.
- No NVIDIA driver update tonight. Close the NVIDIA app and every other program that uses the GPU: browsers, video
  calls, games, editors.
- The trainer turns off the console's QuickEdit, so a click inside the window does not pause it.


THE RUNS (night\, in this order)

Every run is run 1's recipe with one change, and trains to iteration 1,000 (about an hour each).

  01_foundation             the control: SuperMimic's reward and its critic, XMimic's action (no filter)
  02_second_night_reward    the second night's run 3 as it ran: no critic, the action filter, the imagined actions noisy
  03_action_filter          the control with the second night's action filter
  04_critic_off             the control without its critic
  05_foundation_seed_2      the control at a second seed: the noise every verdict is read against
  06_pushes                 the control pushed while it trains, up to 3 m/s
  07_noise_filtered         the control's exploration noise filtered as the action filter would, the action not
  08_noise_small            the control's exploration as small as run 7's, unfiltered
  09_rollout_noise          the control with noise on the actions it imagines
  10_horizon_10             the control with the policy's horizon at 10 decisions
  11_horizon_26             the control with the policy's horizon at 26 decisions
  12_exploration_double     the control with twice the exploration

The queue stops whichever run is training when the 12 hours are over; the runs come in the order of what they are
needed for, the last ones the least - run 12 may not finish.


THE PROFILE (profile\, after the night)

Run 1's recipe for 30 rounds of training with every GPU dispatch timed, about 3 minutes: where a round's time goes.
It runs after the night and its report, so that nothing of it can delay the night.


IN THE MORNING

The window ends with the reports, and the results packed as results.zip beside run_night.bat. Send results.zip: it
holds the queue's log, every run's console, logs and judgements, the profile's kernel times and the reports - not the
weights.


IF THE NIGHT IS INTERRUPTED

Double-click run_night.bat again. The dry runs are repeated, every finished run is skipped, and the interrupted one
carries on from its last save; the 12 hours count again from then.


TO STOP EARLY

An empty file named stop in the running run's folder: that run saves and ends, and the queue goes on to the next
(delete the file before starting again). To stop everything: Ctrl+C in the window, or close it; the next start
carries on from the last saves.
