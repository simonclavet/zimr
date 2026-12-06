THE SIXTH NIGHT

Three runs of five hours each, one after another on this machine's GPU - about 16 hours in all with their dry runs,
starts and last judgements. The night tests a kinematic flow: the Control Operators character (a flow-matching model
of motion), trained at each run's start on the minute's four takes - the dance, the get-up, the walk and the run - and
their mirror images, then rolled out with no control at all, so that it wanders through what it learned. The question:
can SuperMimic learn to track generated motion as it learns motion capture?


TO START

1. Copy this folder to a local disk outside OneDrive, for example C:\geno_sixth. A synced folder can lock or move a
   run's files while they are being written. If Windows marked the downloaded zip, unblock it first (right-click,
   Properties, Unblock), then extract it.
2. Prepare the machine (below).
3. Double-click run_sixth.bat. It dry-runs every recipe first - each at its smallest, a few minutes each - and starts
   the runs only when every dry run has finished. The runs then go on for about 16 hours and end by themselves; the
   report and the packing take a few minutes after them.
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

  01_flow_motion   the flow trained 2 h, then SuperMimic 3 h on its eight rollouts of a minute ALONE; the minute's
                   own four clips judged, never trained on
  02_clips         the control: the same tracker 3 h on the minute's clips and their mirror images. Its flow is
                   trained for 2 h all the same, so that its tracker starts at run 1's hour - and that flow learns in
                   a different latent (the poses' weighted principal axes, 128 of them, in place of the autoencoder):
                   the night's comparison of the two
  03_flow_alone    run 1's flow for 5 h, no tracker: what the hours after two buy

Each tracker is judged at iteration 1,000 and 2,500 and at its end, as every night: falls, tracking, pushes, returns.

Each flow writes into its run's folder, as it trains and at its end:
  autoencoder_log.csv, flow_log.csv   the two networks' losses (02 has no autoencoder to train)
  latent_fit.csv                      how well the latent rebuilds the takes' poses, a joint's gap in cm
  flow_curve.csv                      every half hour, the same rollouts sampled and measured: foot slip, jitter,
                                      switches between the clips a minute, novelty (how far from the takes)
  flow_measures.csv                   the eight rollouts' measures, raw and as the tracker gets them, beside the
                                      takes' own
  flow_display.csv                    the rollouts shown each way the display can (the feet's locks and floor)
  flow_branches.csv                   how often each rollout switches between the four clips, its share of each, and
                                      how far its frames stray from the takes
  flow_transitions.csv                the switches from each clip to each other, how close the two clips' own poses
                                      come, and how far from the takes the rollouts were where they switched
  flow_clips.csv                      the rollouts on Geno beside the minute's own clips: the inverse kinematics'
                                      fit, frames out of a joint's range, the worst jump, the feet's slip
  flow_rollout_NN.svg                 each rollout as a picture - its path from above, the character every 2 s,
                                      coloured by clip: open in a browser
  flow_rollout_NN.bvh                 each rollout as a capture, to open in any viewer
  flow_rollouts.bin                   the rollouts kept, to show again in other ways after the night


AT THE END

The window ends with the report, and the results packed as results.zip beside run_sixth.bat. Send results.zip: it
holds the queue's log, every run's console, logs, judgements, probes and returns, every flow's files above but the
captures and the kept rollouts, and the report - not the weights. The rollouts' captures (.bvh) and the kept rollouts
(flow_rollouts.bin) stay in runs\: look at the captures there, and send the kept rollouts if they are asked for.


IF THE RUNS ARE INTERRUPTED

Double-click run_sixth.bat again. The dry runs are repeated, every finished run is skipped, and the interrupted one
carries on from its last save: a run whose flow had finished reads its rollouts back and goes on to its tracker; a run
interrupted inside its flow trains the flow again. The hours count again from then.


TO STOP EARLY

An empty file named stop in the running run's folder: that run saves and ends, and the queue goes on to the next
(delete the file before starting again). To stop everything: Ctrl+C in the window, or close it; the next start
carries on from the last saves.
