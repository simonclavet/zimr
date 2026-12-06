THE SEVENTH NIGHT

Three runs, one after another on this machine's GPU: one of eight hours and two of three - about 15 hours in all with
their dry runs, starts and last judgements. The night is about the get-up database: five of LaFAN resolved's
fall-and-get-up takes (in getups\), 12 minutes of falling, lying, rolling and rising by five subjects. The kinematic
flow learns them beside the minute's four takes, and SuperMimic tracks them beside the minute's clips; the flow's
get-ups, rolled out from simulated falls, become ways back that a fallen character can rise by. The question: does a
tracker that has seen the database get up, and are the flow's get-ups as good to rise by as the motion capture's?


TO START

1. Copy this folder to a local disk outside OneDrive, for example C:\geno_seventh. A synced folder can lock or move a
   run's files while they are being written. If Windows marked the downloaded zip, unblock it first (right-click,
   Properties, Unblock), then extract it.
2. Check that getups\ holds the five takes: fallAndGetUp1_subject4.bvh, fallAndGetUp1_subject5.bvh,
   fallAndGetUp2_subject2.bvh, fallAndGetUp2_subject3.bvh and fallAndGetUp3_subject1.bvh.
3. Prepare the machine (below).
4. Double-click run_seventh.bat. It dry-runs every recipe first - each at its smallest, a few minutes each - and
   starts the runs only when every dry run has finished. The runs then go on for about 15 hours and end by
   themselves; the report and the packing take a few minutes after them.
5. Lock the computer (Windows+L). Do not sign out, shut down or close the window.


PREPARING THE MACHINE

- Plugged in. The trainer keeps the computer awake while it runs; where the work policy allows it, also set the
  power settings' sleep "when plugged in" to Never.
- Windows Update paused (Settings, Windows Update, Pause updates) for at least two days, so that no restart comes
  during the runs.
- No NVIDIA driver update. Close the NVIDIA app and every other program that uses the GPU: browsers, video calls,
  games, editors.
- The trainer turns off the console's QuickEdit, so a click inside the window does not pause it.


THE RUNS (runs\, in this order)

  01_everything     the flow trained 3 h on the minute's takes and the database's, each with its mirror image; its
                    rollouts, its get-up probes, and 24 simulated falls rolled out - each get-up that rises and
                    passes the audit baked as a way. Then SuperMimic 5 h on the minute's clips and the database's
                    takes, with their mirror images: pushes, blends, returns, a quarter of the starts lying on the
                    floor, the planners at a fifth of the simulation with the ways back, and the ways' rule rising
                    from the nearest lying frame among the flow's get-ups and the motion capture's
  02_flow_getups    run 1's tracker for 3 h with run 1's flow read from its file (no more training) - the rule rising
                    by the flow's get-ups alone
  03_mocap_getups   run 1's tracker for 3 h with no flow - the rule rising by the motion capture's get-ups alone (the
                    minute's get-up and the database's takes)

Run 2 against run 3 is the night's comparison: the flow's get-ups against the motion capture's, at the same
iterations. Run 1 is everything together, and the tracker and the flow the next night starts from.

Each tracker is judged at iteration 1,000 and 2,500 and at its end (run 1 also every 2,500), as every night: falls,
tracking, pushes, returns.

Run 1's flow writes into its folder what the sixth night's flows wrote, and its get-up probes:
  autoencoder_log.csv, flow_log.csv   the two networks' losses
  latent_fit.csv                      how well the latent rebuilds the takes' poses
  flow_curve.csv                      every half hour, the same rollouts sampled and measured
  flow_measures.csv                   the rollouts' measures beside the takes' own
  flow_branches.csv, flow_transitions.csv, flow_clips.csv, flow_display.csv
  flow_getups.csv                     rollouts begun at the takes' lying poses: does each rise, how soon
  flow_fall_getups.csv                rollouts begun at the last frame of a simulated fall: the same
  flow_edge_getups.csv                the lying poses again, as a live body would give them
  flow_getup_NN.bvh                   each get-up baked as a way, as a capture to open in any viewer
  flow_rollout_NN.svg, flow_rollout_NN.bvh, flow_rollouts.bin, flow.znet (the flow itself)
Run 2's flow writes the same probes and get-ups again, from run 1's file.


AT THE END

The window ends with the report, and the results packed as results.zip beside run_seventh.bat. Send results.zip: it
holds the queue's log, every run's console, logs, judgements, probes and returns, every flow's files above but the
captures, the kept rollouts and the networks, and the report - not the weights. The captures (.bvh), the kept
rollouts (flow_rollouts.bin) and run 1's flow (flow.znet) stay in runs\: the next night starts from that flow and
from run 1's tracker, so keep the runs folder.


IF THE RUNS ARE INTERRUPTED

Double-click run_seventh.bat again. The dry runs are repeated, every finished run is skipped, and the interrupted one
carries on from its last save: a run whose flow had finished reads its rollouts and get-ups back and goes on to its
tracker; a run interrupted inside its flow resumes the flow from its last checkpoint (every 20 minutes). The hours
count again from then.


TO STOP EARLY

An empty file named stop in the running run's folder: that run saves and ends, and the queue goes on to the next
(delete the file before starting again). To stop everything: Ctrl+C in the window, or close it; the next start
carries on from the last saves.
