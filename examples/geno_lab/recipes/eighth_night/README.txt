THE EIGHTH NIGHT

Four runs, one after another on this machine's GPU - six hours, fourteen, seven, and five and a half: about 35 hours
in all with their dry runs, starts, probes and last judgements. The night has two questions.

The first: does a tracker given a reference that rises from its own lie learn to get up? The seventh night's tracker
followed the get-up clip from that clip's own lie 22 times of 22, and never rose from a lie of its own. Here the
seventh night's tracker trains on with live get-ups: every character that lies still is given a get-up sampled by
the flow from where it lies, beginning at its own pose exactly.

The second: is the flow better at falls in the chunk code than in the frame latent? The chunk code writes 8 frames
as one code of 128 numbers, decoded from the frame before the chunk, so every rollout begins exactly at its start
pose. The seventh night's falls began 28 to 120 cm away from their bodies, because each start was encoded on its own.


TO START

1. Copy this folder to a local disk outside OneDrive, for example C:\geno_eighth. A synced folder can lock or move a
   run's files while they are being written. If Windows marked the downloaded zip, unblock it first (right-click,
   Properties, Unblock), then extract it.
2. Copy the seventh night's tracker: the file runs\01_everything\tracker.znet of the seventh night's folder (for
   example C:\geno_seventh\runs\01_everything\tracker.znet) into the folder seventh\ of this one, so that it is
   seventh\tracker.znet. Runs 2 and 3 start from it.
3. Check that getups\ holds the five takes: fallAndGetUp1_subject4.bvh, fallAndGetUp1_subject5.bvh,
   fallAndGetUp2_subject2.bvh, fallAndGetUp2_subject3.bvh and fallAndGetUp3_subject1.bvh.
4. Prepare the machine (below).
5. Double-click run_eighth.bat. It dry-runs every recipe first - each at its smallest, a few minutes each - then
   starts the runs, even where a dry run did not finish (its reason is in runs\, and that run may be refused at its
   start while the others go on). The runs then go on for about 35 hours and end by themselves; the report and the
   packing take a few minutes after them.
6. Lock the computer (Windows+L). Do not sign out, shut down or close the window.


PREPARING THE MACHINE

- Plugged in. The trainer keeps the computer awake while it runs; where the work policy allows it, also set the
  power settings' sleep "when plugged in" to Never.
- Windows Update paused (Settings, Windows Update, Pause updates) for at least three days, so that no restart comes
  during the runs.
- No NVIDIA driver update. Close the NVIDIA app and every other program that uses the GPU: browsers, video calls,
  games, editors.
- The trainer turns off the console's QuickEdit, so a click inside the window does not pause it.


THE RUNS (runs\, in this order)

  01_chunk_flow     the flow in the chunk code, 6 h, on the minute's takes, the get-up database's and 32 falls
                    simulated on Geno and carried into the actors' rises, each with its mirror image; then its 24
                    rollouts of 20 s and its get-up probes - from the takes' lying frames, from simulated falls, and
                    from lying frames as a live body gives them
  02_live_getups    the seventh night's tracker trained on for 14 h, with run 1's flow beside it: every character down
                    and still is given a get-up sampled from where it lies, written into one of 64 slots and begun as
                    its way; a fall given none rises by the motion capture's get-ups
  03_mocap_getups   the control: the seventh night's tracker trained on for 7 h with the same recipe and no flow -
                    every fall rises by the motion capture's get-ups
  04_frame_flow     the flow in the frame latent, 5.5 h, on the same takes, with the same rollouts and probes as run 1

Run 2 against run 3 is the night's first comparison, at the same iterations; run 1 against run 4 its second. Runs 2
and 3 differ from the seventh night's run 1 in three ways besides: 6 s lived on after a fall (2 s ended a fallen
start mid-rise), no rate boost at the start (the policy is already trained), and the rule rising by the motion
capture alone.

Each tracker is judged at iteration 1,000 and 2,500, then every 2,500 and at its end, as every night: falls,
tracking, pushes, returns. Run 2's round log also counts the live get-ups given, refused by the audit and risen.

Each flow writes into its folder what the seventh night's flow wrote:
  autoencoder_log.csv, flow_log.csv   the two networks' losses
  latent_fit.csv                      how well the latent or the code rebuilds the takes' poses
  flow_curve.csv                      every half hour, the same rollouts sampled and measured
  flow_measures.csv                   the rollouts' measures beside the takes' own
  flow_branches.csv, flow_transitions.csv, flow_clips.csv, flow_display.csv
  flow_getups.csv                     rollouts begun at the takes' lying poses: does each rise, how soon
  flow_fall_getups.csv                rollouts begun at the last frame of a simulated fall: the same
  flow_edge_getups.csv                the lying poses again, as a live body would give them
  each of the three again as *_asked.csv, the rollouts asked to rise
  flow_rollout_NN.svg, flow_rollout_NN.bvh, flow_rollouts.bin, flow.znet (the flow itself)
Run 2 writes the same probes again, from run 1's file.


AT THE END

The window ends with the report, and the results packed as results.zip beside run_eighth.bat. Send results.zip: it
holds the queue's log, every run's console, logs, judgements, probes and returns, every flow's files above but the
captures, the kept rollouts and the networks, and the report - not the weights. The captures (.bvh), the kept
rollouts (flow_rollouts.bin), the flows (flow.znet) and the trackers (tracker.znet) stay in runs\: the next night
starts from them, so keep the runs folder.


IF THE RUNS ARE INTERRUPTED

Double-click run_eighth.bat again. The dry runs are repeated, every finished run is skipped, and the interrupted one
carries on from its last save: a flow interrupted while it trains resumes from its last checkpoint (every 20
minutes); a tracker from its last save (every 2 minutes). The hours count again from then.


TO STOP EARLY

An empty file named stop in the running run's folder: that run saves and ends, and the queue goes on to the next
(delete the file before starting again). To stop everything: Ctrl+C in the window, or close it; the next start
carries on from the last saves.
