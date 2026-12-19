# The fourteenth night (Dec 19, 22:00)

robotgpu_plan.md v9, D24 (Simon, Dec 19: "Maybe A"): bet B leads - the pose path, generation's first reading, and the
value tail's. Three queues, one after another (`run_fourteenth.bat`, beside the trainer in zig-out/windows/ninth):

| queue | runs | the question |
|---|---|---|
| `d21` (../dynaflow_d21) | 01 own pose, 02 ranges' middle, 03 the control at seed 2, 04 the control at seed 1 | B1: which pose form holds G1 by round 432; 03 against 04 the noise bar; 04 against the thirteenth night's run 2 what D22's judge changes |
| `night14_gen` | 01_generation_own_pose, 3 h | B4: does generation learn on Geno at all, and how fast beside tracking |
| `night14_critic` | 02_generation_own_pose_critic, 3 h | B2: the value tail's first reading - run 2 with the critic on |

Each recipe's bar is written in its head. Both generation runs end their episodes at the deviation end (B3: the root
half a metre off its reference) and are judged from noise at every judgement, each 144th round: each judged clip's
first frame free and with every site (`judge_generation`), and from eight noises at once, free (`generation_rollouts`,
B4: how many of the 32 never fall in 10 s - G2's measure). Three hours of training each, their queues 4.5 hours with
the judging.
