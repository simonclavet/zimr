THE SEARCH ON THE TRUE PHYSICS (P0)

Four runs of Geno in which no network acts: every character plans, and acts from its plans alone. At every replan a
planner's state is copied into a block of candidate worlds, each candidate lives a plan through the GPU's own
physics, and the plan is their mean weighed by their scores - SuperMimic's reward, a fall costing what perfect
tracking would have earned. What the characters then do measures the search itself, at four budgets: how far
planning on the true physics reaches before any world model is asked to stand in for it. The plans act through the
foundation's action: each decision moves the applied joints a quarter of the way to the plan's, as the policy's
choices move.

About twenty minutes each, 80 minutes for the four, then a report.


TO START

1. Copy this folder to a local disk outside OneDrive, for example C:\geno_p0. If Windows marked the downloaded zip,
   unblock it first (right-click, Properties, Unblock), then extract it.
2. Close the programs that use the GPU: browsers, video calls, games, editors.
3. Double-click run_p0.bat. It dry-runs every recipe first, a minute or two each, then trains the four.


THE RUNS (p0\, in this order)

  point   planners   candidates   rounds   horizon       replan every
  01      32         16           1        8 decisions   4 decisions     the first night's planners, alone
  02      32         64           1        8             2               more candidates, replanned more often
  03      32         64           3        16            2               rounds, and twice the horizon
  04      8          256          3        16            2               the most candidates, the same worlds

Each run's log.csv says, round by round, how often the characters fall (failures over steps_watched) and how well
they track (character_reward, character_body_error). The world model and a student policy learn beside the planners
from what they do; the student is judged at each run's end.


IN THE END

The window ends with the report. Send the p0 folder zipped, without the weights: each run's log.csv, judge.csv,
console.txt and status.zon, and the report.
