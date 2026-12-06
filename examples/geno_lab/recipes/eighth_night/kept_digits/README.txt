THE EIGHTH NIGHT's KEPT DIGITS

A dry run's tables of numbers for three of the night's recipes, kept so that a change meant to move no number can be
checked: the same dry run made again after the change, and the two folders compared table by table.

    01_chunk_flow     the night's run 1: the chunk flow alone (`.then = .stop`)
    02_live_getups    the night's run 2: the tracker with live get-ups, the flow from run 1's file
    02st_student      run 2 with a pose student on a lane of a sixteenth (`.flow = .{ .student = true, ... }`)

Each folder holds the recipe that made it (`run.zon`) and the dry run's tables of digits - every file
`robot_lab.RunFile.isDigitsTable` names that the dry run wrote: the round log, the judge's lines, the probes', the
flow's. The times are not kept: no two runs share them.

THE RECIPES. Each is the night's recipe as a sandbox dry run takes it: the get-up database's five takes cut to 300
frames each. A dry run trains every path of a recipe at its smallest, in a minute or two: a tracker it names to start
from starts from nothing when no dry run of that tracker lies beside it, and a flow file is read from the flow run's
own dry run (run 1's, for runs 2 and 2st).

TO MAKE THEM AGAIN. A folder holding `runs\` and `getups\` (the five LAFAN1 takes: fallAndGetUp1_subject4.bvh,
fallAndGetUp1_subject5.bvh, fallAndGetUp2_subject2.bvh, fallAndGetUp2_subject3.bvh, fallAndGetUp3_subject1.bvh).
Each kept recipe copied as `runs\<name>\run.zon`; then, run 1 first:

    geno_trainer --run=runs/01_chunk_flow --dry-run --skip-kernel-check
    geno_trainer --run=runs/02_live_getups --dry-run --skip-kernel-check
    geno_trainer --run=runs/02st_student --dry-run --skip-kernel-check

TO COMPARE. Each dry run writes its tables into its run's `dry_run` folder:

    geno_trainer --compare=<this folder>/02_live_getups --with=runs/02_live_getups/dry_run

"all N tables the same" - nothing moved; otherwise the first row and column where each table parts.

THE MACHINE. These digits are lavapipe's (Mesa's Vulkan on the CPU), on two cores; a run on lavapipe repeats itself
to the digit. Another device computes in another order and writes other digits: on it, keep a dry run of its own
from before a change and compare against that.
