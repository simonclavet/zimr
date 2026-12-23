# The seventeenth night (Dec 22) - ONE CHARACTER, STEERED

Simon, Dec 22: "we will train dynaflow+ on a motion matching character that can run around and volontarily go lie down
on the floor with randomly chosen lying down segment from lafan, and then choosing one of the getups including the
"getupandrun" combined transitions. The condition for the generational/tracking flow will be infered from what motion
matching did ... So now we train the state of the art dynaflow+ on a stream of curriculum weighted motion matching."
robotgpu_plan.md v10. Launched only on Simon's "go" (`run_seventeenth.bat`, through Explorer), until 07:00 on Dec 23:
two runs of one recipe, queue `night17_steered`. `01_follow.zon`, from nothing: he learns to follow, 1,440 rounds, about
fifty minutes. `02_steered.zon` goes on from its policy to the morning, and there nobody is put back for having strayed.

What he can be asked, in one small struct (`src/character_input.zig`), and where it comes from in training:

| at play | in training |
| --- | --- |
| a velocity: stand, walk, run, any way | motion matching on 274 s of LAFAN1's running, 47 pieces, driven by a player who changes his mind |
| a facing, when it is not the way he goes | one stroll or walk in ten |
| lie down | 24 ways down, from 30 visits to the floor in LAFAN1, one of them drawn each time |
| up again, by asking for anything else | 24 ways up, the one that fits the way he lies; 10 run on, taken when a speed is asked |
| dance | a minute and a half of dance2, its nine pieces entered where they fit best |
| a shove, whatever he does | a push every 5 s, 0.5 m/s at first and up to 4 as they are borne, over four hours |

What last night lacked (its morning read, robotgpu_plan.md, section 2), and tonight's answer:

| last night | tonight |
| --- | --- |
| told an order alone he stood, whatever was asked: he was scored against a clip he could not see | told the input alone, the motion matching character starts again from HIS body before every round (1.1 s), and shows him the way on from wherever he is |
| half a metre off his motion he was put back on it, on a perfect pose, every second or two: he never met what comes after two seconds of his own choices | the first run does the same, until he can follow at all. In the second he goes on, held against his motion to the round's end however far he has strayed, and is answered from where he is before the next; only a fall or ten seconds puts him back |
| 36 minutes of motion, each second practised 900 times: he fell every 5 to 15 s behind anything longer than a clip | about 8 minutes, each second practised thousands of times; what he falls in is asked for more, up to four times |
| obeyed the first way only, his order a path no stick makes | the input is what a stick or a game gives, and training's player gives the same |
| the judge read four clips he trained on | a minute's course, a gentle stick and a wild one, on seeds never trained on |

TOLD THE INPUT ALONE he always begins again on his body. TOLD MORE - the path, or the sites - he goes on along the
motion he had, if he is still beside it (0.3 m, 45 degrees), as following at play does, and begins on his body if he
has strayed. The console counts them: "characters' motions begun again on their bodies".

How he is played: on his feet in one look from a quarter of the noise, down in five looks from all of it.

## The bars, set before the run

The judge's course, 32 characters, every 1,440 rounds (`course.csv`, and the console's lines "following motion matching
behind" and "alone, asked"). One judgement scatters by about 4 of 32: the last three are read together.

| what | last night | the bar |
| --- | --- | --- |
| following behind a gentle stick | a fall every 15 s | every 120 s or more |
| following behind a wild stick | a fall every 5 s | every 30 s or more |
| following through the course | not measured | 28 of 32 never fall, 5 cm off its poses (median) |
| the course on the input alone, no fall | he stands | 16 of 32 |
| - and he moves: limbs' speed against motion matching's | about an eighth | 60 % or more |
| - and he goes: speed asked, way asked | the first way only | 70 %, within 30 degrees |
| up again from a limp fall in 6 s, following | - | 28 of 32 |
| up again from a limp fall in 6 s, input alone | 1 of 32 | 16 of 32 |
| shoved at 3 m/s while running: up, or up again in 6 s | - | 24 of 32 |
| told to dance 20 s, input alone | 32 of 32, standing | 24 of 32, limbs at 60 % |
| asked to stand, input alone: he moves at | not measured | 0.15 m/s or less |

THE LAST ROW is not in the night's own `course.csv`: the judge has asked for a long stand only since 21:53 (the stick
`standing`: twenty seconds, after a walk or from rest; the column `standing_speed`, his velocity averaged over half a
second), and the night's trainer was built before. In the morning its policies are judged again by a trainer built
from the tree: `geno_trainer --judge-saved --policy=<chunk_policy_round_n.znet>`, the lines "a long stand". Before the
night, after 720 rounds of the second run's kind: 0.58 m/s alone through the twenty seconds, 31 of 32 never down (0.54
read from the judged minutes' short stands); behind motion matching, from noise, 0.25, and nobody down. Motion matching
itself: 0.02.

A STANDER MUST FAIL: every line that counts falls is read with the limbs' speed beside it. And one who stays BENT OVER
at the hips has fallen, though his feet are under him: his head below 0.8 of a stander's height for a second while
motion matching's is up (the column `bent`). Following, the column `strayed` counts those who had already lost their
place, half a metre and more, a second before they fell: they fell for having strayed, not for want of balance.
THREE WAYS TO FOLLOW. `following`: motion matching goes on without him, and the bars are set on it. `answered`: it
begins again from his body whenever he is half a metre off, asked the same, as training's does; the column `answers`
counts how often. Half a metre is as far off as he is ever trained: behind the first leader, what happens beyond it is
nothing he has met. `from_noise`: it begins again after 33 decisions besides, and he follows from noise, as he plays
alone: this is how the lab plays him behind motion matching. In the last two a fall is read as for one alone, by what he
was asked: any low head he was not asked for. Those rows can be set beside `alone`'s; `following`'s cannot.

## Read

(After the night.) In this order:

1. `course.csv`, the last three judgements, against the bars. Then the whole file: still rising at the end, or flat for
   hours? The policy of every judgement is kept beside the last (`chunk_policy_round_<n>.znet`): the best one is the
   page's.
2. What he falls in: `grep "the stream, a round" console.txt` - lost a minute travelling, going down, getting up and
   dancing, and the three rows lost in most. A row that never improves is a motion he cannot do: look at it
   (`make_stream_page.py`'s page draws it).
3. The pushes (`grep "push top" console.txt`): how far the top opened, how many watched ones he came back from.
4. The old judgements, for the nights side by side at equal rounds: `generated from`, `GET-UPS FROM NOISE`, `FROM LIMP
   FALLS`, `STEERED FROM NOISE`.
5. The page: `geno_trainer_n17 --judge-saved --policy=<chunk_policy.znet>
   --player=assets/policies/geno_policy_steered.znet`. WITH THE NIGHT'S OWN TRAINER, which stays beside its queue: a
   pose command is a place in the joints' boxes, those are measured on 14 minutes of stream too, and a trainer built
   after any change of the motion matching measures others and refuses the night's policies.

## What came of it (Dec 23)

It ran from 23:00 to 06:28, 13,136 rounds of the second run; robotgpu_plan.md, 4.16. THE POLICY TO PLAY IS ROUND 12,960,
the best of its ten judgements: `chunk_policy_round_12960.znet`.

| what | the bar | round 12,960 | round 13,136, the last |
| --- | --- | --- | --- |
| following behind a gentle stick | a fall every 120 s | 132 s | 99 s |
| following behind a wild stick | a fall every 30 s | 49 s | 45 s |
| following through the course, no fall | 28 of 32 | 4 | 2 |
| the course on the input alone, no fall | 16 of 32 | 20 | 16 |
| - limbs' speed, speed asked | 60 %, 70 % | 68 %, 79 % | 75 %, 89 % |
| up from a limp fall, input alone | 16 of 32 in 6 s | 26, in 2.9 s on average | 31, in 4.5 s |
| shoved at 3 m/s while running | 24 of 32 | 29 | 29 |
| told to dance 20 s, input alone | 24 of 32 | 27 | 24 |
| asked to stand, input alone: he moves at | 0.15 m/s | 0.52 m/s | 0.67 m/s |

The judgement before, round 11,520, was bad at everything (4 of 32 on the course alone): the policy swings from one
judgement to the next, all of its rows together, so none is read alone.

THEN AN HOUR ON GET-UPS, to 07:32, on Simon's word: `02_steered.zon` from round 12,960 with `player.again_share` 0.8,
`body_starts` 0.6 and at most 0.5 at once, `pushes.full_hours` 0.1. He gets up from every fall, 32 of 32 in 2.9 s, and
falls more often where he walks: 8 of 32 on the course alone (4.17).
