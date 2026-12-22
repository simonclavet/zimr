# goban's go problems

Life-and-death problems in SGF, from Go Game Guru and three books. A file's name begins with where it is from:

| name | from | published here | played by goban | whose it is |
|---|---|---|---|---|
| `ggg-*`, `heart-go-problem` | Go Game Guru, https://gogameguru.com/ | 422 | 299 | used with Go Game Guru's permission |
| `cho-*` | Cho Chikun, Encyclopedia of Life and Death, three volumes | 2,553 | 872 | NO PERMISSION IS RECORDED HERE |
| `gokyo-*` | Gokyo Shumyo, Hayashi Genbi, 1812 | 520 | 157 | a classic, free by its age |
| `hatsuyoron-*` | Igo Hatsuyoron, Inoue Dosetsu Inseki, 1713 | 183 | none | a classic, free by its age |

`source/` holds them as published, their names giving their grade (`ggg-easy-01.sgf`). Go Game Guru's - 140 easy, 140
intermediate, 140 hard and two of no grade - have the setup in the root node and the solution tree after it, its correct
lines ending in a comment that begins "Correct". The books' came on Oct 23 as one collection a book, a problem its
stones and its number and nothing more; `--split` wrote each to a file, with the book's name and black to play.

The files beside this one are the problems goban plays: kill problems, black to play and capture one white stone, the
target, which a triangle (`TR`) marks; and life problems, black to play and save one black stone, which a square
(`SQ`) marks. `goban_problems_tool.zig` made them from the published ones, finding each target with goban's search:

- `<name>.sgf` - the problem as published, its setup and solution tree, with the triangle or the square added;
- `<name>-from-move-<n>.sgf` - the position before black's move n of the correct line, a shorter problem;
- `<name>-swapped.sgf` - a life problem with its colours swapped: the group that had to live is the target.

The two kinds made from a problem hold its stones, the target and a comment saying where they come from, and no
solution tree. A book's problem has the first file only, with no solution in it: its kind and its target are guessed
from its stones, and kept when goban's search bears them out.

Three files keep the converter's work:

- `report.tsv` - one line for each published problem converted: what it was found to be, its target, the search's win
  rates, its later starts. A run skips the problems it has.
  (`zbuild goban-problems-convert -- <sgf files>`, the files from `source/`.)
- `difficulty.tsv` - how hard each problem's answer is to find: the iterations the search took to settle on one of the
  book's correct first moves for good.
  (`zbuild goban-problems-convert -- --measure <sgf files>`, the files beside this one.)
- `index.zig` - generated from the two: the families, by grade and then difficulty, and the lists of kill and life
  problems, which goban.zig imports. It is rewritten by every run; it is not edited by hand.

Converted so far (Dec 22): Go Game Guru's easy and intermediate problems and 35 of its hard ones, Cho Chikun's three
volumes, and Gokyo Shumyo but for six; Hatsuyoron not at all. The converter keeps the problems its search can settle -
the table's fourth column.
