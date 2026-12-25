# Three takes for walking aside and back

For the game, where one's own character faces where one looks and walks any way (`examples/cubyz/hiker.zig`): 95
seconds of LAFAN1 on Geno to be read beside the four starter takes (`../starter/`), which hold no step aside. They are
874 KB.

| file | capture | first frame | frames read | seconds | what it is |
|---|---|---|---|---|---|
| `walk1_subject2_from_148s.ztake` | `walk1_subject2` | 8,880 | 2,340 | 39 | walking ahead, aside both ways, and back |
| `walk1_subject1_from_218s.ztake` | `walk1_subject1` | 13,080 | 1,020 | 17 | walking aside to the left for 8 s |
| `run1_subject5_from_77s.ztake` | `run1_subject5` | 4,620 | 2,340 | 39 | jogging ahead, aside both ways, and back |

They are made as the starter takes are, from the same captures:

    zig build bvh-trim -- --every=2 --root-positions-only <LaFAN resolved>/walk1_subject2.bvh assets/mocap/lafan1/aside/walk1_subject2_from_148s.ztake 8880 2340 Thumb Index Middle Ring Pinky
    zig build bvh-trim -- --every=2 --root-positions-only <LaFAN resolved>/walk1_subject1.bvh assets/mocap/lafan1/aside/walk1_subject1_from_218s.ztake 13080 1020 Thumb Index Middle Ring Pinky
    zig build bvh-trim -- --every=2 --root-positions-only <LaFAN resolved>/run1_subject5.bvh assets/mocap/lafan1/aside/run1_subject5_from_77s.ztake 4620 2340 Thumb Index Middle Ring Pinky

## How they were chosen (Dec 25)

By motion matching itself behind three sticks, sixteen sets beside each other (`geno-trainer --judge-course`): a
stroll; a walk that turns about; and a walk of eight ways, three seconds each at 1.4 m/s, with the facing held. In the
table are the speed reached, of the speed asked, and how far his facing is off. One reading a set: a few in a hundred
more or less say nothing.

| set | seconds more | aside | facing off | turning about | strolling |
|---|---|---|---|---|---|
| the four starter takes alone | 0 | 57 % | 11 degrees | 77 % | 107 % |
| and `walk1_subject2` | 39 | 75 % | 10 | 73 % | 113 % |
| and `run1_subject5` | 39 | 91 % | 9 | 80 % | 115 % |
| and `walk1_subject1`, `run1_subject5` | 56 | 89 % | 5 | 78 % | 120 % |
| **and these three** | **95** | **92 %** | **5** | **81 %** | **112 %** |
| and `walk3_subject5` beside the three | 131 | 107 % | 7 | 81 % | 108 % |
| and `walk1_subject5`, `run1_subject5` | 94 | 129 % | 9 | 85 % | 112 % |

LAFAN1's takes with a weapon held (`aiming1`, `aiming2`) are left out: he would hold his arms as if he aimed.
