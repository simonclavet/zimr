# zimr

A big pile of code, that could be useful for making demos or games.

Contains idiomatic zig ports of for example raylib, imgui, physics engines, pytorch, sound libraries, etc.

All in zig including shaders, without dependencies except the compiler.

Works on windows, linux, android, webgpu.

- Overview: https://simonclavet.github.io/zimr/readme.html

- Presentation: https://simonclavet.github.io/zimr/presentation.html

- Hundreds of live demos: https://simonclavet.github.io/zimr/

## Start a project

Begin from `template/`, a starter with two small apps. It builds in place, right after
a clone:

    git clone https://github.com/simonclavet/zimr
    cd zimr/template
    zig build serve -Dplatform=web     # then open http://127.0.0.1:8081/
    zig build run -Dplatform=windows   # or natively on Windows: the first app, as a program
