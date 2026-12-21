# The fonts

- `atkinson_mono.ttf` - Atkinson Hyperlegible Mono, Regular, by the Atkinson Hyperlegible Mono Project Authors
  (https://github.com/googlefonts/atkinson-hyperlegible-next-mono). SIL Open Font License 1.1: its text is
  `atkinson_mono_LICENSE.txt`, which goes wherever the font goes.
- `roboto_mono.ttf` - Roboto Mono, Regular, by Christian Robertson and the Google Fonts team
  (https://fonts.google.com/specimen/Roboto+Mono). Apache 2.0: the notice is in the repository's `LICENSE`.

Every app can embed both by a module's name, `@embedFile("atkinson_mono_ttf")` and `@embedFile("roboto_mono_ttf")`:
build.zig makes those modules of the asset table's rows of the same names (`shared_file_rows`).

Until Dec 21 (asset_pipeline_plan.md, S6) they were `examples/assets/fonts/atkinson_mono.ttf`, with identical copies in
`examples/native_plot_png/font.ttf`, `tools/dag_font.ttf` and `assets/AtkinsonHyperlegibleMono-Regular.ttf`, and
`assets/RobotoMono-Regular.ttf`.
