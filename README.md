# What is online

Nothing here is written by hand: it is built from the code in the branch `main`.

- `server/`: the discovery server (`tools/signal_server.zig`), which Render runs. `render.yaml` tells Render how.
- `site/`: the game Outfirst Trails (`examples/cubyz/`) as one page, which Netlify hands out. `netlify.toml` tells
  Netlify how.

How to renew them: `src/notes/deploy-render.md` in `main`.
