# What runs on Render and Netlify

Two things are online on free plans: the discovery server and the page of *Just Hike*, and the old demo of shared
cursors, which has a server of its own (second half of this file).

## Just Hike: a discovery server and a page

Until Dec 27, 2026 the game was called *Outfirst Trails* and was zimr's `examples/cubyz/`; both addresses still bear
that name. Now it has a repository of its own, `simonclavet/JustHike`, which is private until the game is released. The
server is zimr's, and knows nothing of the game but the codes its players say.

| What | Address | Built from | Handed out by |
|---|---|---|---|
| Discovery server | `wss://outfirst-trails.onrender.com` | `tools/signal_server.zig` | Render, from `server/` |
| The game | `https://outfirst-trails.netlify.app` | the repository JustHike | Netlify, from an upload |

Two players say the same code to the server, and it introduces their games to each other. From then on the game goes
from player to player; only where a network allows no direct way does the server pass it on. A phone that falls asleep
meanwhile holds nobody else up (`websocket.Line` in `src/net_core.zig`). The game knows the server's address
(`public_signal_server` in its `src/net_protocol.zig`), so a page of it anywhere else, GitHub Pages say, uses it too.

The branch `online` on GitHub holds nothing but what is built, and it shares no history with `main`:

    render.yaml             tells Render what to make of `server/`
    server/Dockerfile       takes the program and starts it
    server/signal_server    the program, for x86_64 Linux
    netlify.toml            tells Netlify to hand out `site/` as it is
    site/index.html         the game as one page, of Dec 26; no upload is made from it any more

### To renew them

1. The server needs it only when one of the three files named here has changed in what it says to a game. From zimr's
   root, in one line:

       zig build-exe --name signal_server -O ReleaseSafe -target x86_64-linux-musl -fstrip --dep cli --dep net_core
           -Mroot=tools/signal_server.zig -Mcli=src/command_line.zig -Mnet_core=src/net_core.zig

   One commit with it on `online`, as `server/signal_server` with mode 100755, and a push: Render takes a new `server/`
   from there by itself, and whoever plays at that moment is thrown out.
2. The page, in JustHike's folder: `zbuild just_hike -Dplatform=web -Dmode=release`, then
   `zig-out/standalone/just_hike.html` is the game in one file.
3. Netlify is tied to no branch: each version costs credits, so one goes up only when it is wanted. That file as
   `site/index.html`, with the `netlify.toml` of `online` beside `site/`, goes into a zip, and the zip to Netlify.
   Simon's Netlify connector hands out the address for it (its operation `deploy-site`; the project is
   `outfirst-trails`), good for half an hour and for this one project:

       curl -X POST "<address>/api/v1/sites/<project's id>/builds" -F "zip=@site.zip;type=application/zip"

   The connector's own answer is an `npx` command; it is not run here (`claude.md`, "NOTHING FROM OUTSIDE RUNS ON IT").

To make the server anew, open
`https://render.com/deploy?repo=https://github.com/simonclavet/zimr/tree/online` and approve the one free service.
Should its address change, it changes in `net_protocol.zig` too, and both pages are built again.

### What Render's front does to the messages (measured on Dec 25, 2026)

- It cuts every message longer than 4096 bytes into frames of 4096, on the way to the server and on the way back. The
  server puts them together again (`websocket.MessageGatherer` in `src/net_core.zig`), and so does a browser by itself.
- When somebody leaves, the server hears of it 10 seconds later, or 20 when there was no goodbye. Until then they count
  as in the room.

### What the free plans allow (read on Dec 25, 2026)

- **Render** (its page "Deploy for Free"): the server sleeps after 15 minutes in which it hears nothing, and takes about
  a minute to wake up. The game waits for it and says so (`JoinWait`); while somebody plays, each game says a word every
  20 seconds, so that it does not fall asleep under them (`Session.sayHere` in `src/net_core.zig`). 750 hours and 5 GB
  out a month; what is used up stops until the next month. So a visitor gets one line of text from this server and no
  page.
- **Netlify** (its page "How credits work"): 300 credits a month. A new version costs 15, so there are about 20 a month,
  and a page that has used up its credits is offline until the next month. The game is 1.1 MB packed: 1000 visits cost
  about 25 credits. The credits are the whole team's: used up by the game, they take Simon's other sites offline too.
  Netlify adds a badge to a free page, at the lower right, over the button for the whole screen; it is switched off in
  the project's settings, under General (his team is old enough for that).

---

## zimr P2P — the shared-cursors demo

Your signaling server is already live on Render. This new `render_server` now
serves **three** pages from the same deployment:

- `https://your-app.onrender.com/`     -> **shared cursors** (the real demo)
- `https://your-app.onrender.com/rtc`  -> 2-peer WebRTC diagnostic (detailed log)
- `https://your-app.onrender.com/ws`   -> WebSocket signaling test

All three use the same server over the same `wss://` address.

### 1. Update your deployment
Replace **`render_server`** in your GitHub repo (same filename, commit) -> Render
auto-deploys. The `Dockerfile` is unchanged, so `render_server` is the only file
to re-upload. Wait for **Live** and the log line:
`[signal] listening on 0.0.0.0:10000 (serving page + signaling)`

### 2. The shared-cursors demo — two tabs
1. Open your Render URL. You'll see **"Shared cursors"** with the server URL
   pre-filled. In tab 1, tap **Host a new room**.
   - The panel now shows a room name like **`room: witty-5`**. That's the
     name to share.
2. Open the **same URL in a second tab**. Type that room name into **Room name**
   and tap **Join room**.

Within a second or two, **both tabs should show two cursors** — your own (a white
ring) and the other tab's (a coloured arrow labelled `peer N`), moving in real
time. **Click anywhere** to send a ripple that the other tab sees. That cursor
motion and those ripples are travelling **directly between the two tabs** over
WebRTC; the server only introduced them.

This is the whole goal in miniature: one person hosts, shares a room name, and
anyone who types it is instantly in the same shared space. On two real devices
(your phone + a friend's) it works the same way over the internet.

### 3. If the cursors don't show up
Use the diagnostic page to see where it breaks. Open **`/rtc`** in two tabs and
tap **Connect** in each — it runs the same peer-to-peer handshake but prints a
detailed step-by-step log:

```
sent offer (1234B) ... got answer (1156B) ... rtc state: connecting
channel 0 open ... channel 1 open ... rtc state: connected
```

- If `/rtc` reaches **`rtc state: connected`** with both channels open, the P2P
  layer is fine and anything wrong is in the cursor demo itself — tell me and
  I'll dig in.
- If `/rtc` stalls, the last log line says which step didn't finish (offer sent
  but no answer? stuck on `connecting`? a `remote-error:` / `offer-error:` line
  with the browser's own message?). Copy both tabs' logs and send them over —
  that points straight at the fix.
- `/ws` is the lowest level: two tabs, Connect, and you should see `WELCOME` /
  `JOINED` — confirms the signaling server itself is healthy.

### What's under the hood now
The cursor demo is built on a new session layer (`net.zig`) that handles the
whole thing for you: it joins a room, opens a direct connection to **every** peer
(a full mesh, so more than two can join), and gives the game a simple stream of
"peer joined / peer left / message" events. The cursor demo is ~380 lines on top
of that; adding more real-time games from here is mostly gameplay, not plumbing.

The session layer is hardened well beyond the demo's needs: a dropped connection
falls back to relaying through the server, a dropped signaling socket reconnects
on its own, rooms are capped at 8 players (a 9th is turned away rather than
silently breaking the mesh), there's a built-in host election if a game wants one
authority, and structured messages can be sent as typed `z.serialize`'d structs.
All of that is covered by an automated headless test suite (17 cases).

> Free-tier note: Render sleeps after ~15 min idle; the first Connect after that
> waits ~30-60s while it wakes. New in this build: if the connection drops
> mid-session (the server sleeps during a lull, or a phone switches networks),
> the demo now reconnects on its own and rebuilds the session — no refresh
> needed. Peers briefly disappear and come back a moment later.
>
> Networks: connections use Google's public STUN to go peer-to-peer directly.
> New in this build: if two peers can't reach each other directly (strict NATs,
> some corporate/mobile firewalls), their traffic now automatically falls back to
> relaying through this same server instead of failing — so those sessions still
> work, with no TURN server and nothing to configure. Direct connections are
> still preferred; the relay only kicks in when the direct one gives up.
