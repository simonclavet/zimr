# Voices: a work plan of its own (Dec 25, 2026)

**CLOSED on Dec 27, 2026.** The game has a repository of its own now, and this plan goes on there. Nothing is changed
here any more; this copy goes when `examples/cubyz` goes.

How players talk to each other in the forest game (`robot_oft_plan.md`, R27 and 5.8), laid out so that an agent who
knows nothing of our talk can do it alone, in the cloud too. Written by Alex. **Nothing of it starts before Simon has
said yes to it.** What he said stands in quotation marks; the rest is a proposal, and numbers marked (A) are guesses
to be tried.

## 1. What Simon wants

- Dec 25, to the question how players tell each other something (A, he points; B, he points and has a few gestures on
  keys; C, voice in the game): "A and C. Voice will be hard to do in pure zig, in web and native, but i think we can
  do it".
- So his arm points at what one looks at, which is part of card A2 and not of this plan, and one hears the others' own
  voices. There are no gestures on keys.
- What stands beside it: as little text as possible, no music, no complicated menus, "no story, no spoken lines"; four
  players at first, sixteen later; one game for the page, the phone, Windows and Linux.

## 2. What one hears

- A voice comes from the mouth of him who speaks: from the side where he stands, softer with the distance, duller when
  a hill or a wall lies between (one ray through the cubes, four times a second). The echo of a canyon comes later.
- Who speaks louder is heard farther. A voice falls by half with every doubling of the distance and goes under in the
  wind: talk at some 60 m, a shout at 200 (A). To those farther away nothing is sent.
- His head moves a little with his voice, so one sees who is speaking. No name and no sign stands over him.
- **The microphone is off until the player turns it on:** once, with a key (V) or a button on the phone. Then it stays
  open, and as long as it is open a small sign stands at the edge of the screen. The same key closes it. Friends who
  are on the telephone already do not want to hear each other twice, a page that asks for the microphone in its first
  second frightens people, and nobody may be heard without knowing it.
- Nothing is recorded and nothing is kept.

## 3. What there is, and what is missing (read in the code on Dec 25)

| | There | Missing |
|---|---|---|
| hearing | our own mixer, with loudness, side and pitch for each sound (`src/sound.zig`), on the page (`src/audio_worklet.zig`, `src/page_audio.zig`), Windows (`src/win32.zig`) and Linux (`src/alsa.zig`) | a sound that is filled while it plays |
| the microphone | nothing | the page, Windows, Linux, and the right to it in the Android app (`src/android/WebViewActivity.java`) |
| sending | between pages WebRTC, with a channel that may lose messages (channel 0 of `src/net_core.zig`), just right for a voice; where two pages do not reach each other, the small server passes their messages on | Windows and Linux have a WebSocket and no WebRTC: their voices go through the server |
| making it small | the FFT and the inverse MDCT (`src/zimrnum.zig`), a decoder for Vorbis (`src/codecs.zig`) | anything that codes sound |

**What "pure Zig" can mean here:** the microphone belongs to the browser or to the system, and so does the best echo
canceller. Everything between them is ours, and no library comes in.

## 4. How

The way of a voice: microphone, 16,000 numbers a second, pieces of 20 ms, nothing sent while he is silent, coder,
message, the listener's waiting line, decoder, the mixer.

1. **The coder** is ADPCM at first, 4 bits a number: about a hundred lines. Each message carries the coder's state at
   its beginning, so a lost one harms nothing but itself. 166 bytes every 20 ms make 66 kbit a second for each
   listener, 200 for three. A second coder comes only if sixteen players or a phone's net need it: our own on the
   MDCT, loudness and shape for each band as Opus does it, some 24 kbit a second (A). Opus itself is not ported: it is
   far larger than all the rest of this.
2. **A message:** its number, how loud it is, the coder's state, 160 bytes of voice.
3. **The waiting line.** Messages come unevenly. Each voice waits 60 ms (A), more when they come late, less when they
   come evenly. A missing piece is the last one again, fading out. Two machines' clocks never run quite alike: the
   difference is taken out or put in between the words.
4. **The microphone.** *The page:* `getUserMedia`, with the browser's own echo canceller, noise filter and level, into
   a second worklet that hands over pieces of 20 ms; written in Zig like the output (`src/bridge.zig`, c2js). It works
   only over https or on localhost. *Windows:* the capture side of the same `IAudioClient`, opened as a stream for
   communications, for which Windows can cancel the echo itself (to be looked up: on which machines). *Linux:* ALSA's
   capture stream, without a canceller. *Android:* the app asks for the microphone and passes the right on to the
   page.
5. **How late** a voice may be: 150 ms from mouth to ear in a good net, 250 at most (A).

## 5. The steps

Each is a commit of its own with its check. No step needs a graphics card, and only 3, 5 and 8 need a person with a
microphone. The voice in all other checks is made up: a buzz through three moving filters, written in the test, so
that nobody's recording is needed.

1. **`src/voice.zig`: the coder and the waiting line,** without sound and net. *Checks:* the first numbers of a coded
   piece, worked out by hand; the made-up voice comes back 20 dB above the error (A); with every fifth message lost
   nothing gets louder than the voice was; with two clocks 0.1 % apart, ten minutes long, the line never runs dry and
   never holds more than 120 ms.
2. **A sound that is filled while it plays,** in the mixer, and a small example, `voice_lab`: the made-up voice walks
   around the listener. On the page, Windows and Linux.
3. **The microphone on the page.** Chromium takes a sound file in place of a microphone
   (`--use-fake-device-for-media-stream`, `--use-file-for-fake-audio-capture`), so all but the last word is checked
   without a person. Then Simon's phone.
4. **Two pages hear each other,** also with 150 ms of delay and every twentieth message lost.
5. **Windows, then Linux.** Windows asks its user for the microphone, so Simon is there for it.
6. **Through the server,** for Windows, Linux and pages that do not reach each other. An hour of speaking is 30 MB for
   each listener: compare that with what the free server may pass on.
7. **Into the game,** when card C2 is in main: at his mouth, duller behind a hill, the head that moves, key and sign.
8. **The Android app.**

## 6. What could go wrong

- **Echo.** Who plays over loudspeakers without a canceller sends everybody their own voice back. The program knows
  how loud its own loudspeaker is just now: while the microphone hears no more than that, nothing is sent. Where the
  system cannot cancel, the sign says "headphones" once (A).
- **A keyboard, breath, wind on the microphone:** only what stands out from the room's own noise is sent.
- **An iPhone** changes its loudspeaker while the microphone is open. To be tried before step 7, on a real one.
- **Sixteen players:** each voice goes only to those within earshot.
- **Somebody is a nuisance.** One comes in by a friend's link only; still, behind Escape each player gets a switch
  that silences him for oneself (A).

## 7. Files, and how it is handed in

New: `src/voice.zig`, `examples/voice_lab/`. Added to: `src/sound.zig`, `src/page_audio.zig`, `src/audio_worklet.zig`,
`src/bridge.zig`, `src/win32.zig`, `src/alsa.zig`, `src/platform/contract.zig` and its platforms, the Android app; in
the game `together.zig`. As `robot_oft_plan.md` 7.4 says: commits on the agent's own branch, READY on the board with
its checks' numbers, and into main by Alex.
