# sds800-composite-capture

Version 1.2.0

Records 200 ms of composite video with a Siglent SDS824X HD oscilloscope and shows what the source
really sends: timing, levels, colour burst, interlace, which lines carry a picture and where on the
line it sits. Made for comparing game consoles, clones, home computers and test pattern generators.

![The page for a PAL test pattern: the whole frame with sync, burst and blanking marked](docs/frame.png)

For every capture you get

- a table in the terminal: measured, standard, result
- an HTML page: the whole frame including sync, burst and vertical blanking, the waveform of any line,
  a vectorscope, the decoded colour picture and the same numbers. One file, works offline.
- data carried in the signal, decoded roughly: teletext, closed captions, widescreen signalling (WSS), VPS, PDC and CGMS-A
- the raw samples (`.npz`), so everything can be calculated again later

There is also a [live view](#live-view): the whole frame in a window, about once a second.

Further down the same page: any line by number (it starts from the one with the most colour changes), the decoded
picture and the numbers.

![Waveform of line 97 with its colour burst enlarged beside it, the decoded picture and the table of measurements](docs/line-and-numbers.png)

The vectorscope of the same frame, and the 3 MHz stripes of the test card with the comb filter off and on:

![Vectorscope with every dot in its own colour, and beside it fine stripes that are purple and green without the comb filter and black and white with it](docs/vectorscope.png)

Teletext from a broadcaster, played by a test pattern generator and decoded from the composite signal:

<img src="docs/teletext-sample.png" width="440" alt="Top rows of a Finnish teletext page with a TV guide in colour and the letters ä and ö">

*Sample: the top of page 321 of Yle's Teksti-TV, December 2026.*

**[Open the example page](https://hatanart.github.io/sds800-composite-capture/example.html)** (3 MB) and try it: point at the
frame to read levels, click or type a line number to see its waveform.

## How it works

The scope knows nothing about the picture here. It records voltage, and everything else is worked out on the computer.

1. **Record.** The script sets the scope over the network (SCPI commands, TCP port 5025) to take 10 million samples at
   50 MSa/s, one every 20 ns. That is 200 ms: the whole picture fits in the scope's memory about five times in PAL and
   six times in NTSC, with every sync pulse, burst and blanking line.
2. **Transfer.** The samples come over as raw 16-bit numbers, about 20 MB, with a header that gives the scale in volts.
   They are saved unchanged in the `.npz`, so old captures can be analysed again without the scope.
3. **Find the lines.** Sync pulses are the lowest part of the signal. Their widths tell lines from vertical sync, and
   that gives the line numbers, the field rate and whether the source is interlaced.
4. **Measure.** Levels, burst and picture edges on every line. The burst's frequency, and how its phase changes from
   line to line, tell the colour systems apart.
5. **Decode.** Teletext, captions, WSS, VPS, PDC and CGMS-A are read from the blanking lines. The picture is drawn by putting the
   lines under each other, with the voltage as brightness and the colour decoded against the burst.

Having several frames makes it possible to compare fields. That shows, for example, a console whose every other field is
a fraction of a microsecond shorter.

## What you need

- **A Siglent SDS824X HD on the network.** That is the only model this has been tested on, with firmware
  3.8.12.1.1.6.5. Others of the SDS800X HD series may work; the script warns and carries on.
- **A 75 ohm load.** Terminate the signal with 75 ohm at the scope, the same way for every source.
  Without it all levels read about double. Two ways:
  - a BNC T on the scope's input, with the cable on one side and a 75 ohm terminator on the other: set the channel's
    probe factor to **1X**, and about 200 mV per division
  - a x10 probe across a 75 ohm resistor: set the probe factor to **10X**
- Python 3.10 or newer.

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Optionally create `settings.json` next to the script:

```json
{"host": "address of the scope", "termination": "75 ohm resistor, x10 probe across it"}
```

`termination` is only a note, stored and shown with every capture so that you know later how it was
measured. It is not used in any calculation. The probe factor is: it is read from the scope.

## Use

Connect the signal to **channel 1** and set its probe factor. For another channel, add for example `--channel 2` to
`capture` or `read`. The probe factor has to match how the signal is connected: 1X for a direct cable, 10X for a x10
probe. A wrong factor makes every level ten times too high or low. Then:

```
.venv/bin/python composite.py capture my-console --notes "title screen"
.venv/bin/python composite.py table captures/*.npz            # sources side by side
.venv/bin/python composite.py lines captures/my-console.npz 20-30
.venv/bin/python composite.py html captures/my-console.npz    # make the page again
```

A capture is 0.2 seconds long. Data that is sent only now and then can fall outside it: PDC comes about once a second, so
about one capture in five has it. Capture again until it turns up. VPS and WSS are in every frame.

To catch a certain moment, add `--wait`: the scope is set up first, and the capture starts when you press Enter. The
script says when the signal has been captured, and only then reads it from the scope.

`capture` sets everything else itself: V/div, offset, time base, memory and trigger. `--trigger PAL` or `--trigger
NTSC` starts at field 1, line 1; if that does not fire within 5 seconds the script captures anyway. `read` fetches
what a stopped scope already holds; it needs a sample rate of 20 MSa/s or more and a record of several fields.

**`capture` changes scope settings for a few seconds:** time base, memory depth, trigger, and the channel's V/div,
offset, bandwidth limit and on/off. It puts them back, reads them again and says so. The waveform that was on the
screen is lost.

## Live view

```
.venv/bin/python composite.py live
```

A window with the whole frame, sync, blanking and burst included, about once or twice a second, and the main numbers below
it. For a quick look at what a source sends, before a full capture.

<img src="docs/live.png" width="720" alt="Live view of a PAL test card, with sync and burst at the left, and vertical sync and teletext lines at the top">

`space` holds the picture, `s` makes a full capture and goes on, `p` saves the picture, `q` quits. Captures and pictures go to
`captures/`, or where `--dir` says.

- It needs a desktop and Tk. Python often comes without Tk on Linux; on Debian, Ubuntu and Mint: `sudo apt install python3-tk`.
  Everything else works without a desktop, over SSH for example.
- **Lines from two neighbouring frames can be mixed** when the source is interlaced and the picture moves. A frame counter can then
  show two numbers on top of each other: the picture is put together from 41 ms of signal that starts anywhere. `capture` shows one true frame.
- The picture looks a little pale on purpose: brightness is raised so that sync is black and blanking is dark grey.
- Levels are rough (8 bits), and the colours come from a simple decoder without a comb filter. Use a full capture to measure.
- Tapes are followed line by line.
- **The scope has the live view's settings for as long as it runs:** the same ones that `capture` changes, except the trigger type. They are
  saved to `scope-settings.json` first, and put back and checked when you quit. If the program was killed or the connection
  broke, put them back with `composite.py live --restore`.
- Tested on Linux only, with the same scope as the rest.

## Reading the numbers

- The picture and the curves show one frame, the first whole one after the start of the capture. The numbers use every
  line of the capture, 200 ms: mostly the middle value (median), so a few odd lines do not matter. Brightest and darkest
  are the extremes.
- Times are from the middle of the falling sync edge. Levels are from blanking.
- "Standard" is broadcast PAL or NTSC. Consoles are often outside it and still work on a TV: most are not
  interlaced, for instance.
- **Levels are as good as your scope, probe and resistor,** so a few percent. Good for comparing sources
  measured the same way, not a calibrated measurement.
- Frequencies are relative to the scope's own clock.
- The zoom beside the line (below it in a narrow window) enlarges the shaded part. Click or drag on the line to move it,
  or click on the picture. An orange box in the picture shows where it is.
  Close up, every dot is one sample as the scope took it.
- The **Vectorscope** button by the line number shows the colours of that line or of the whole picture, each dot in the
  colour it stands for, with boxes where 75 % colour bars belong. Each line is turned by its own burst. If bars and burst
  are too strong or too weak by the same amount, suspect the setup.
- **Y** and **C** by the line number split the line into brightness and colour. **All lines** draws every line of the picture
  on top of each other in bright green, in the zoom too, as a waveform monitor does, so one that goes too high or too low stands
  out. The chosen line is dimmed behind them. **Nearby lines** draws only the 8 nearest lines of the same field, which shows how
  the burst changes from line to line. With all lines, a standard PAL burst fills every angle: its colour frequency is 25 Hz
  higher on purpose, so the phase moves on by 0.6° a line. A home computer without that offset shows two clean waves.
- *Noise on sync* in the numbers is measured on the sync pulses, 20 MHz wide, and holds the scope's own noise too. Use it to
  compare sources captured with the same setup, not as an absolute figure.
- The **Comb filter** button changes the pictures and the vectorscope, never the numbers. With it on (the default), lines
  are compared to tell colour from fine black and white detail. Off shows what a simple TV makes of the same signal: false
  colour in fine stripes and on sharp edges. Some sources repeat the colour phase so that it cannot work. In PAL the
  button is then called **PAL delay line** and averages the colour of neighbouring lines, as an ordinary PAL TV does, which
  removes part of the false colour; in NTSC it is grey.
- Burst level depends on the setup: a badly compensated probe, splitters or a poor cable can make burst and colour
  read wrong while sync looks nearly right. Adjust the probe on the scope's 1 kHz output and measure right across the
  75 ohm load. If every source shows the same error, it is the setup.
- "Lines drawn" are lines that differ from blanking. Black at blanking level cannot be told from nothing,
  so show something bright. Teletext, captions and Macrovision-type pulses are listed separately.
- The HTML page shows teletext in colour with its block graphics, as pages with the rows the capture holds. A colour
  terminal shows them too, if its font has the Unicode sextants (U+1FB00). Set `NO_COLOR` to turn that off.
- In plain text, teletext and captions are printed as they come: printable characters as they are, everything else as
  `[hex]`. National characters show as their ASCII codes there.
  The teletext pages use the language set in the page header (western European table; some broadcasters set the wrong one) and the accented letters of packet 26.
  Caption control codes carry their short name, as in `[14 2F EOC]` (end of caption: show it), and are shown once
  although they are sent twice. 200 ms holds only a few lines of a page.
- Notes name unusual things: lines without horizontal sync, pseudo-sync and AGC pulses, inverted bursts, a missing
  front porch, short dips to sync level inside the picture, a spike that is there on empty lines too.
  A scrambled picture is shown as it is sent. **If there is a WARNING, do not trust the numbers.**
- The brightest level is only the white level if there is white on the screen.
- Lines are numbered as in the standard. Sources without interlace count from 1 in every field.

## Limits

- Recognises PAL, PAL-N, PAL-M, PAL-60, NTSC and NTSC-4.43. NTSC-J is shown as NTSC: it differs only in
  the black level, 0 instead of 54 mV. SECAM is not decoded.
- The colour decoder is simple. Coloured fringes and dots at sharp edges come from it, not from the source, most of all
  with the comb filter off.
- The subcarrier is taken to be near a standard frequency.
- Weak or badly distorted signals have had little testing.
- VHS tape: tried with one recorder and one tape, playing, paused and rewinding. The lines are then followed from pulse to
  pulse, as a TV does. The recorder's own vertical sync, one long pulse when paused or winding, is recognised and noted on
  the page. Teletext from the tape was not decoded.
- **Tested on simulated signals only,** never on a real source: Macrovision-type AGC pulses and inverted
  bursts (colour stripes), and scrambled pictures with inverted video. Teletext, closed captions, WSS, VPS, PDC, CGMS-A and a picture
  with its horizontal sync removed have been captured from real test pattern generators.

## Tests

No scope needed: `python test_analyse.py` checks the measurements on synthetic signals with known answers,
`python test_vbi.py` the decoders and unusual signals, `python test_page.py` the colour decoder and its comb filter,
`python test_ttx.py` the teletext display, `python test_tape.py` a video recorder that plays or rewinds, and
`python test_scope.py` and `python test_live.py` run a capture and the live view against a simulated scope.
`test_analyse.py` and `test_vbi.py` take a few minutes together; give case names to run only some, as in
`python test_vbi.py teletext wss`.

## License

The code and documentation of this project are released into the public domain under
[CC0 1.0 Universal](LICENSE). You can copy, modify and use them for anything, without asking.

This does not cover the test card design or the Yle teletext shown in the example page and pictures, which stay with
their owners. The teletext is there as a short, credited sample of what the decoder does.

`teletext.woff2` holds the characters teletext uses from [Bedstead](https://bjh21.me.uk/bedstead/) 3.261, a font drawn
after the SAA5050 teletext chip. Its author has released the new characters into the public domain and believes the chip's
own to be so in the United Kingdom.
