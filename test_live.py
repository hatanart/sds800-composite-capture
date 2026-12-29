"""The live view against a simulated scope: picture, settings restored, trouble on the way. Run: python test_live.py [cases]
Needs no scope and opens no window."""
import json
import os
import queue
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types

import numpy as np

import live
import picture
import test_analyse
import test_scope

V = {}


def video(kind):
    if kind not in V:
        V[kind] = test_analyse.synth(kind)[0]
    return V[kind]


class Fake(test_scope.FakeScope):
    """As test_scope's, with more than one connection, byte transfers and trouble on request."""

    def __init__(self, v, trouble=None):
        self.v, self.trouble, self.reads, self.early, self.connections = v, trouble, 0, 0, 0
        super().__init__(v, "SDS824X HD")

    def serve(self):
        while True:
            c, _ = self.srv.accept()
            self.connections += 1
            try:
                for line in c.makefile("rb"):
                    a = self.answer(line.decode().strip())
                    if a is not None: c.sendall(a + b"\n")
            except OSError:
                pass

    def answer(self, t):
        if self.set[":ACQuire:MDEPth"] == "1M" and self.set[":TIMebase:SCALe"] == "5.00E-03":
            if t == ":ACQuire:SRATe?": return b"2.00E+07"
            if t == ":WAVeform:DATA?":
                self.reads += 1
                self.early += not self.stopped
                if self.trouble == "empty" and self.reads == 3: return b"#9000000000\n"
                n = int(self.set[":WAVeform:POINt"])
                q = np.arange(n) * 2.5 + 1e6 * (self.reads % 3)
                d = np.interp(q, np.arange(len(self.codes)), self.codes)
                d = np.round(d / 256).clip(-128, 127).astype(np.int8).tobytes()
                return b"#9%09d" % len(d) + d + b"\n"
        return super().answer(t)


def differs(s):
    return {k: (test_scope.START[k], s.set[k]) for k in test_scope.START if s.set[k] != test_scope.START[k]}


def result(name, bad):
    print(name, "FAIL: " + "; ".join(map(str, bad)) if bad else "ok", flush=True)
    return not bad


def feed(kind, trouble=None, frames=4, tip=None):
    """tip: DC level of the sync tips, as from a recorder whose output would be cut off."""
    v = video(kind)
    s = Fake(v if tip is None else v - v.min() + tip, trouble)
    live.KEEP = os.path.join(tempfile.mkdtemp(), "keep.json")
    w = live.Worker(types.SimpleNamespace(host="127.0.0.1", port=s.port, channel=1, dir="captures"))
    w.start()
    got, errors, end = [], [], time.time() + 25
    while time.time() < end and len(got) < frames and w.is_alive():
        try: m = w.out.get(timeout=.5)
        except queue.Empty: continue
        if m.get("picture") is not None: got.append(m)
        if "error" in m: errors.append(m["error"])
    during = differs(s)
    w.closing = True; w.stop.set(); w.join(15)
    bad = []
    if left := differs(s): bad.append(f"left changed {left}")
    if os.path.exists(live.KEEP): bad.append("settings file left")
    if s.early: bad.append("data asked for while the scope was running")
    if trouble:
        if not errors: bad.append("no error shown")
    else:
        if errors or len(got) < frames: bad.append(f"{len(got)} pictures, {errors}")
        elif not during: bad.append("test proves nothing: settings never changed")
        else:
            want = dict(zip(("pal-i", "ntsc-i", "nes-ntsc", "pal-p"), ("312.5 lines per field · interlaced", "262.5 lines per field · interlaced", "262.0 lines per field · not", "312.0 lines per field · not")))[kind]
            for m in got:
                if "CUT OFF" in m["text"]: bad.append("cut off")
                if want not in m["text"] or ("PAL" in m["text"]) != ("pal" in kind): bad.append(m["text"])
    return result(f"{kind} {trouble or ''}{'' if tip is None else f'sync tips at {tip} V'}", bad)


def colours():
    """A red block must come out red, at any starting point of the record."""
    def scene(v, x, n, ln, burst):
        s = np.where(ln % 2, 1, -1)
        v += ((n % 313 > 100) & (n % 313 < 200) & (x > 20) & (x < 40)) * .2 * np.cos(2 * np.pi * 4.43361875 * (x + ln * 64.0 - 3333.0) + s * np.radians(103.5))
    v = test_analyse.synth("pal-i", post=scene)[0]
    bad = []
    for start in [*range(0, 40000, 13300), 36640, 36700, 36800, 56620, 56760]:      # us; the last ones inside a vertical sync
        q = np.arange(int(41.2e3 * 20)) * 2.5 + start * 50
        p, i = picture.frame(np.interp(q, np.arange(len(v)), v), 20.0)
        r, g, b = np.median(p[230:370, int(22 * 20):int(40 * 20)].reshape(-1, 3), 0)
        if not (r > g + 60 and r > b + 60): bad.append(f"start {start}: {r:.0f} {g:.0f} {b:.0f}")
        if p[60:, int(1.8 * 20):int(5 * 20)].max() > 60: bad.append(f"start {start}: no sync at the left edge")
        if i["missing"]: bad.append(f"start {start}: {i['missing']} lines missing")
    return result("colours and seams", bad)


def tapes():
    """A tape is followed line by line; a computer with the same long vertical sync is not called a tape."""
    import test_tape
    bad = []
    for kind in ("wind", "play", "steady"):
        v = test_tape.tape(kind)
        for start in (0, 9000, 31000, 47300):
            q = np.arange(int(41.2e3 * 20)) * test_tape.FS / 20 + start * test_tape.FS
            p, i = picture.frame(np.interp(q, np.arange(len(v)), v), 20.0, colour=False)
            x = np.arange(p.shape[1]) / 20 + picture.X0
            rows = p[(40 if kind != "play" else 60):(290 if kind != "play" else 580), (x > 28) & (x < 33), 1].astype(float)
            m = rows > 185; at = (m * x[(x > 28) & (x < 33)]).sum(1) / np.maximum(m.sum(1), 1)          # an upright bar
            share = np.mean(abs(at - 30.5) < .15)
            if share < .97: bad.append(f"{kind} {start}: bar straight on {share:.0%} of the lines")
            if (i["tape"], i["long"]) != (kind != "steady", kind == "wind"): bad.append(f"{kind} {start}: {i['tape']} {i['long']}")
    return result("tapes", bad)


def nothing():
    bad = []
    for name, v in dict(noise=np.random.default_rng(1).normal(0, .01, 824000), flat=np.zeros(824000), square=np.where(np.arange(824000) * .015 / 20 % 1 < .5, 2., 0)).items():
        try: picture.frame(v, 20.0); bad.append(name + ": no error")
        except ValueError: pass
        except Exception as e: bad.append(f"{name}: {e!r}")
    return result("no video", bad)


def killed():
    """SIGKILL leaves the settings file; --restore puts everything back."""
    s = Fake(video("pal-p")); keep = os.path.join(live.HERE, "scope-settings.json")
    if os.path.exists(keep): return result("killed", ["a real settings file is there: not touched"])
    cmd = [sys.executable, "-c", f"import sys,types;sys.path.insert(0,{live.HERE!r});import live;f=live.Feed('127.0.0.1',{s.port},1);f.setup();f.volts();import os;os.kill(os.getpid(),9)"]
    subprocess.run(cmd, timeout=30); changed = differs(s)
    refuse = subprocess.run([sys.executable, os.path.join(live.HERE, "composite.py"), "live", "--host", "127.0.0.1", "--port", str(s.port)], capture_output=True, text=True, timeout=30)
    r = subprocess.run([sys.executable, os.path.join(live.HERE, "composite.py"), "live", "--restore", "--host", "127.0.0.1", "--port", str(s.port)], capture_output=True, text=True, timeout=30)
    bad = []
    if not changed: bad.append("nothing was changed")
    if refuse.returncode == 0 or "--restore" not in refuse.stderr: bad.append("started anyway")
    if r.returncode or differs(s) or os.path.exists(keep): bad.append(f"not restored: {differs(s)} {r.stderr[-300:]}")
    return result("killed, then --restore", bad)


def windowless():
    """Without a desktop: a clear message, and the scope is not even connected to."""
    s = Fake(np.zeros(1000))
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
    r = subprocess.run([sys.executable, os.path.join(live.HERE, "composite.py"), "live", "--host", "127.0.0.1", "--port", str(s.port)], capture_output=True, text=True, timeout=30, env=env)
    bad = []
    if r.returncode != 1 or "live view needs" not in r.stderr or "Traceback" in r.stderr: bad.append(f"{r.returncode} {r.stderr[-300:]}")
    if s.connections or differs(s): bad.append("the scope was touched")
    return result("no desktop", bad)


CASES = {"no desktop": windowless, "pal-i": lambda: feed("pal-i"), "ntsc-i": lambda: feed("ntsc-i"), "nes-ntsc": lambda: feed("nes-ntsc"), "pal-p": lambda: feed("pal-p"),
         "empty": lambda: feed("pal-p", "empty"), "recorder": lambda: feed("pal-i", tip=.49), "colours": colours, "tapes": tapes, "nothing": nothing, "killed": killed}
if __name__ == "__main__":
    sys.exit(0 if all([CASES[c]() for c in sys.argv[1:] or CASES]) else 1)
