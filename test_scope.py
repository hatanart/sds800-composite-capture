"""The whole capture path against a simulated scope: settings, transfer, restore, page.
Run: python test_scope.py"""
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

import test_analyse
from version import VERSION

CPD, PROBE = 7680.0, 10.0
START = {":TRIGger:TYPE": "EDGE", ":TRIGger:VIDeo:SOURce": "C1", ":TRIGger:VIDeo:STANdard": "PAL",
         ":TRIGger:VIDeo:SYNC": "SELect", ":TRIGger:VIDeo:FIELd": "2", ":TRIGger:VIDeo:LINE": "25",
         ":TRIGger:VIDeo:LEVel": "4.67E-02", ":TIMebase:SCALe": "1.00E-05", ":TIMebase:DELay": "3.83E-05",
         ":ACQuire:MMANagement": "AUTO", ":ACQuire:MDEPth": "1M", ":CHANnel1:BWLimit": "FULL", ":CHANnel1:OFFSet": "-7.20E-01", ":CHANnel1:SCALe": "5.00E-01",
         ":CHANnel1:SWITch": "OFF",
         ":TRIGger:MODE": "NORMal", ":WAVeform:SOURce": "C2", ":WAVeform:STARt": "0", ":WAVeform:POINt": "0",
         ":WAVeform:INTerval": "1", ":WAVeform:WIDTh": "BYTE"}


class FakeScope:
    def __init__(self, v, model):
        self.set, self.v, self.model, self.stopped = dict(START), v, model, False
        self.sample()
        self.srv = socket.create_server(("127.0.0.1", 0))
        self.port = self.srv.getsockname()[1]
        threading.Thread(target=self.serve, daemon=True).start()

    def sample(self):
        """Record at the offset of this moment; the range ends at +2044 and -2045, as in the real one."""
        self.on = self.set[":CHANnel1:SWITch"]
        self.offset = float(self.set[":CHANnel1:OFFSet"]) / PROBE
        self.gain = float(self.set[":CHANnel1:SCALe"]) / PROBE
        x = np.round((self.v / PROBE + self.offset) * CPD / self.gain / 16)
        self.codes = (np.clip(x, -2045, 2044) * 16).astype("<i2")

    def serve(self):
        c, _ = self.srv.accept()
        for line in c.makefile("rb"):
            a = self.answer(line.decode().strip())
            if a is not None:
                c.sendall(a + b"\n")

    def answer(self, t):
        block = lambda d: b"#9%09d" % len(d) + d + b"\n"
        if t == "*IDN?": return f"Siglent Technologies,{self.model},SERIAL-SECRET,1.2.3".encode()
        if t == ":TRIGger:STATus?": return b"Stop" if self.stopped else b"Trig'd"
        if t == ":ACQuire:SRATe?": return b"5.00E+07" if self.set[":ACQuire:MDEPth"] == "10M" else b"5.00E+06"
        if t == ":WAVeform:MAXPoint?": return b"5000000"
        if t == ":WAVeform:PREamble?":
            b = bytearray(346); b[:8] = b"WAVEDESC"
            for f, o, x in (("h", 32, 1), ("i", 116, len(self.codes)), ("f", 156, self.gain), ("f", 160, self.offset),
                            ("f", 164, CPD), ("h", 172, 12), ("f", 176, 2e-8), ("d", 180, 0), ("f", 328, PROBE)):
                struct.pack_into("<" + f, b, o, x)
            return block(bytes(b))
        if t == ":WAVeform:DATA?":
            i, n = int(self.set[":WAVeform:STARt"]), int(self.set[":WAVeform:POINt"])
            return block(self.codes[i:i + n].tobytes())
        if t.endswith("?"): return self.set[t[:-1]].encode()
        k, _, v = t.partition(" ")
        if k == ":TRIGger:STOP": self.stopped = True
        elif k == ":TRIGger:RUN": self.stopped = False
        elif k == ":ACQuire:MDEPth" and self.stopped: pass          # as the real one: ignored
        elif k == ":TRIGger:MODE" and v == "FTRIG":
            self.stopped = self.set[k] == "SINGle"
            if self.stopped: self.sample()
        else:
            self.set[k] = v
            if k == ":TRIGger:MODE": self.stopped = False
            if k == ":TRIGger:VIDeo:STANdard": self.set[":TRIGger:VIDeo:LEVel"] = "-1.00E-01"
        return None


def run(model, trigger, wait=False, tip=None):
    """tip: DC level of the sync tips; None leaves the signal where it fits already."""
    v, _, _ = test_analyse.synth("nes-ntsc")
    if tip is not None: v = v - v.min() + tip
    s = FakeScope(v, model)
    with tempfile.TemporaryDirectory() as d:
        cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "composite.py"), "capture", "x",
               "--host", "127.0.0.1", "--port", str(s.port), "--dir", d, "--trigger", trigger] + ["--wait"] * wait
        q = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        early, head = False, ""
        if wait:                                 # nothing may be captured before Enter
            while "Press Enter" not in head and (t := q.stdout.readline()): head += t
            time.sleep(1)
            early = s.stopped or s.set[":TRIGger:MODE"] == "SINGle"
        out, err = q.communicate("\n" if wait else None, timeout=60)
        p = subprocess.CompletedProcess(cmd, q.returncode, head + out, err)
        bad = [] if p.returncode == 0 else [p.stderr[-600:]]
        if early: bad.append("captured before Enter")
        if not 0 <= p.stdout.find("Capturing now") < p.stdout.find("CAPTURED") < p.stdout.find(" Mpts"): bad.append("messages")
        if not bad:
            z = np.load(os.path.join(d, "x.npz")); m = json.loads(str(z["meta"]))
            codes = s.codes
            if s.gain != .02 or s.on != "ON": bad.append("V/div or channel not set")
            if m["clipped"]: bad.append(f"{m['clipped']} samples cut off")
            if len(z["raw"]) != len(codes) or (z["raw"] != codes).any(): bad.append("samples differ")
            if abs(z["raw"] * m["gain"] + m["offset"] - v).max() > .001: bad.append("scaling")
            text = open(os.path.join(d, "x.html")).read() + str(m) + p.stdout
            if m.get("version") != VERSION or f"composite-capture {VERSION}" not in text: bad.append("version missing")
            if "SERIAL-SECRET" in text: bad.append("serial number stored")
            if "127.0.0.1" in text: bad.append("address stored")
            if "settings restored and checked" not in p.stdout: bad.append("no restore message")
        left = {k: (START[k], s.set[k]) for k in START if s.set[k] != START[k]}
        if left: bad.append(f"left changed: {left}")
        if ("WARNING: only tested" in p.stdout) != (model != "SDS824X HD"): bad.append("model warning")
    print(model, trigger, "wait" * wait, "" if tip is None else f"sync tips at {tip} V,", "FAIL: " + "; ".join(bad) if bad else "ok")
    return not bad


def no_video():
    """Records without video get an explanation and exit code 1, not a traceback."""
    n, good = 2_000_000, True
    wave = {"noise": np.random.default_rng(1).normal(0, 60, n), "flat": np.zeros(n),
            "square 15 kHz": np.where(np.arange(n) * 15e3 / 50e6 % 1 < .5, 8000, -8000)}
    for name, raw in wave.items():
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "x.npz")
            np.savez(f, raw=raw.astype("<i2"), meta=json.dumps(dict(gain=1.25e-4, offset=0, dt=2e-8, probe=1, source="x")))
            p = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "composite.py"),
                                "html", f], capture_output=True, text=True, timeout=60)
        ok = p.returncode == 1 and "no composite video found" in p.stderr and "Traceback" not in p.stderr
        print("no video,", name, "ok" if ok else "FAIL: " + p.stderr[-600:])
        good &= ok
    return good


if __name__ == "__main__":
    readme = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "README.md")).read()
    same = f"\nVersion {VERSION}\n" in readme
    print("README version", "ok" if same else f"FAIL: not {VERSION}")
    sys.exit(0 if all([same, no_video(), run("SDS824X HD", "free"), run("SDS1104X HD", "NTSC"),
                             run("SDS824X HD", "free", wait=True), run("SDS824X HD", "free", tip=.49),
                             run("SDS824X HD", "free", tip=-1.5)]) else 1)
