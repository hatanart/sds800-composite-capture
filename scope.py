"""Siglent SDS800X HD over raw SCPI (TCP 5025): read a record, or set up a frame capture and restore.

Commands from Siglent's programming guide EN11D. That guide does not list the SDS800X HD, so the
scaling comes from the waveform preamble and must be checked once against a CSV saved by the scope.
"""
import socket
import struct
import time

import numpy as np

GRID = 10  # horizontal divisions


class Scope:
    def __init__(self, host, port=5025, timeout=15.0):
        self.s = socket.create_connection((host, port), timeout=timeout)
        self.s.settimeout(timeout)
        self.buf = bytearray()

    def close(self):
        self.s.close()

    def cmd(self, text):
        self.s.sendall(text.encode() + b"\n")

    def _fill(self):
        c = self.s.recv(1 << 18)
        if not c:
            raise ConnectionError("scope closed the connection")
        self.buf += c

    def ask(self, text):
        self.buf.clear()
        self.cmd(text)
        while b"\n" not in self.buf:
            self._fill()
        return self.buf.split(b"\n", 1)[0].decode("ascii", "replace").strip()

    def _take(self, n):
        while len(self.buf) < n:
            self._fill()
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out

    def block(self, text):
        """Query answered by a '#<n><n digits><data>' block; reads exactly the stated length."""
        self.buf.clear()
        self.cmd(text)
        lead = self._take(1)
        while lead != b"#":                     # some firmwares echo a header first
            lead = self._take(1)
        n = int(self._take(1))
        data = self._take(int(self._take(n)))
        while not self.buf.endswith(b"\n"):     # terminator: one or two line feeds
            self._fill()
        time.sleep(0.02)
        self.buf.clear()
        return data


TESTED = ("SDS824X HD",)


def identify(sc):
    """Model and firmware. The serial number in the answer is dropped on purpose."""
    p = [x.strip() for x in sc.ask("*IDN?").split(",")]
    return (p[1], p[3]) if len(p) >= 4 else (",".join(p[:1]) or "unknown", "unknown")


def parse_preamble(b):
    if b[:8] != b"WAVEDESC":
        raise ValueError(f"unexpected preamble: {b[:16]!r}")
    order = struct.unpack_from("<h", b, 34)[0]
    e = "<" if order == 0 else ">"
    g = lambda f, o: struct.unpack_from(e + f, b, o)[0]
    return dict(word=g("h", 32), order=order, points=g("i", 116), vdiv=g("f", 156), voffset=g("f", 160),
                code_per_div=g("f", 164), adc_bits=g("h", 172), dt=g("f", 176), delay=g("d", 180),
                probe=g("f", 328), bwlimit=g("h", 334))


def read_waveform(sc, channel=1, progress=None):
    """Read the whole record of a stopped scope. Returns raw int16 codes and the scaling."""
    saved = {q: sc.ask(q + "?") for q in (":WAVeform:SOURce", ":WAVeform:STARt", ":WAVeform:POINt",
                                          ":WAVeform:INTerval", ":WAVeform:WIDTh")}
    try:
        for c in (f":WAVeform:SOURce C{channel}", ":WAVeform:WIDTh WORD", ":WAVeform:INTerval 1",
                  ":WAVeform:STARt 0"):
            sc.cmd(c)
        p = parse_preamble(sc.block(":WAVeform:PREamble?"))
        total = p["points"]
        rate = float(sc.ask(":ACQuire:SRATe?"))
        tdiv = float(sc.ask(":TIMebase:SCALe?"))
        step = int(float(sc.ask(":WAVeform:MAXPoint?")))
        sc.cmd(f":WAVeform:POINt {min(step, total)}")
        parts, got = [], 0
        while got < total:
            sc.cmd(f":WAVeform:STARt {got}")
            d = np.frombuffer(sc.block(":WAVeform:DATA?"), "<i2" if p["order"] == 0 else ">i2")
            if not len(d):
                raise IOError(f"scope sent no data at point {got} of {total}")
            d = d[:total - got].astype(np.int16)
            parts.append(d)
            got += len(d)
            if progress:
                progress(got, total)
    finally:
        for q, v in saved.items():
            sc.cmd(f"{q} {v}")
    meta = dict(gain=p["vdiv"] / p["code_per_div"] * p["probe"], offset=-p["voffset"] * p["probe"],
                dt=1.0 / rate, t0=-p["delay"] - tdiv * GRID / 2, probe=p["probe"],
                bwlimit=p["bwlimit"], sample_rate=rate, preamble=p)
    return np.concatenate(parts), meta


SETUP = [":TRIGger:TYPE", ":TRIGger:VIDeo:SOURce", ":TRIGger:VIDeo:STANdard", ":TRIGger:VIDeo:SYNC",
         ":TRIGger:VIDeo:FIELd", ":TRIGger:VIDeo:LINE", ":TIMebase:SCALe", ":TIMebase:DELay",
         ":ACQuire:MMANagement", ":ACQuire:MDEPth"]
LEVEL = ":TRIGger:VIDeo:LEVel"   # the scope moves it when the video standard is set: restore it last


def restore(sc, saved, level, mode, was):
    """Put the settings back with the scope running, then read them back."""
    sc.cmd(":TRIGger:MODE AUTO")
    sc.cmd(":TRIGger:RUN")
    time.sleep(0.4)
    for q, v in reversed(list(saved.items())):
        sc.cmd(f"{q} {v}")
        time.sleep(0.15)
    sc.cmd(f":TIMebase:DELay {saved[':TIMebase:DELay']}")     # its range depends on the time base
    sc.cmd(f"{LEVEL} {level}")
    time.sleep(0.5)
    want = dict(saved, **{LEVEL: level})
    bad = [f"{q} was {v}, now {n}" for q, v in want.items() if (n := sc.ask(q + "?")) != v]
    print("NOT RESTORED: " + "; ".join(bad) if bad else "scope settings restored and checked", flush=True)
    sc.cmd(f":TRIGger:MODE {mode}")
    sc.cmd(":TRIGger:STOP" if was.lower() == "stop" else ":TRIGger:RUN")


def capture_frames(sc, channel=1, trigger="PAL", wait=5.0, progress=None, ready=None):
    """20 ms/div, 10 Mpts, 20 MHz limit. trigger: PAL, NTSC or free (no trigger condition).
    ready: called when the scope is set up, just before the capture; it may wait for the user.
    Restores every setting it changed, also after an error."""
    names = SETUP + [f":CHANnel{channel}:BWLimit"]
    saved = {q: sc.ask(q + "?") for q in names}
    level = sc.ask(LEVEL + "?")
    mode = sc.ask(":TRIGger:MODE?")
    was = sc.ask(":TRIGger:STATus?")
    used = trigger
    try:
        if was.lower() == "stop":                # memory depth is ignored while stopped
            sc.cmd(":TRIGger:MODE AUTO")
            sc.cmd(":TRIGger:RUN")
            time.sleep(0.5)
        sc.cmd(f":CHANnel{channel}:BWLimit 20M")
        sc.cmd(":TIMebase:SCALe 2.00E-02")
        sc.cmd(":TIMebase:DELay 0.00E+00")
        time.sleep(0.5)
        sc.cmd(":ACQuire:MMANagement FMDepth")
        time.sleep(0.4)
        sc.cmd(":ACQuire:MDEPth 10M")
        time.sleep(0.6)
        rate = float(sc.ask(":ACQuire:SRATe?"))
        if rate < 20e6:
            raise RuntimeError(f"scope chose {rate / 1e6:g} MSa/s, too slow for the burst")
        if trigger != "free":
            for c in ("TYPE VIDeo", f"VIDeo:SOURce C{channel}", f"VIDeo:STANdard {trigger}",
                      "VIDeo:SYNC SELect", "VIDeo:FIELd 1", "VIDeo:LINE 1", "VIDeo:LEVel " + level):
                sc.cmd(":TRIGger:" + c)
        time.sleep(0.3)
        if ready:
            ready()
        print("Capturing now ...", flush=True)
        sc.cmd(":TRIGger:MODE SINGle")           # a forced trigger only stops the scope from here
        if trigger == "free":
            time.sleep(0.2)
            sc.cmd(":TRIGger:MODE FTRIG")
        time.sleep(0.4)
        end = time.time() + wait
        while sc.ask(":TRIGger:STATus?").lower() != "stop":
            if time.time() > end:
                if used == "free":
                    raise TimeoutError("scope did not finish the capture")
                used = "free"                    # odd timing: no video trigger, take it anyway
                sc.cmd(":TRIGger:MODE FTRIG")
                end = time.time() + wait
            time.sleep(0.1)
        print("CAPTURED. The source is free again; now reading the samples from the scope.", flush=True)
        raw, meta = read_waveform(sc, channel, progress)
    finally:
        restore(sc, saved, level, mode, was)
    meta["trigger"] = used if used == trigger else f"free ({trigger} trigger did not fire)"
    return raw, meta
