
"""
board_link.py -- talk to the doorbell board (Assignments 3 and 4).
"""

import argparse
import struct
import sys
import time
import zlib

import numpy as np

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    sys.exit("pip install pyserial")


def frame(kind, seq, payload=b""):
    body = kind.encode() + struct.pack("<IH", seq, len(payload)) + payload
    return b"\xA5\x5A" + body + struct.pack("<I", zlib.crc32(body))


class Board:
    def __init__(self, port, timeout=15.0):
        self.s = serial.Serial(port, 921600, timeout=timeout)
        time.sleep(0.3)
        self.s.reset_input_buffer()

        if self.cmd("PING") != "PONG":
            self.s.write(b"\n")
            time.sleep(0.2)
            self.s.reset_input_buffer()

            if self.cmd("PING") != "PONG":
                raise RuntimeError(
                    f"no PONG from {port}: is the sketch uploaded, "
                    "and is this the right port?"
                )

    def close(self):
        self.s.close()

    def cmd(self, line, timeout=None):
        self.s.write((line + "\n").encode())

        old = self.s.timeout

        if timeout:
            self.s.timeout = timeout

        try:
            while True:
                r = self.s.readline().decode(errors="replace").strip()

                if not r:
                    raise TimeoutError(f"no answer to {line!r}")

                return r
        finally:
            self.s.timeout = old

    def info(self):
        r = self.cmd("INFO")

        if not r.startswith("INFO "):
            raise RuntimeError(r)

        d = dict(kv.split("=", 1) for kv in r[5:].split())

        return {
            k: int(v) if v.lstrip("-").isdigit() else v
            for k, v in d.items()
        }

    def _read_frame(self):
        skipped = bytearray()

        while True:
            b = self.s.read(1)

            if not b:
                print(
                    "DEBUG: bytes before timeout:",
                    repr(skipped.decode("utf-8", errors="replace"))
                )
                raise TimeoutError("the board stopped answering")

            if b == b"\xB5":
                second = self.s.read(1)

                if second == b"\x5B":
                    break

                skipped.extend(b)
                skipped.extend(second)
            else:
                skipped.extend(b)

        hdr = self.s.read(7)
        if len(hdr) != 7:
            raise IOError("incomplete frame header")

        kind = chr(hdr[0])
        seq, n = struct.unpack("<IH", hdr[1:])

        payload = self.s.read(n)
        if len(payload) != n:
            raise IOError("incomplete frame payload")

        crc_bytes = self.s.read(4)
        if len(crc_bytes) != 4:
            raise IOError("incomplete frame CRC")

        crc, = struct.unpack("<I", crc_bytes)

        if zlib.crc32(hdr + payload) != crc:
            raise IOError("bad frame CRC")

        return kind, seq, payload

    def stream(self, windows):
        r = self.cmd("STREAM")

        if not r.startswith("READY"):
            raise RuntimeError(r)

        out = []

        for i, w in enumerate(windows):
            w = np.asarray(w, dtype="<i2")

            packet = frame("D", i, w.tobytes())
            sent = 0
            for off in range(0, len(packet), 32):
                chunk = packet[off:off + 32]
                sent += self.s.write(chunk)
                self.s.flush()
                __import__("time").sleep(0.002)

            print(f"Window {i}: packet={len(packet)} bytes, sent={sent} bytes")

            kind, seq, p = self._read_frame()

            # NEW: show the board summary if it arrives instead of a prediction.
            if kind == "S":
                summary = p.decode(errors="replace")
                raise IOError(
                    f"Board sent summary before prediction {i}.\n"
                    f"Board summary: {summary}\n"
                    "Check frames_ok, bad_crc, bad_len and predictions."
                )

            if kind != "P" or seq != i:
                raise IOError(
                    f"expected prediction {i}, got {kind} {seq}"
                )

            us, cls, n = struct.unpack("<IBB", p[4:10])

            out.append(
                dict(
                    cls=cls,
                    us=us,
                    scores=list(
                        struct.unpack(f"<{n}f", p[10:10 + 4 * n])
                    )
                )
            )

        self.s.write(frame("E", len(windows)))

        summary = self.s.readline().decode(errors="replace").strip()

        if not summary.startswith("SUMMARY"):
            raise IOError(f"expected text summary, got: {summary!r}")

        return out, summary


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--port")
    ap.add_argument("what", choices=["ports", "info", "send"])
    ap.add_argument("line", nargs="?")

    a = ap.parse_args()

    if a.what == "ports":
        for p in serial.tools.list_ports.comports():
            print(p.device, "-", p.description)
        return

    if not a.port:
        sys.exit("give --port")

    b = Board(a.port)

    try:
        if a.what == "info":
            for k, v in b.info().items():
                print(f"{k:14s} {v}")
        else:
            print(b.cmd(a.line, timeout=60))
    finally:
        b.close()


if __name__ == "__main__":
    main()


