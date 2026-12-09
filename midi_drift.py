#!/usr/bin/env python3
"""midi-drift-analyzer — detect tempo / grid drift in MIDI files.

Game-music rips and format conversions (NSF/FamiTracker, XMI, tracker
exports) often produce MIDI files whose *declared* tempo and time
signature do not match the *actual* phrase period of the notes.  In a DAW
the file then starts in sync with the click and slowly drifts, or looks
like it is in an odd meter when it is not.

This tool measures, using only the Python standard library:

* declared tempo / time signature / ticks-per-quarter (TPQ)
* the quantisation unit the note onsets actually sit on, and how far
  they scatter around it (frame-quantised rips sit exactly on a unit
  that equals 1/60 s, 1/50 s, ... at the declared tempo)
* the phrase period, estimated by onset autocorrelation and refined by
  averaging the matching onset-pair distances
* the effective BPM implied by that period, and the drift you get per
  bar / over the whole file if you trust the declared values
* with ``--fix``: a corrected copy whose tick positions are rescaled so
  the measured period becomes exactly one bar at a clean target BPM

Usage:
    python3 midi_drift.py song.mid
    python3 midi_drift.py song.mid --fix fixed.mid
    python3 midi_drift.py song.mid --beats-per-bar 3   # if not 4/4
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from collections import Counter

# ---------------------------------------------------------------- MIDI I/O

def read_vlq(data: bytes, pos: int) -> tuple[int, int]:
    value = 0
    while True:
        byte = data[pos]
        pos += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, pos


def write_vlq(value: int) -> bytes:
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(out))


class Event:
    __slots__ = ("delta", "kind", "data", "status")

    def __init__(self, delta, kind, data, status=None):
        self.delta = delta      # ticks since previous event
        self.kind = kind        # 'channel' | 'meta' | 'sysex'
        self.data = data        # raw payload bytes (for meta: type+payload)
        self.status = status    # channel status byte, if kind == 'channel'


def parse_midi(raw: bytes):
    if raw[0:4] != b"MThd":
        raise ValueError("not a MIDI file (missing MThd)")
    fmt, ntracks, tpq = struct.unpack(">HHH", raw[8:14])
    if tpq & 0x8000:
        raise ValueError("SMPTE time division is not supported")
    pos = 14
    tracks = []
    for _ in range(ntracks):
        if raw[pos:pos + 4] != b"MTrk":
            raise ValueError("missing MTrk chunk")
        (length,) = struct.unpack(">I", raw[pos + 4:pos + 8])
        chunk = raw[pos + 8:pos + 8 + length]
        pos += 8 + length
        tracks.append(parse_track(chunk))
    return fmt, tpq, tracks


def parse_track(chunk: bytes) -> list[Event]:
    events = []
    pos = 0
    running = None
    while pos < len(chunk):
        delta, pos = read_vlq(chunk, pos)
        byte = chunk[pos]
        if byte == 0xFF:  # meta
            mtype = chunk[pos + 1]
            mlen, p2 = read_vlq(chunk, pos + 2)
            payload = chunk[p2:p2 + mlen]
            events.append(Event(delta, "meta", bytes([mtype]) + payload))
            pos = p2 + mlen
            running = None
        elif byte in (0xF0, 0xF7):  # sysex
            mlen, p2 = read_vlq(chunk, pos + 1)
            payload = chunk[p2:p2 + mlen]
            events.append(Event(delta, "sysex", bytes([byte]) + payload))
            pos = p2 + mlen
            running = None
        else:
            if byte & 0x80:
                status = byte
                pos += 1
                running = status
            else:
                status = running
                if status is None:
                    raise ValueError("running status without a status byte")
            n_data = 1 if (status & 0xF0) in (0xC0, 0xD0) else 2
            payload = chunk[pos:pos + n_data]
            events.append(Event(delta, "channel", bytes(payload), status))
            pos += n_data
    return events


def build_midi(fmt: int, tpq: int, tracks: list[list[Event]]) -> bytes:
    out = [b"MThd", struct.pack(">IHHH", 6, fmt, len(tracks), tpq)]
    for events in tracks:
        body = bytearray()
        for ev in events:
            body += write_vlq(max(0, int(round(ev.delta))))
            if ev.kind == "meta":
                body.append(0xFF)
                body += ev.data[0:1]
                body += write_vlq(len(ev.data) - 1)
                body += ev.data[1:]
            elif ev.kind == "sysex":
                body += ev.data[0:1]
                body += write_vlq(len(ev.data) - 1)
                body += ev.data[1:]
            else:
                body.append(ev.status)
                body += ev.data
        out.append(b"MTrk" + struct.pack(">I", len(body)) + bytes(body))
    return b"".join(out)


# ---------------------------------------------------------------- analysis

def collect(tracks):
    """Return (tempos, time_sigs, onsets_all, per-track note counts)."""
    tempos = []       # (tick, microseconds per quarter)
    time_sigs = []    # (tick, numerator, denominator-power)
    onsets = []
    counts = []
    for events in tracks:
        tick = 0
        n_notes = 0
        for ev in events:
            tick += ev.delta
            if ev.kind == "meta":
                mtype = ev.data[0]
                if mtype == 0x51 and len(ev.data) == 4:
                    tempos.append((tick, int.from_bytes(ev.data[1:4], "big")))
                elif mtype == 0x58 and len(ev.data) >= 3:
                    time_sigs.append((tick, ev.data[1], ev.data[2]))
            elif ev.kind == "channel":
                if (ev.status & 0xF0) == 0x90 and ev.data[1] > 0:
                    onsets.append(tick)
                    n_notes += 1
        counts.append(n_notes)
    return tempos, time_sigs, sorted(set(onsets)), counts


def quantisation_unit(onsets, max_unit=480, tolerance=2):
    """Largest step (in ticks) that (nearly) all onsets are a multiple of.

    tolerance allows a few ticks of humanisation / conversion scatter.
    Returns (unit, coverage) or (1, 1.0).
    """
    if len(onsets) < 8:
        return 1, 1.0
    best = (1, 1.0)
    for unit in range(2, max_unit + 1):
        hits = sum(1 for t in onsets
                   if min(t % unit, unit - t % unit) <= tolerance)
        cov = hits / len(onsets)
        if cov >= 0.99:
            best = (unit, cov)
    return best


def phrase_period(onsets, step, lo, hi):
    """Estimate the repeating phrase length by onset autocorrelation.

    For each candidate lag (a multiple of `step` in [lo, hi]) count how
    many onsets reappear one lag later (within tolerance), and take the
    lag with the highest count.  The search window is centred on the
    declared bar length, so sub-bar loops (a drum pattern repeating
    every half bar, say) do not win over the full phrase period.  The
    winning lag is refined by averaging the actual pair distances
    around it, which can give a fractional period when onsets scatter
    by a few ticks around the grid.
    Returns (period_ticks_float, score) or (None, 0).
    """
    onset_set = set(onsets)
    tol = max(2, step // 4)
    scores = {}
    lag = max(step, (lo // step) * step)
    while lag <= hi:
        score = sum(1 for t in onsets if any(
            (t + lag + d) in onset_set for d in range(-tol, tol + 1)))
        scores[lag] = score
        lag += step
    if not scores:
        return None, 0
    best = max(scores.values())
    if best < max(8, len(onsets) * 0.05):
        return None, 0
    period = min(l for l, s in scores.items() if s == best)
    # refine: average distance of onset pairs near the integer period
    diffs = []
    for t in onsets:
        for d in range(-tol, tol + 1):
            if (t + period + d) in onset_set:
                diffs.append(period + d)
                break
    refined = sum(diffs) / len(diffs) if diffs else float(period)
    return refined, best


def analyse(path, beats_per_bar=None):
    raw = open(path, "rb").read()
    fmt, tpq, tracks = parse_midi(raw)
    tempos, time_sigs, onsets, counts = collect(tracks)

    if tempos:
        first_tempo = tempos[0][1]
    else:
        first_tempo = 500000  # MIDI default 120 BPM
    bpm = 60_000_000 / first_tempo

    if time_sigs:
        num, den_pow = time_sigs[0][1], time_sigs[0][2]
        beats = beats_per_bar if beats_per_bar else num * 4 / (2 ** den_pow)
    else:
        beats = beats_per_bar if beats_per_bar else 4
    nominal_bar = tpq * beats

    unit, coverage = quantisation_unit(onsets)
    tick_seconds = 60.0 / (bpm * tpq)
    unit_seconds = unit * tick_seconds

    lo = int(nominal_bar * 0.6)
    hi = int(nominal_bar * 1.75)
    period, score = phrase_period(onsets, max(1, unit), lo, hi)

    result = {
        "file": path,
        "format": fmt,
        "tracks": len(tracks),
        "tpq": tpq,
        "declared_bpm": round(bpm, 3),
        "tempo_events": len(tempos),
        "beats_per_bar": beats,
        "nominal_bar_ticks": nominal_bar,
        "notes": sum(counts),
        "unique_onsets": len(onsets),
        "quantisation_unit_ticks": unit,
        "quantisation_coverage": round(coverage, 4),
        "unit_seconds": round(unit_seconds, 5),
    }
    # frame-rate suspicion: does one unit equal a video frame?
    for name, fps in (("NTSC 59.94", 59.94), ("60Hz", 60.0),
                      ("PAL 50Hz", 50.0), ("film 24", 24.0)):
        if abs(unit_seconds - 1 / fps) < 0.01 * (1 / fps):
            result["frame_match"] = name
            break

    if period:
        ratio = period / nominal_bar
        eff_bpm = bpm / ratio
        drift_per_bar = period - nominal_bar
        n_bars = (onsets[-1] - onsets[0]) / period if onsets else 0
        result.update({
            "phrase_period_ticks": round(period, 2),
            "period_vs_bar_ratio": round(ratio, 4),
            "effective_bpm": round(eff_bpm, 2),
            "drift_ticks_per_bar": round(drift_per_bar, 2),
            "drift_beats_over_file": round(
                drift_per_bar * n_bars / tpq, 2) if tpq else None,
            "phrase_match_score": score,
        })
        # tidy rational ratios (4/3, 7/8, ...) are a conversion-error smell
        frac = ratio
        for den in range(1, 17):
            if abs(frac * den - round(frac * den)) < 0.01:
                result["ratio_as_fraction"] = f"{round(frac * den)}/{den}"
                break
    return result, (fmt, tpq, tracks, period, bpm)


def fix(path, out_path, period, declared_bpm, tpq, beats, target_bpm=None):
    """Rescale tick positions so `period` becomes exactly one bar.

    Playback speed is preserved by setting the tempo to the effective
    BPM (or to `target_bpm`, rescaling by the extra ratio as well).
    """
    raw = open(path, "rb").read()
    fmt, tpq0, tracks = parse_midi(raw)
    nominal_bar = tpq * beats
    scale = nominal_bar / period
    eff_bpm = declared_bpm * scale
    if target_bpm:
        scale *= target_bpm / eff_bpm
        eff_bpm = target_bpm
    tempo_us = int(round(60_000_000 / eff_bpm))

    new_tracks = []
    tempo_written = False
    for events in tracks:
        new_events = []
        abs_tick = 0.0        # scaled absolute position of the next event
        prev_scaled = 0       # rounded scaled position of the last kept event
        for ev in events:
            abs_tick += ev.delta * scale
            scaled = int(round(abs_tick))
            new_delta = scaled - prev_scaled
            if ev.kind == "meta" and ev.data[0] == 0x51:
                if not tempo_written:
                    new_events.append(Event(
                        new_delta, "meta",
                        bytes([0x51]) + tempo_us.to_bytes(3, "big")))
                    tempo_written = True
                    prev_scaled = scaled
                # drop further tempo events: single-tempo output
                continue
            new_events.append(Event(new_delta, ev.kind, ev.data, ev.status))
            prev_scaled = scaled
        new_tracks.append(new_events)
    if not tempo_written:
        # put a tempo event at the head of the first track
        new_tracks[0].insert(0, Event(
            0, "meta", bytes([0x51]) + tempo_us.to_bytes(3, "big")))
    open(out_path, "wb").write(build_midi(fmt, tpq, new_tracks))
    return eff_bpm, scale


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("file")
    ap.add_argument("--beats-per-bar", type=float, default=None,
                    help="override the time signature's beats per bar")
    ap.add_argument("--fix", metavar="OUT.mid",
                    help="also write a corrected copy to OUT.mid")
    ap.add_argument("--target-bpm", type=float, default=None,
                    help="with --fix: aim for this BPM instead of the "
                         "measured effective BPM")
    ap.add_argument("--json", action="store_true", help="JSON output")
    args = ap.parse_args(argv)

    result, extra = analyse(args.file, args.beats_per_bar)
    fmt, tpq, _tracks, period, bpm = extra

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"file            : {result['file']}")
        print(f"format / tracks : {result['format']} / {result['tracks']}")
        print(f"TPQ             : {result['tpq']}")
        print(f"declared tempo  : {result['declared_bpm']} BPM "
              f"({result['tempo_events']} tempo event(s))")
        print(f"bar (declared)  : {result['beats_per_bar']} beats = "
              f"{result['nominal_bar_ticks']} ticks")
        print(f"notes / onsets  : {result['notes']} / "
              f"{result['unique_onsets']}")
        print(f"quantisation    : {result['quantisation_unit_ticks']} ticks "
              f"({result['unit_seconds']} s, coverage "
              f"{result['quantisation_coverage']:.0%})")
        if "frame_match" in result:
            print(f"frame match     : unit ~= one {result['frame_match']} "
                  f"frame  <-- frame-quantised source suspected")
        if period:
            print(f"phrase period   : {result['phrase_period_ticks']} ticks "
                  f"(x{result['period_vs_bar_ratio']} of a bar"
                  + (f", ~{result['ratio_as_fraction']}" if
                     "ratio_as_fraction" in result else "") + ")")
            print(f"effective tempo : {result['effective_bpm']} BPM")
            print(f"drift           : {result['drift_ticks_per_bar']} "
                  f"ticks/bar, {result['drift_beats_over_file']} beats "
                  f"over the whole file")
        else:
            print("phrase period   : not detected "
                  "(no clear repeating period near the bar length)")

    if args.fix:
        if not period:
            print("--fix needs a detected phrase period", file=sys.stderr)
            return 1
        eff_bpm, scale = fix(args.file, args.fix, period, bpm, tpq,
                             result["beats_per_bar"], args.target_bpm)
        print(f"fixed file      : {args.fix} "
              f"(scale x{scale:.5f}, tempo {eff_bpm:.2f} BPM)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
