"""Axon Binary Format (ABF 1.83) copies of recordings.

One ABF file holds every channel of a recording, as the same 16-bit samples
that are in the recording file, with the scaling to physical units in the
header: nothing is resampled or rounded. Gap-free recordings become gap-free
ABF files, sweep protocols become episodic ABF files (one episode per sweep,
with the real start time of each sweep in the synch array). Notes become tags.

The recording file (HDF5) stays the master: it also holds the stimulus times,
the rig settings and the analysis, for which ABF has no place.

Header layout after Axon's "ABF file header" description (ABF 1.x, 6144-byte
header); the fields written here are the ones pCLAMP, pyabf and Neo read.

Command line:  python -m nmjrec.abf recording.h5 [more.h5 ...]
"""
from __future__ import annotations

import datetime as _dt
import os
import struct
import sys
import uuid
from pathlib import Path

import numpy as np

from . import __version__

BLOCK = 512
HEADER_BLOCKS = 12  # ABF 1.8x: 6144 bytes
ABF_VERSION = 1.83
MAX_CHANNELS = 16
GAP_FREE, EPISODIC = 3, 5
ADC_RESOLUTION = 32768
_CHUNK_BYTES = 8 << 20


def _text(s: str, n: int) -> bytes:
    return s.encode("latin-1", "replace")[:n].ljust(n)


def _pad(f) -> int:
    """Pad the file to a whole block; returns the number of the next block."""
    rest = -f.tell() % BLOCK
    if rest:
        f.write(bytes(rest))
    return f.tell() // BLOCK


def build_header(*, mode: int, fs: float, channels: list[dict], adc_range_v: float, n_samples: int, n_sweeps: int,
                 created: _dt.datetime, comment: str = "", synch_unit_us: float = 0.0, synch_block: int = 0,
                 n_synch: int = 0, tag_block: int = 0, n_tags: int = 0) -> bytes:
    """The 6144-byte header. ``n_samples`` is per channel and per sweep; ``channels`` have name, units, adc, scale
    (physical units per count) and offset (subtracted after scaling)."""
    nch = len(channels)
    h = bytearray(HEADER_BLOCKS * BLOCK)

    def put(fmt: str, at: int, *values) -> None:
        struct.pack_into("<" + fmt, h, at, *values)

    # group 1: file ID and size
    put("4s", 0, b"ABF ")
    put("f", 4, ABF_VERSION)
    put("h", 8, mode)
    put("i", 10, n_samples * nch * n_sweeps)  # lActualAcqLength: every sample of every channel
    put("i", 16, n_sweeps)  # lActualEpisodes
    put("i", 20, created.year * 10000 + created.month * 100 + created.day)
    put("i", 24, created.hour * 3600 + created.minute * 60 + created.second)
    put("f", 32, ABF_VERSION)  # fHeaderVersionNumber
    put("h", 36, 1)  # nFileType: ABF
    # group 2: file structure
    put("i", 40, HEADER_BLOCKS)  # lDataSectionPtr
    put("i", 44, tag_block)
    put("i", 48, n_tags)
    put("i", 92, synch_block)
    put("i", 96, n_synch)
    put("h", 100, 0)  # nDataFormat: 16-bit integers
    # group 3: trial hierarchy
    put("h", 120, nch)
    put("f", 122, 1e6 / (fs * nch))  # fADCSampleInterval: between successive samples of the multiplexed stream
    put("f", 130, synch_unit_us)
    put("f", 134, n_samples / fs)  # fSecondsPerRun
    put("i", 138, n_samples * nch)  # lNumSamplesPerEpisode
    put("i", 146, n_sweeps)  # lEpisodesPerRun
    put("i", 150, 1)  # lRunsPerTrial
    put("i", 154, 1)  # lNumberOfTrials
    # group 5: hardware
    put("f", 244, adc_range_v)
    put("f", 248, 10.0)  # fDACRange
    put("i", 252, ADC_RESOLUTION)
    put("i", 256, ADC_RESOLUTION)
    # group 6: environment
    put("16s", 294, _text("nmjrec", 16))
    put("56s", 310, _text(comment, 56))
    put("h", 366, created.microsecond // 1000)
    # group 7: channels, indexed by ADC input number
    put("16h", 378, *range(MAX_CHANNELS))  # physical to logical channel: the same number
    put("16h", 410, *([c["adc"] for c in channels] + [-1] * (MAX_CHANNELS - nch)))  # order of the data columns
    for i in range(MAX_CHANNELS):
        put("10s", 442 + 10 * i, _text(f"IN {i}", 10))
        put("8s", 602 + 8 * i, _text("V", 8))
        for at in (730, 794, 922, 1050, 4576):  # programmable gain, display gain, scale factor, signal gain, telegraph
            put("f", at + 4 * i, 1.0)
    for c in channels:
        a = c["adc"]
        put("10s", 442 + 10 * a, _text(c["name"], 10))
        put("8s", 602 + 8 * a, _text(c["units"], 8))
        put("f", 922 + 4 * a, adc_range_v / (ADC_RESOLUTION * c["scale"]))  # fInstrumentScaleFactor: volts per unit
        put("f", 986 + 4 * a, -c["offset"])  # fInstrumentOffset
    # extended group 6
    put("128s", 5154, _text(comment, 128))
    put("16s", 5282, uuid.uuid4().bytes)
    major, minor, bugfix = ([int(p) for p in __version__.split(".")[:3] if p.isdigit()] + [0, 0, 0])[:3]
    put("4h", 5798, major, minor, bugfix, 0)
    return bytes(h)


def write_abf(path: Path | str, raw, fs: float, channels: list[dict], *, adc_range_v: float, episodic: bool = False,
              sweep_start_s=None, created: _dt.datetime | None = None, comment: str = "",
              notes: list[tuple[float, str]] | None = None) -> Path:
    """Write int16 samples as an ABF file. Replaces an existing ABF of that name.

    ``raw`` is [frames, channels] (gap-free) or [sweeps, frames, channels]
    (episodic): a numpy array or an h5py dataset, read in pieces.
    """
    path = Path(path)
    nch = len(channels)
    if not 1 <= nch <= MAX_CHANNELS:
        raise ValueError(f"An ABF file holds 1 to {MAX_CHANNELS} channels, not {nch}.")
    if len({c["adc"] for c in channels}) != nch or any(not 0 <= c["adc"] < MAX_CHANNELS for c in channels):
        raise ValueError("ABF needs every channel on its own ADC input, numbered 0 to 15.")
    if raw.ndim != (3 if episodic else 2) or raw.shape[-1] != nch:
        raise ValueError(f"Data of shape {tuple(raw.shape)} do not fit {nch} channel(s).")
    n_sweeps = raw.shape[0] if episodic else 1
    n_samples = raw.shape[-2]
    if n_samples * nch * n_sweeps >= 2 ** 31:
        raise ValueError("The recording is too long for an ABF 1 file (2147 million samples).")
    created = created or _dt.datetime.now()
    unit_us = 1e6 / (fs * nch)  # synch array and tag times are counted in these: one multiplexed sample
    notes = list(notes or [])
    part = path.with_name(path.name + ".part")
    with open(part, "wb") as f:
        f.write(bytes(HEADER_BLOCKS * BLOCK))
        rows = max(1, _CHUNK_BYTES // max(1, 2 * nch * (n_samples if episodic else 1)))
        for a in range(0, raw.shape[0], rows):
            f.write(np.ascontiguousarray(raw[a:a + rows], dtype="<i2").tobytes())
        synch_block = n_synch = tag_block = 0
        if episodic:
            starts = np.zeros(n_sweeps) if sweep_start_s is None else np.asarray(sweep_start_s, dtype=float)
            if len(starts) != n_sweeps:
                raise ValueError("One start time is needed per sweep.")
            synch_block, n_synch = _pad(f), n_sweeps
            synch = np.empty((n_sweeps, 2), dtype="<i4")
            synch[:, 0] = np.round(starts * 1e6 / unit_us)  # lStart, in synch time units
            synch[:, 1] = n_samples * nch  # lLength, in samples
            f.write(synch.tobytes())
        if notes:
            tag_block = _pad(f)
            for t, text in notes:
                f.write(struct.pack("<i56shh", int(round(t * 1e6 / unit_us)), _text(text, 56), 0, 0))
        _pad(f)
        f.seek(0)
        f.write(build_header(mode=EPISODIC if episodic else GAP_FREE, fs=fs, channels=channels,
                             adc_range_v=adc_range_v, n_samples=n_samples, n_sweeps=n_sweeps, created=created,
                             comment=comment, synch_unit_us=unit_us, synch_block=synch_block, n_synch=n_synch,
                             tag_block=tag_block, n_tags=len(notes)))
    os.replace(part, path)
    return path


def export_abf(recording_path: Path | str, abf_path: Path | str | None = None) -> Path:
    """Write the ABF copy of a recording file, next to it unless ``abf_path`` is given."""
    from .storage import Recording

    recording_path = Path(recording_path)
    out = Path(abf_path) if abf_path else recording_path.with_suffix(".abf")
    with Recording(recording_path) as rec:
        m = rec.meta
        parts = [str(m.get("preparation", "")), str(m.get("muscle", "")),
                 f"fibre {m['fibre']}" if m.get("fibre") else "", str(m.get("comment", ""))]
        try:
            created = _dt.datetime.fromisoformat(rec.created).replace(tzinfo=None)
        except ValueError:
            created = _dt.datetime.fromtimestamp(recording_path.stat().st_mtime)
        return write_abf(out, rec.raw, rec.fs, rec.channels, adc_range_v=rec.adc_range_v,
                         episodic=rec.mode == "episodic", sweep_start_s=rec.sweep_start_s, created=created,
                         comment=" ".join(p for p in parts if p), notes=rec.notes)


def main(argv: list[str] | None = None) -> int:
    paths = sys.argv[1:] if argv is None else argv
    if not paths:
        print(__doc__)
        return 2
    for p in paths:
        print(export_abf(p))
    return 0


if __name__ == "__main__":
    sys.exit(main())
