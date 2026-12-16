"""Read any Neuronte distance-net file and say which member draws what.

A Neuronte 2 file holds its networks in one of these containers, all read
here the way `neuronte_open` reads them:

    version 1  one distance network
    version 2  a bundle: members, a range table and an optional gate
    version 5  a drawing file: nets or one bundle, beside advance (4, 8) and
               letter-edge (7) tables
    version 6  a tiled net (Braille and block characters in recent bundles)
    version 3  a colour net

Only version 1 members can be compiled for the NPU (see `graph.py`). The
others are listed so that a set can send their characters to the CPU library
instead of leaving them out.
"""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import struct

from . import nrt

MAGIC = b"NEURONTE"
KINDS = {1: "distance", 3: "colour", 6: "tiled"}


@dataclass(frozen=True)
class Member:
    """One member net, numbered as `neuronte_route` numbers it."""

    index: int
    version: int
    data: bytes
    ranges: tuple  # ((first, last), ...): the scalars the file sends here

    @property
    def kind(self):
        return KINDS[self.version]

    @property
    def scalars(self):
        return [s for first, last in self.ranges for s in range(first, last + 1)]

    def net(self):
        return nrt.read_net(self.data)


@dataclass(frozen=True)
class NetFile:
    name: str
    sha256: str
    members: tuple
    snap_below: int  # letters are snapped in cells narrower than this; 0 = never

    def route(self, scalar):
        """The member whose ranges hold `scalar`, or None (the gate and the
        fallback net are the C library's business)."""
        for m in self.members:
            if any(first <= scalar <= last for first, last in m.ranges):
                return m
        return None


def _version(data):
    if len(data) < 12 or data[:8] != MAGIC:
        raise ValueError("not a Neuronte image")
    return struct.unpack_from("<I", data, 8)[0]


def _bundle(data):
    k, r, _fallback, g = struct.unpack_from("<4I", data, 12)
    lens = struct.unpack_from(f"<{k}I", data, nrt.BUNDLE_HEAD)
    off = nrt.BUNDLE_HEAD + 4 * k
    ranges = [[] for _ in range(k)]
    for i in range(r):
        first, last, net = struct.unpack_from("<3I", data, off + 12 * i)
        if net >= k or first > last:
            raise ValueError("invalid range table")
        ranges[net].append((first, last))
    off += 12 * r
    if g:
        off += 4 * (nrt.NMASK + g * nrt.CODE + g + k * g + k)
    members = []
    for i, n in enumerate(lens):
        part = data[off:off + n]
        members.append(Member(i, _version(part), part, tuple(ranges[i])))
        off += n
    if off != len(data):
        raise ValueError("bundle length does not match its directory")
    return members


def _runs(scalars):
    out = []
    for s in sorted(scalars):
        if out and s == out[-1][1] + 1:
            out[-1][1] = s
        else:
            out.append([s, s])
    return tuple((a, b) for a, b in out)


def _drawing(data):
    """(members, snap threshold) of a version 5 file."""
    count = struct.unpack_from("<I", data, 12)[0]
    nets, bundle, advances, snap = [], None, [], 0
    for i in range(count):
        off, n = struct.unpack_from("<2I", data, 16 + 8 * i)
        part = data[off:off + n]
        if len(part) != n:
            raise ValueError("drawing file is truncated")
        v = _version(part)
        if v == 2:
            bundle = _bundle(part)
        elif v in KINDS:
            nets.append((v, part))
        elif v in (4, 8):
            record = 12 if v == 8 else 8
            advances = [struct.unpack_from("<I", part, 32 + record * j)[0]
                        for j in range(struct.unpack_from("<I", part, 24)[0])]
        elif v == 7:
            snap = struct.unpack_from("<I", part, 12)[0]
        else:
            raise ValueError(f"version {v} member in a drawing file")
    if bundle is not None:
        return bundle, snap
    # With no bundle the first net draws every scalar; the advance table
    # names the ones the file is meant for.
    return [Member(i, v, part, _runs(advances) if i == 0 else ()) for i, (v, part) in enumerate(nets)], snap


def parse(data, name, span=None):
    """`span` = (first, last) names the characters of a lone version 1 net,
    which carries no table of its own."""
    v, snap = _version(data), 0
    if v == 2:
        members = _bundle(data)
    elif v == 5:
        members, snap = _drawing(data)
    elif v in KINDS:
        ranges = (span,) if span else ()
        if v == 6:
            ranges = (struct.unpack_from("<2I", data, 24),)
        members = [Member(0, v, data, ranges)]
    else:
        raise ValueError(f"a version {v} file holds no distance network")
    for m in members:
        if m.version not in KINDS:
            raise ValueError(f"unsupported member version {m.version}")
    return NetFile(name, hashlib.sha256(data).hexdigest(), tuple(members), snap)


def load(path, span=None):
    return parse(Path(path).read_bytes(), Path(path).name, span)
