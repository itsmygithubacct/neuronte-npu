"""Neuronte 2 files: containers, routing, whole-file export.

Needs onnxruntime, the reference library and a Neuronte 2 checkout:

    NEURONTE_LIB=/path/libneuronte.so NEURONTE_V2=/path/neuronte-v2 \
        PYTHONPATH=python python -m pytest tests

SET_BENCH=/path/neuronte_set_bench (built for this machine) also runs the C
set API, on its CPU fallback where there is no NPU.
"""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from neuronte_npu import cpu, netfile

LIB, V2, BENCH = (os.environ.get(k) for k in ("NEURONTE_LIB", "NEURONTE_V2", "SET_BENCH"))
pytestmark = pytest.mark.skipif(not (LIB and V2), reason="NEURONTE_LIB and NEURONTE_V2 not set")
WEIGHTS = Path(V2 or ".") / "weights"
FILES = sorted(p.name for p in WEIGHTS.glob("*.nrt"))
NO_NETS = {"neuronte-kilix-v1.nrt",                             # version 9: pictures
           "neuronte-ui-scaled-latin1-italic-advances-v1.nrt"}  # version 4: advances alone


@pytest.fixture(scope="module")
def lib():
    return cpu.Library(LIB)


@pytest.mark.parametrize("name", FILES)
def test_routes_match_the_library(lib, name):
    if name in NO_NETS:
        with pytest.raises(ValueError, match="holds no distance network"):
            netfile.load(WEIGHTS / name)
        return
    nf = netfile.load(WEIGHTS / name)
    # codes past U+10FFFF are the halves of wide colour pictures (neuronte_route_half)
    mine = {s: m.index for m in nf.members for s in m.scalars if s <= 0x10FFFF}
    edges = {s for first in mine for s in (first - 1, first, first + 1) if 0 <= s <= 0x10FFFF}
    for s, (member, untrained) in zip(sorted(edges), lib.routes(WEIGHTS / name, sorted(edges))):
        if s in mine:
            assert (mine[s], 0) == (member, untrained), hex(s)
        else:
            # outside the table, or the file has none and one net draws everything
            assert untrained or len(nf.members) == 1, hex(s)


def test_current_terminal_bundle():
    """The shape the README describes: split-v9's text members compile and
    only its tiled Braille stays on the CPU (members 0, 2, 3 and 4 are older
    nets its range table no longer names)."""
    from neuronte_npu import export_set
    nf = netfile.load(WEIGHTS / "neuronte-split-v9.nrt")
    cpu_only = [(m.index, why) for m, why in export_set.plan(nf, 8) if why]
    assert cpu_only == [(0, "no-range"), (2, "no-range"), (3, "no-range"), (4, "no-range"), (5, "tiled")]
    assert nf.route(0x2800).index == 5
    assert nf.route(ord("A")).version == 1


def test_snapped_letters_are_refused():
    from neuronte_npu import export_set
    nf = netfile.load(WEIGHTS / "neuronte-ui-scaled-latin1-v1.nrt")
    assert nf.snap_below > 0
    with pytest.raises(ValueError, match="snaps letters"):
        export_set.plan(nf, nf.snap_below - 1)
    assert export_set.plan(nf, nf.snap_below)


@pytest.mark.parametrize("name,cell", [
    ("neuronte-split-v9.nrt", (8, 16)),
    ("neuronte-split-v9.nrt", (9, 18)),
    ("neuronte-term-symbol-v1.nrt", (8, 16)),
    ("neuronte-wide-forms-v1.nrt", (16, 16)),
    ("neuronte-ui16-v2.nrt", (16, 32)),
])
def test_member_graphs_match_the_library(lib, name, cell):
    pytest.importorskip("onnxruntime")
    from neuronte_npu import check, export_set
    nf = netfile.load(WEIGHTS / name)
    drawn = 0
    for member, why in export_set.plan(nf, cell[0]):
        if why:
            continue
        lay = export_set.member_layout(nf, member, *cell)
        scalars = member.scalars[:12] + member.scalars[12:][-4:]
        ref = lib.coverage(lay, [WEIGHTS / name], scalars)  # the whole file, through its own router
        got = check.onnx_coverage(lay, scalars, "host", True)
        assert np.abs(got - ref).max() < 1e-3, member.index
        assert ((got >= 0.5) != (ref >= 0.5)).sum() == 0, member.index
        drawn += len(scalars)
    assert drawn


def bench(*args):
    p = subprocess.run([BENCH, *map(str, args)], capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


@pytest.mark.skipif(not BENCH, reason="SET_BENCH not set")
def test_c_set(tmp_path):
    from neuronte_npu import export_set
    net, other = WEIGHTS / "neuronte-kilix-chrome-v1.nrt", WEIGHTS / "neuronte-kilix-chrome-v2.nrt"
    export_set.main(["--net", str(net), "--cell", "8x16", "--out", str(tmp_path), "--onnx-only"])
    path, = tmp_path.glob("*.set")
    rc, out, err = bench("--set", path, "--net", net, "--rounds", 1, "--all", "--fallback")
    assert rc == 0, err
    rec = json.loads(out)
    assert rec["glyphs"] == sum(len(m.scalars) for m in netfile.load(net).members)
    assert rec["flips"] == 0
    if rec["backend"] == "cpu-fallback":  # this machine has no NPU: every glyph is the library's, and says so
        assert rec["reason"] and rec["npu_glyphs"] == 0 and rec["max_abs"] == 0
        assert bench("--set", path, "--net", net)[0] == 2  # without --fallback, opening fails
    # weights the set was not compiled from are refused, with or without fallback
    rc, _, err = bench("--set", path, "--net", other, "--fallback")
    assert rc == 2 and "not the file this set was compiled from" in err
