"""Compile a whole Neuronte file for the NPU: every member, one set file.

    python -m neuronte_npu.export_set --net neuronte-split-v9.nrt \
        --cell 8x16 --out DIR [--batch 64] [--dtype fp16|w8a8] \
        [--refine MARGIN] [--sim-check] [--onnx-only] [--jobs N]

Reads any Neuronte 2 distance-net file (see `netfile.py`). Each version 1
member that the file sends characters to becomes one compiled model, with a
batch no larger than its character count. The set file NAME-WxH-DTYPE.set
lists the members in the file's own order:

    neuronte-npu-set 1
    net FILE SHA256
    cell W H
    members K
    member I npu META RKNN
    member I cpu REASON

The C backend (`neuronte_npu_set_open`) checks the file's SHA-256 against
the weights it is given, routes each character with the library's own
`neuronte_route`, and draws members marked cpu with the library.
Tiled and colour members, and members no range names, stay on the CPU.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from . import convert, layout as L, netfile

SET_VERSION = 1


def plan(nf, cell_w):
    """[(member, None or the reason it stays on the CPU)]."""
    if cell_w < nf.snap_below:
        raise ValueError(f"{nf.name} snaps letters to pixels in cells narrower than {nf.snap_below} px; "
                         "the sample grid then differs per letter and cannot be compiled")
    out = []
    for m in nf.members:
        reason = None
        if m.version != 1:
            reason = m.kind
        elif not m.ranges:
            reason = "no-range"
        out.append((m, reason))
    return out


def member_layout(nf, member, cell_w, cell_h, samples=0):
    """One network over the whole cell. The tile passes scalars through."""
    stem = f"{Path(nf.name).stem}-m{member.index:03d}"
    tile = L.Tile(member.net(), None, 0, 0, cell_w, cell_h, stem)
    return L.make_layout(stem, [tile], cell_w, cell_h, samples)


def _export(job):
    path, index, w, h, samples, kw = job
    nf = netfile.load(path, kw.pop("span"))
    member = nf.members[index]
    batch = min(kw.pop("batch"), len(member.scalars))
    return index, convert.export(member_layout(nf, member, w, h, samples), batch,
                                 [{"file": nf.name, "sha256": nf.sha256}], member.scalars, **kw)


def write_set(path, nf, w, h, records):
    lines = [f"neuronte-npu-set {SET_VERSION}", f"net {nf.name} {nf.sha256}", f"cell {w} {h}",
             f"members {len(nf.members)}"]
    for m, reason in plan(nf, w):
        if reason:
            lines.append(f"member {m.index} cpu {reason}")
        else:
            stem = records[m.index]["stem"]
            lines.append(f"member {m.index} npu {stem}.meta {stem}.rknn")
    Path(path).write_text("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--net", required=True)
    ap.add_argument("--cell", required=True, help="WxH, e.g. 8x16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--samples", type=int, default=0)
    ap.add_argument("--span", help="FIRST-LAST in hex: the characters of a lone version 1 net")
    ap.add_argument("--platform", default="rk3588")
    ap.add_argument("--dtype", default="fp16", choices=("fp16", "w8a8"))
    ap.add_argument("--quant-algorithm", default="mmse", choices=("normal", "mmse", "kl_divergence"))
    ap.add_argument("--refine", type=float, default=0.0, metavar="MARGIN")
    ap.add_argument("--sim-check", action="store_true")
    ap.add_argument("--onnx-only", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args(argv)
    if not 0.0 <= args.refine < 0.5:
        raise SystemExit("--refine must be in [0, 0.5)")
    if not 1 <= args.batch <= 4096:
        raise SystemExit("batch must be 1..4096")
    w, h = map(int, args.cell.lower().split("x"))
    span = tuple(int(v, 16) for v in args.span.split("-")) if args.span else None
    nf = netfile.load(args.net, span)
    kw = dict(out_dir=args.out, batch=args.batch, span=span, platform=args.platform, dtype=args.dtype,
              quant_algorithm=args.quant_algorithm, refine=args.refine, sim=args.sim_check,
              onnx_only=args.onnx_only)
    todo = [m for m, reason in plan(nf, w) if reason is None]
    if not todo:
        raise SystemExit(f"{nf.name} has no member the NPU can draw")
    jobs = [(args.net, m.index, w, h, args.samples, dict(kw)) for m in todo]
    records = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for index, record in pool.map(_export, jobs):
            records[index] = record
            print(json.dumps(record), flush=True)
    tag = args.dtype if args.dtype == "fp16" else f"{args.dtype}-{args.quant_algorithm}"
    if args.refine:
        tag += f"-r{args.refine:g}"
    write_set(Path(args.out) / f"{Path(nf.name).stem}-{w}x{h}-{tag}.set", nf, w, h, records)


if __name__ == "__main__":
    main()
