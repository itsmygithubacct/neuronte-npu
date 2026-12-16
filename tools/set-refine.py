#!/usr/bin/env python3
"""Give each member of a compiled set the refinement margin it needs.

    tools/set-refine.py SET.set BENCH.json [--factor 2]

BENCH.json is the output of `neuronte_set_bench --members --refine -1` for
that set: every character of the weight file, drawn on the board with
refinement off. A member with no binary difference from the CPU library gets
no margin. One that has some gets FACTOR times the largest distance from 0.5
at which a pixel flipped, at least one fp16 step (a pixel can land on 0.5
itself), written as a "refine" line in its .meta, so the
backend recomputes on the CPU only glyphs that come that close. Run the
benchmark again afterwards (without --refine): it must report 0 flips.
"""

import argparse
import json
from pathlib import Path
import sys

STEP = 2.0 ** -11  # fp16 spacing just above 0.5

def margins(bench, factor):
    """{member: margin}, 0 for a member with no flips."""
    out = {}
    for index, m in bench["members"].items():
        margin = max(factor * m["flip_margin"], STEP) if m["flips"] else 0.0
        if margin >= 0.5:
            raise ValueError(f"member {index} cannot be refined: flips at {m['flip_margin']} from 0.5")
        out[int(index)] = margin
    return out


def apply(set_path, bench, factor=2.0):
    set_path = Path(set_path)
    if Path(bench["set"]).name != set_path.name:
        raise ValueError(f"the benchmark is of {bench['set']}, not {set_path.name}")
    if bench["backend"] != "npu-rknn" or bench["refined"]:
        raise ValueError("the benchmark must run on the NPU with refinement off (--refine -1)")
    want = margins(bench, factor)
    done = {}
    for line in set_path.read_text().splitlines():
        f = line.split()
        if len(f) != 5 or f[0] != "member" or f[2] != "npu":
            continue
        index, meta = int(f[1]), set_path.parent / f[3]
        lines = [x for x in meta.read_text().splitlines() if not x.startswith("refine ")]
        if want.get(index):
            lines.append(f"refine {want[index]:g}")
            done[index] = want[index]
        meta.write_text("\n".join(lines) + "\n")
    missing = [i for i, v in want.items() if v and i not in done]
    if missing:
        raise ValueError(f"members {missing} are not compiled members of {set_path.name}")
    return done


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("set")
    ap.add_argument("bench")
    ap.add_argument("--factor", type=float, default=2.0)
    args = ap.parse_args(argv)
    try:
        done = apply(args.set, json.loads(Path(args.bench).read_text()), args.factor)
    except ValueError as e:
        sys.exit(f"set-refine.py: {e}")
    print(json.dumps({"set": args.set, "refine": {str(k): round(v, 6) for k, v in sorted(done.items())}}))


if __name__ == "__main__":
    main()
