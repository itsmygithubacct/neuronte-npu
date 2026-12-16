"""tools/set-refine.py on a synthetic set (no dependencies)."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("set_refine", Path(__file__).parents[1] / "tools" / "set-refine.py")
sr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sr)


def make(tmp_path):
    (tmp_path / "x.set").write_text("neuronte-npu-set 1\nnet x.nrt 00\ncell 8 16\nmembers 3\n"
                                    "member 0 npu a.meta a.rknn\nmember 1 cpu tiled\nmember 2 npu b.meta b.rknn\n")
    (tmp_path / "a.meta").write_text("neuronte-npu-meta 1\nrefine 0.3\n")
    (tmp_path / "b.meta").write_text("neuronte-npu-meta 1\n")
    return {"set": "runs/x.set", "backend": "npu-rknn", "refined": 0,
            "members": {"0": {"flips": 0, "flip_margin": 0.0}, "2": {"flips": 3, "flip_margin": 0.0005}}}


def test_only_members_that_flip_get_a_margin(tmp_path):
    bench = make(tmp_path)
    assert sr.apply(tmp_path / "x.set", bench) == {2: 0.001}
    assert (tmp_path / "a.meta").read_text() == "neuronte-npu-meta 1\n"  # an old margin goes
    assert (tmp_path / "b.meta").read_text() == "neuronte-npu-meta 1\nrefine 0.001\n"


def test_a_flip_on_the_threshold_itself(tmp_path):
    bench = make(tmp_path)
    bench["members"]["2"]["flip_margin"] = 0.0
    assert sr.apply(tmp_path / "x.set", bench) == {2: 2.0 ** -11}


@pytest.mark.parametrize("change,why", [
    ({"backend": "cpu-fallback"}, "on the NPU"),
    ({"refined": 4}, "refinement off"),
    ({"set": "y.set"}, "not x.set"),
    ({"members": {"2": {"flips": 1, "flip_margin": 0.4}}}, "cannot be refined"),
    ({"members": {"1": {"flips": 1, "flip_margin": 0.1}}}, "not compiled members"),
])
def test_refuses(tmp_path, change, why):
    bench = make(tmp_path) | change
    with pytest.raises(ValueError, match=why):
        sr.apply(tmp_path / "x.set", bench)
