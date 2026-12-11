# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The branches behind `ATOM_HIGH_PRIORITY_COMPUTE_STREAM` (ROCm/ATOM#2604 port).

The decision and the stream builders live in `compute_stream` and import
directly; a fake `torch.cuda` is all they need to run without a device. The
RapidServe pool builders are runner methods, and a CPU runner cannot import
`ModelRunner` (aiter resolves the chip on the way in), so they are compiled out
of the module source. The switch's place in `ModelRunner.__init__` is checked
against the AST.
"""

import ast
import logging
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from atom.model_engine import compute_stream as cs

FLAG = "ATOM_HIGH_PRIORITY_COMPUTE_STREAM"
ROOT = Path(__file__).resolve().parents[1]
MODEL_RUNNER = ROOT / "atom/model_engine/model_runner.py"
POOL_BUILDERS = ("create_prefill_stream_pool", "create_decode_stream_pool")


def _config(**overrides):
    return SimpleNamespace(
        **{"enable_tbo": False, "enable_tbo_decode": False, **overrides}
    )


class _FakeStream:
    """Stand-in for torch.cuda.Stream that records device and priority."""

    def __init__(self, device=None, priority=0):
        self.device = device
        self.priority = priority

    @staticmethod
    def priority_range():
        return 0, -1


class _FakeEvent:
    """The decode pool records two events; this keeps the tests off a device."""


@pytest.fixture
def cuda(monkeypatch):
    """Put the builders on a fake device; return what they did, in order."""
    calls = []
    current = {"stream": _FakeStream()}

    def set_stream(stream):
        calls.append(("set_stream", stream))
        current["stream"] = stream

    monkeypatch.setattr(cs.torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(
        cs.torch.cuda, "synchronize", lambda device=None: calls.append("synchronize")
    )
    monkeypatch.setattr(cs.torch.cuda, "set_stream", set_stream)
    monkeypatch.setattr(
        cs.torch.cuda, "current_stream", lambda device=None: current["stream"]
    )
    return calls


def test_flag_defaults_off(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    assert cs.high_priority_compute_stream_enabled(_config()) is False


def test_flag_on_without_tbo_applies(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    assert cs.high_priority_compute_stream_enabled(_config()) is True


@pytest.mark.parametrize("knob", ["enable_tbo", "enable_tbo_decode"])
def test_tbo_wins_over_the_flag(monkeypatch, caplog, knob):
    monkeypatch.setenv(FLAG, "1")
    with caplog.at_level("WARNING", logger="atom"):
        assert cs.high_priority_compute_stream_enabled(_config(**{knob: True})) is False
    assert FLAG in caplog.text


def test_flag_on_switches_this_thread_after_a_drain(cuda, monkeypatch):
    monkeypatch.setenv(FLAG, "1")

    stream = cs.enter_compute_stream(_config(), "cuda:3")

    _, high = _FakeStream.priority_range()
    assert (stream.priority, stream.device) == (high, "cuda:3")
    # A torch stream does not sync with the default stream, so the default
    # stream has to drain before the switch.
    assert cuda == ["synchronize", ("set_stream", stream)]


def test_flag_off_builds_no_stream(cuda, monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)

    assert cs.enter_compute_stream(_config(), "cuda:3") is None
    assert cuda == []


def _method_calls(cls_name: str, fn_name: str):
    """`(line, callee name)` for every call in `cls_name.fn_name`."""
    module = ast.parse(MODEL_RUNNER.read_text())
    owner = next(
        n for n in module.body if isinstance(n, ast.ClassDef) and n.name == cls_name
    )
    fn = next(
        n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == fn_name
    )
    calls = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if name:
                calls.append((node.lineno, name))
    return calls


def test_the_switch_follows_every_weight_load_and_precedes_capture():
    """The loader's threads copy on the default stream, which a non-blocking
    stream is not ordered against: switching before the model or the drafter
    is loaded leaves the init `zero_`s and `process_weights_after_loading`
    racing the copies. Everything that warms up or captures graphs must come
    after it, or the graphs' workspaces are keyed to the other stream."""
    calls = _method_calls("ModelRunner", "__init__")
    switch = [line for line, name in calls if name == "enter_compute_stream"]
    assert len(switch) == 1, "one switch, or this test checks the wrong one"
    loads = [
        line
        for line, name in calls
        if name in ("get_model", "_build_and_load_drafter")
        or "load_model" in name.lower()
    ]
    assert loads, "no model load found in __init__; have they been renamed?"
    assert switch[0] > max(loads)
    later = [
        line
        for line, name in calls
        if "capture" in name.lower() or name.startswith("warmup")
    ]
    assert all(line > switch[0] for line in later), (switch, later)


def _pool_builders():
    module = ast.parse(MODEL_RUNNER.read_text())
    owner = next(
        n
        for n in module.body
        if isinstance(n, ast.ClassDef) and n.name == "RapidServeModelRunner"
    )
    methods = [
        next(
            n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == name
        )
        for name in POOL_BUILDERS
    ]
    namespace = {
        "torch": SimpleNamespace(
            cuda=SimpleNamespace(Stream=_FakeStream, Event=_FakeEvent)
        ),
        "logger": logging.getLogger(__name__),
        "pool_fallback_stream": cs.pool_fallback_stream,
    }
    exec(  # noqa: S102 - runs the production pool builders extracted above
        compile(ast.Module(body=methods, type_ignores=[]), str(MODEL_RUNNER), "exec"),
        namespace,
    )
    return namespace


@pytest.mark.parametrize("flag", ["0", "1"])
def test_rapidserve_pools_follow_the_runner_priority(cuda, monkeypatch, flag):
    """Neither side of a disaggregated rank outranks the other, and the flag
    reaches both pools' forwards."""
    monkeypatch.setenv(FLAG, flag)
    runner = SimpleNamespace(
        device="cuda:3", config=_config(), _CU_POOL_FRACTIONS=[0.5]
    )
    for name, built in _pool_builders().items():
        if isinstance(built, types.FunctionType):
            setattr(runner, name, types.MethodType(built, runner))
    cs.enter_compute_stream(runner.config, runner.device)

    runner.create_prefill_stream_pool()
    runner.create_decode_stream_pool()

    prefill = runner._prefill_streams[None]
    decode = runner._decode_streams[None]
    expected = _FakeStream.priority_range()[1] if flag == "1" else 0
    assert (prefill.priority, decode.priority) == (expected, expected)
    assert (prefill.device, decode.device) == ("cuda:3", "cuda:3")


# The side streams the Kimi-K3.1 decode records its branches on, and the
# DSpark drafter's: the MoE's shared experts (both MoE chains), the DSA
# indexer exchange and the draft model all use the model's `alt_stream`.
_K3_STREAM_SOURCES = (
    "atom/models/kimi_k3/model.py",
    "atom/models/kimi_k3/akr_moe.py",
    "atom/model_ops/indexer/indexer_forward.py",
    "atom/spec_decode/dspark_proposer.py",
    "atom/utils/forward_context.py",
    "atom/utils/region_graph.py",
)


@pytest.mark.parametrize("path", _K3_STREAM_SOURCES)
def test_kimi_k3_side_streams_stay_at_normal_priority(path):
    """A captured branch replays on HIP's own Normal parallel streams, which
    the flag keeps off the launch queue whatever stream it was recorded on. An
    eager fork runs on the side stream itself: at Normal priority it is in a
    different queue pool from the High launch stream, so it cannot land on its
    queue either. A side stream created at High priority would share the
    launch stream's pool and bring the collision back in eager steps."""
    tree = ast.parse((ROOT / path).read_text())
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "Stream"
        ):
            assert not any(kw.arg == "priority" for kw in node.keywords), (
                f"{path}:{node.lineno} creates a side stream with a priority"
            )
