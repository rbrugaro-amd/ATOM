# SPDX-License-Identifier: MIT
"""OFFLOAD_STATE_SUPERSEDE_LAG: a superseded image is released one image later,
so every chain keeps its last two images (CPU only).

Run 20261214T0851Z (b1, supersede on): of the 131 big `no_rung_above_hbm`
recomputes, 61 sibling first turns needed an image an earlier request had
placed at that exact boundary minutes before, 26 of them a parent's prompt-end
anchor that the parent's next turn had resumed from and so released; and 19
continuations whose prompt rewrote the previous prompt's tail would have
resumed from the turn before (k-2), already released.
"""

from atom.model_engine.state_offload import StateOffloadIndex


def _index(monkeypatch, lag=True):
    monkeypatch.setenv("OFFLOAD_STATE_SUPERSEDE", "1")
    if lag:
        monkeypatch.setenv("OFFLOAD_STATE_SUPERSEDE_LAG", "1")
    else:
        monkeypatch.delenv("OFFLOAD_STATE_SUPERSEDE_LAG", raising=False)
    return StateOffloadIndex(max_cpu_entries=1000)


def _turn(idx, req, resumed, filed):
    if resumed is not None:
        idx.note_resumed(req, resumed)
    idx.note_filed(req, filed)
    idx.note_stored(filed)
    idx.forget_request(req)


def test_without_lag_the_previous_turn_goes_at_once(monkeypatch):
    idx = _index(monkeypatch, lag=False)
    _turn(idx, "a1", None, 10)
    _turn(idx, "a2", 10, 20)
    assert 10 not in idx.hashes


def test_a_chain_keeps_its_last_two_images(monkeypatch):
    idx = _index(monkeypatch)
    _turn(idx, "a1", None, 10)
    _turn(idx, "a2", 10, 20)
    assert {10, 20} <= idx.hashes, "the previous turn is held, not released"
    _turn(idx, "a3", 20, 30)
    assert 10 not in idx.hashes and {20, 30} <= idx.hashes
    _turn(idx, "a4", 30, 40)
    assert 20 not in idx.hashes and {30, 40} <= idx.hashes
    assert idx.superseded == 2
    assert idx.stats()["supersede_lag_held"] == 3


def test_a_fork_from_the_held_image_keeps_it(monkeypatch):
    """A subagent forks from the parent's previous prompt end after the
    parent's next turn landed: the held image is shared now and stays."""
    idx = _index(monkeypatch)
    _turn(idx, "p1", None, 10)
    _turn(idx, "p2", 10, 20)
    _turn(idx, "sub", 10, 99)  # fork resumes from the held image
    _turn(idx, "p3", 20, 30)
    assert 10 in idx.hashes
    assert idx.supersede_skipped_shared >= 1


def test_a_tail_rewrite_resumes_from_the_turn_before(monkeypatch):
    """Turn 3's prompt rewrites the end of turn 2's: it resumes from turn 1's
    image, which the lag kept, and its own image then supersedes that one."""
    idx = _index(monkeypatch)
    _turn(idx, "a1", None, 10)
    _turn(idx, "a2", 10, 20)
    assert idx.could_serve(10)
    _turn(idx, "a3", 10, 31)
    assert 31 in idx.hashes
