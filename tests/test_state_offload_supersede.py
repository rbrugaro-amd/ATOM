# SPDX-License-Identifier: MIT
"""OFFLOAD_STATE_SUPERSEDE: a request's new CPU state image releases the image
it resumed from, and nothing else (CPU only)."""

import pytest

from atom.model_engine.state_offload import (
    StateOffloadIndex,
    StateReleaseRequest,
    state_supersede_mode,
)


class _Carrier:
    """A connector that carries touches (and so releases)."""

    def __init__(self, accept=True):
        self.accept = accept
        self.sent = []

    def enqueue_state_touches(self, hashes):
        self.sent.extend(hashes)
        return self.accept


def _index(monkeypatch, mode="1"):
    monkeypatch.setenv("OFFLOAD_STATE_SUPERSEDE", mode)
    # These pin the immediate release; the lag has its own tests.
    monkeypatch.delenv("OFFLOAD_STATE_SUPERSEDE_LAG", raising=False)
    return StateOffloadIndex(max_cpu_entries=1000)


def _turn(idx, req, resumed, filed):
    """One turn: `req` resumes from `resumed` (an HBM restore), files `filed`
    and the store of `filed` lands."""
    if resumed is not None:
        idx.note_resumed(req, resumed)
    idx.note_filed(req, filed)
    idx.note_stored(filed)
    idx.forget_request(req)


@pytest.mark.parametrize(
    "raw, mode", [(None, 0), ("", 0), ("0", 0), ("1", 1), ("2", 2), ("-3", 0)]
)
def test_mode_reads_the_env(monkeypatch, raw, mode):
    if raw is None:
        monkeypatch.delenv("OFFLOAD_STATE_SUPERSEDE", raising=False)
    else:
        monkeypatch.setenv("OFFLOAD_STATE_SUPERSEDE", raw)
    assert state_supersede_mode() == mode


def test_invalid_value_reads_as_off(monkeypatch):
    monkeypatch.setenv("OFFLOAD_STATE_SUPERSEDE", "yes")
    assert state_supersede_mode() == 0


def test_off_keeps_every_image(monkeypatch):
    idx = _index(monkeypatch, "0")
    _turn(idx, "a1", None, 10)
    _turn(idx, "a2", 10, 20)
    assert {10, 20} <= idx.hashes
    assert idx.superseded == 0
    carrier = _Carrier()
    idx.publish_touches(carrier)
    assert carrier.sent == []


def test_next_turn_releases_the_previous_turn(monkeypatch):
    idx = _index(monkeypatch)
    _turn(idx, "a1", None, 10)
    _turn(idx, "a2", 10, 20)
    assert 10 not in idx.hashes and 20 in idx.hashes
    assert idx.superseded == 1
    carrier = _Carrier()
    idx.publish_touches(carrier)
    assert carrier.sent == [StateReleaseRequest(10)]
    assert int(carrier.sent[0]) == 10
    assert idx.releases_published == 1
    # Published once.
    carrier.sent.clear()
    idx.publish_touches(carrier)
    assert carrier.sent == []


def test_a_tier_load_is_a_resume_edge(monkeypatch):
    idx = _index(monkeypatch)
    _turn(idx, "a1", None, 10)
    assert idx.request_load("a2", 10)
    idx.complete_load("a2")
    idx.note_filed("a2", 20)
    idx.note_stored(20)
    assert 10 not in idx.hashes
    assert idx.superseded == 1


def test_a_shared_prefix_is_never_released(monkeypatch):
    idx = _index(monkeypatch)
    _turn(idx, "sys", None, 10)
    idx.note_resumed("b", 10)
    idx.note_resumed("c", 10)
    idx.note_filed("b", 20)
    idx.note_stored(20)
    assert 10 in idx.hashes
    assert idx.supersede_skipped_shared == 1
    assert idx.superseded == 0


def test_a_grid_rung_is_never_released(monkeypatch):
    idx = _index(monkeypatch)
    idx.note_filed("a1", 10, grid=True)
    idx.note_stored(10)
    _turn(idx, "a2", 10, 20)
    assert 10 in idx.hashes
    assert idx.supersede_skipped_grid == 1


def test_an_image_being_loaded_is_kept(monkeypatch):
    idx = _index(monkeypatch)
    _turn(idx, "a1", None, 10)
    idx.note_resumed("a2", 10)
    idx.note_filed("a2", 20)
    # Another request has a load of 10 in flight when 20 lands.
    idx.pending_loads["other"] = 10
    idx.note_stored(20)
    assert 10 in idx.hashes
    assert idx.supersede_skipped_busy == 1


def test_a_restore_before_publish_withdraws_the_release(monkeypatch):
    idx = _index(monkeypatch)
    _turn(idx, "a1", None, 10)
    _turn(idx, "a2", 10, 20)
    assert idx.superseded == 1
    # The same image is stored again before the release went out.
    idx.note_stored(10)
    assert idx.supersede_withdrawn == 1
    carrier = _Carrier()
    idx.publish_touches(carrier)
    assert carrier.sent == []
    assert 10 in idx.hashes


def test_mode_1_does_not_chain_a_requests_own_images(monkeypatch):
    idx = _index(monkeypatch, "1")
    idx.note_filed("a", 10)
    idx.note_stored(10)
    idx.note_filed("a", 11)
    idx.note_stored(11)
    assert {10, 11} <= idx.hashes
    assert idx.superseded == 0


def test_mode_2_releases_a_requests_earlier_own_image(monkeypatch):
    idx = _index(monkeypatch, "2")
    idx.note_filed("a", 10)
    idx.note_stored(10)
    idx.note_filed("a", 11)
    idx.note_stored(11)
    assert 10 not in idx.hashes and 11 in idx.hashes
    assert idx.superseded == 1


def test_mode_2_settles_out_of_order_stores(monkeypatch):
    idx = _index(monkeypatch, "2")
    idx.note_filed("a", 10)
    idx.note_filed("a", 11)
    # The newer image reports first; the older one is settled when it lands.
    idx.note_stored(11)
    assert idx.superseded == 0
    idx.note_stored(10)
    assert 10 not in idx.hashes and 11 in idx.hashes
    assert idx.superseded == 1


def test_readmission_onto_its_own_image_keeps_the_previous_turn_edge(monkeypatch):
    idx = _index(monkeypatch, "1")
    _turn(idx, "a1", None, 10)
    idx.note_resumed("a2", 10)
    idx.note_filed("a2", 20)
    idx.note_stored(20)
    assert 10 not in idx.hashes
    # a2 is preempted and re-admitted onto its own image 20: 20 must survive
    # a2's next filing.
    idx.note_resumed("a2", 20)
    idx.note_filed("a2", 21)
    idx.note_stored(21)
    assert 20 in idx.hashes


def test_no_carrier_drops_from_the_index_only(monkeypatch):
    idx = _index(monkeypatch)
    _turn(idx, "a1", None, 10)
    _turn(idx, "a2", 10, 20)
    idx.publish_touches(object())
    assert 10 not in idx.hashes
    assert idx.releases_published == 0


def test_stats_report_the_counters(monkeypatch):
    idx = _index(monkeypatch)
    _turn(idx, "a1", None, 10)
    _turn(idx, "a2", 10, 20)
    stats = idx.stats()
    for key in (
        "superseded",
        "supersede_skipped_shared",
        "supersede_skipped_grid",
        "supersede_skipped_busy",
        "supersede_withdrawn",
        "releases_published",
    ):
        assert key in stats
    assert stats["superseded"] == 1
