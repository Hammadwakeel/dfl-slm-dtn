"""int8 peer-exchange compression and the static exponential graph (docs/cost-aware-plan.md)."""
from __future__ import annotations

import numpy as np
import pytest

from worker.training_service import deserialize_weights, serialize_weights, topology_neighbours, topology_senders

WORKERS = tuple(f"worker{index}" for index in range(1, 9))


def test_int8_round_trip_is_close_and_about_four_times_smaller() -> None:
    rng = np.random.default_rng(0)
    weights = [rng.normal(0, 0.1, (5, 5, 16, 64)).astype(np.float32), np.zeros(64, np.float32), np.ones(3, np.float32)]
    plain = serialize_weights(weights)
    packed = serialize_weights(weights, "int8")
    assert len(packed) < 0.4 * len(plain)
    restored = deserialize_weights(packed)
    assert [w.shape for w in restored] == [w.shape for w in weights]
    assert all(w.dtype == np.float32 for w in restored)
    peak = float(np.max(np.abs(weights[0])))
    assert float(np.max(np.abs(restored[0] - weights[0]))) <= peak / 127 / 2 + 1e-7
    np.testing.assert_array_equal(restored[2], weights[2])
    np.testing.assert_array_equal(deserialize_weights(plain)[0], weights[0])


def test_malformed_int8_payloads_are_rejected() -> None:
    import io

    buffer = io.BytesIO()
    np.savez_compressed(buffer, q0=np.zeros(100, np.int8))  # scale missing
    with pytest.raises(ValueError):
        deserialize_weights(buffer.getvalue())
    with pytest.raises(ValueError):
        serialize_weights([np.zeros(3, np.float32)], "int4")


def test_exponential_graph_sends_to_log2_n_peers_and_senders_match_receivers() -> None:
    for node in WORKERS:
        out = topology_neighbours(node, WORKERS, "exponential")
        assert len(out) == 3 and node not in out
        for peer in out:
            assert node in topology_senders(peer, WORKERS, "exponential")
    assert topology_neighbours("worker1", WORKERS, "exponential") == ("worker2", "worker3", "worker5")
    assert topology_senders("worker1", WORKERS, "exponential") == ("worker5", "worker7", "worker8")
