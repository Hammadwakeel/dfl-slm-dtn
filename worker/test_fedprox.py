"""FedProx proximal step of local training (worker.training_service._proximal_callback)."""

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from worker.training_service import _proximal_callback  # noqa: E402


def _distance_after_fit(mu: float) -> float:
    tf.keras.utils.set_random_seed(7)
    model = tf.keras.Sequential([tf.keras.Input((4,)), tf.keras.layers.Dense(3)])
    model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.1),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    anchor = [w.numpy().copy() for w in model.trainable_weights]
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(64, 4)).astype("float32"), rng.integers(0, 3, 64)
    callbacks = [_proximal_callback(tf, model, mu)] if mu else []
    model.fit(x, y, epochs=3, batch_size=8, shuffle=False, verbose=0, callbacks=callbacks)
    return float(sum(np.sum((w.numpy() - a) ** 2) for w, a in zip(model.trainable_weights, anchor)))


def test_proximal_step_keeps_local_weights_closer_to_the_round_start() -> None:
    free, prox = _distance_after_fit(0.0), _distance_after_fit(1.0)
    assert prox < free
    assert _distance_after_fit(5.0) < prox  # a larger mu pulls harder
