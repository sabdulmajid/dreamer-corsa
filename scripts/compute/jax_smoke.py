"""Check GPU execution and numerical learning. This is not a driving result."""
import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    devices = jax.devices()
    assert any(device.platform == "gpu" for device in devices), devices
    rng = np.random.default_rng(19)
    x = jnp.asarray(rng.normal(size=(512, 64)), dtype=jnp.float32)
    target = jnp.asarray(rng.normal(size=(64, 16)), dtype=jnp.float32)
    y = x @ target
    weights = jnp.zeros((64, 16), dtype=jnp.float32)

    @jax.jit
    def update(weights):
        loss, gradient = jax.value_and_grad(lambda w: jnp.mean((x @ w - y) ** 2))(weights)
        return weights - 0.2 * gradient, loss

    start = time.perf_counter()
    losses = []
    for _ in range(100):
        weights, loss = update(weights)
        losses.append(float(loss))
    weights.block_until_ready()
    elapsed = time.perf_counter() - start
    assert np.isfinite(losses).all(), losses
    assert losses[-1] < losses[0] * 0.1, (losses[0], losses[-1])
    result = {
        "kind": "synthetic_gradient_smoke",
        "jax_version": jax.__version__,
        "devices": [str(device) for device in devices],
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "updates": len(losses),
        "seconds_including_compile": elapsed,
        "memory_stats": devices[0].memory_stats(),
    }
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
