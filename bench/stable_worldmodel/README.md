# Use a Stable Worldmodel predictor

This optional [adapter](adapter.py) lets a model that implements Stable Worldmodel's
[Dynamics protocol](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/stable_worldmodel/protocols.py#L72-L105)
forecast the effect of Corsa controls. It takes one proposed sequence at a time.
It needs a **readout**, a function that converts the model's predicted features
into forward speed and yaw rate. The [standard benchmark](../README.md) runs
independently of this integration.

## Test the connection

Run from the repository root. Use a separate Python environment with PyTorch.
On a CPU-only machine, install the [CPU build of PyTorch and torchvision](https://pytorch.org/get-started/locally/)
in this environment first if you want to avoid CUDA packages.

```sh
python3.11 -m venv .venv-bench-swm
. .venv-bench-swm/bin/activate
python -m pip install -r bench/stable_worldmodel/requirements.txt
python -m unittest bench.stable_worldmodel.test_adapter
```

The tests use the actual [LeWM rollout loop](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/stable_worldmodel/wm/lewm/lewm.py#L79-L120)
with small deterministic test layers. They check frame and command alignment,
readout shape, branch independence and reset. They make no claim about a
trained LeWM model. All three tests should run. A missing installation
skips the tests. An upstream warning about missing Atari environments does
not affect the tests.

We tested this on CPU with Python 3.11.12, PyTorch 2.5.1, torchvision 0.20.1,
NumPy 1.26.4, einops 0.8.0 and Gymnasium 1.4.0. The pinned source identifies
itself as Stable Worldmodel 0.1.1. Use the revision in [requirements.txt](requirements.txt)
because the PyPI release with that version has different dependencies.

## Connect a checkpoint

Create a factory in an importable module. Replace `my_checkpoint` with your
loader. Put preprocessing for your checkpoint inside its model wrapper.

```python
from bench.stable_worldmodel.adapter import Adapter
from my_checkpoint import load_model_and_readout


def make():
    model, readout = load_model_and_readout()
    return Adapter(model.eval(), readout.eval())
```

If your factory is in `your_module.py`, run the following command from the repository root.

```sh
python -m bench --model your_module:make
```

For GPU inference, move both
modules to the same device and pass `device="cuda"` to the adapter. Use
deterministic inference. The adapter clears observation history on reset and
creates fresh inputs for every branch. Your model must not retain state across
rollouts. Models with persistent caches or internal randomness need a custom
[Bench adapter](../api.py) to manage reset and seeding.

| Input to `model.rollout(info, actions)` | Shape | Values |
| --- | --- | --- |
| `info["pixels"]` | 1 × 1 × 32 × 3 × 64 × 64 | uint8 RGB, 0–255 |
| `info["proprio"]` | 1 × 1 × 32 × 2 | float32 speed in m/s and yaw rate in rad/s |
| `info["action_history"]` | 1 × 1 × 31 × 2 | float32 commands between observed frames |
| `actions` | 1 × 1 × 32 × 2 | float32 proposed steering and signed pedal |

The first two dimensions are batch and candidate. Each command lasts 40 ms.
The last history command leads to the current frame. The first proposed
command leads to the first **future** frame. The adapter drops the 32 context
entries from `predicted_emb` and passes the 32 future embeddings to your
readout. Return a finite tensor of shape `[1, 1, 32, 2]` in the same units and
order as `proprio`. Always predict the full horizon. Only the scorer sees
which branches ended early.

Stable Worldmodel supplies the [rollout convention](https://github.com/galilai-group/stable-worldmodel/tree/21446f1ede6d5284e981bd7b47f432b994e6d812)
under the [MIT license](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/LICENSE).
We pin that revision because the API changes across releases. We use the
benchmark's own lossless camera sample and physics labels. This avoids a
second dataset format and any dependency on the upstream training stack.
The adapter supplies no weights. Report how you trained the model and
readout on separate data, and which inputs your model actually uses.
