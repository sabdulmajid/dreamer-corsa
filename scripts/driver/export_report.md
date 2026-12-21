# LC26 inference weights

[Download the weights](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.8.0/lc26-rise-v1.npz) · [Model architecture](../../docs/MODEL.md) · [Game demo](../../README.md)

The [loader](../../python/corsa_learning/portable.py) checks the SHA-256 digest before reading any array. It loads float32 values with Python object deserialization disabled. The archive contains 99 arrays and 2,554,886 bytes.

```text
78460e15763b0c5a7954765cbc59cfd81a2a22dd68bf46538a033986acf5fd12  lc26-rise-v1.npz
```

The RISE baseline and speed adjustment share the encoder, recurrent dynamics, decoder, actor, visual projection and all but one camera matrix. The file stores both versions of that matrix so each setting retains the exact trained values. Road-edge guidance uses the baseline with the [original three bend coefficients and cruise speed](../../evidence/transfer/calibration.json). Their digest matches the [pre-test record](../../evidence/transfer/freeze.json).

The package excludes the optimizer, critic, reward predictor, recordings, logs and Python pickles. It supports driving and [predictions from recorded controls](predict.md). Resuming the original training run requires a full private checkpoint.

The release provides project-trained parameters for this demonstration. The [source and asset licenses](../../README.md#source-and-licenses) describe the code, game and generated roads. The NPZ contains no game assets or training images. It has no separate license notice.

## Check the download without starting LibreCorsa

From the project root after `make setup`, run

```sh
PYTHONPATH=python:. .venv-driver/bin/python -m corsa_learning.portable_check runs/weights/lc26-rise-v1.npz
```

The check sends the same synthetic image at 10, 45 and 20 m/s. It expects bounded outputs, small steering requests and a throttle, brake, throttle sequence. On Apple silicon with seed 1, the signed pedal outputs were +1.00, −0.95 and +1.00 after rounding. This checks the CPU inference path. It gives no lap time or safety guarantee.

## Did export change the commands?

We used Python 3.11.12, NumPy 1.26.4 and JAX 0.4.33 on an Apple silicon CPU. Each replay used seed 1, float32, the mean actor command and the recorded action history. The counts include one final observation per episode. Its proposed action never reached the car.

| Recorded input | Outputs compared | Observations | Largest absolute command difference |
| --- | --- | ---: | ---: |
| [RISE speed adjustment](../../evidence/speed/higher-target/audit.json) | Full private checkpoint vs. exported weights on CPU | 2,839 | 0 |
| [RISE baseline](../../evidence/limit/d/audit.json) | Full private checkpoint vs. exported weights on CPU | 2,866 | 0 |
| [North Loop and South Loop](../../evidence/transfer/results.json) | Exported baseline and road-edge guidance vs. the recorded CPU commands on both layouts | 5,503 | 0 |

The RISE replays also produced matching hashes for the recurrent outputs. The original RISE laps ran on a GPU. Comparing two CPU loads on the same observations does not establish matching CPU and GPU behavior. These checks used recorded inputs, so they cannot predict whether a fresh run will finish.

## Maintainer provenance

The [exporter](export_weights.py) accepts only the two private checkpoint files whose digests appear in the [RISE calibration record](../../evidence/speed/calibration.json). It verifies the bytes before deserialization, checks the single camera adjustment and refuses to overwrite an existing output. The demonstration uses only the resulting NPZ and public source. The per-step inputs used in the full replay remain private.
