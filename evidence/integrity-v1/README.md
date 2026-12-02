# Measured integration checks

These records verify the software path. They do not establish learned driving skill or a successful Dreamer lap.

| Check | Measured result | Record |
| --- | --- | --- |
| Fresh public checkout | Install, physics, transport, camera, and 20 Python tests passed | [Checkout record](fresh-checkout.json) |
| Real adapter on macOS | 32 actions, 640 physics ticks, 1.28 simulated seconds; 33 distinct camera images | [Checkout record](fresh-checkout.json) |
| Mac camera device | Apple M2 through ANGLE Metal | [Checkout record](fresh-checkout.json) |
| Linux GPU camera | NVIDIA RTX 3090 through ANGLE Vulkan; 100 correct pixel readbacks | [Compute record](compute-pilot.json) |
| Native Dreamer with real simulator images on GPU | 50 observations, 3 optimizer updates, finite losses, nonzero parameter updates, saved checkpoint | [Compute record](compute-pilot.json) |

The fresh checkout used project revision `e6678f473fc8120624228715a3c29055d5d33e4d`. The remote pilot used `0df127b4806cb0b0ad2e7c88998db274b6013c3e`. The records identify their tested hardware, source revisions, and limits. The physics laps in the checkout record use the privileged built-in reference controller. The adapter check uses fixed test controls. Neither is a Dreamer result.

The tiny debug model's compilation time, GPU memory, and simple color-readback rate are not estimates of normal training performance. A separate training run must measure that performance. The remote record excludes private account paths, host names, and GPU identifiers.

The reproduction found no blocking setup issue. Its suggested installation instructions and platform-specific dependency locks were added after the recorded revision. The known full-TypeScript-check limit remains documented in the simulator runner.
