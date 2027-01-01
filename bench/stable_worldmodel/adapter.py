"""Optional adapter for deterministic Stable Worldmodel rollouts."""

from collections.abc import Callable

import torch
from stable_worldmodel.protocols import Dynamics

from bench import Command, Forecast, Observation


def rollout_inputs(
    history: tuple[Observation, ...], commands: tuple[Command, ...], device="cpu"
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Build one batch with one proposed action sequence. No labels enter here."""
    if not history or not commands:
        raise ValueError("A rollout needs both observations and future commands")
    past = [obs.previous_command for obs in history[1:]]
    if history[0].previous_command is not None or None in past:
        raise ValueError("Only the first observation must have no previous command")

    # Fresh storage per candidate. SWM models can modify their input dictionary.
    raw = bytearray(b"".join(obs.rgb for obs in history))
    images = torch.frombuffer(raw, dtype=torch.uint8).reshape(len(history), 64, 64, 3)
    motion = [(obs.speed_mps, obs.yaw_rad_s) for obs in history]

    def pairs(values):
        return torch.tensor(values, dtype=torch.float32, device=device).reshape(1, 1, -1, 2)

    return {
        "pixels": images.permute(0, 3, 1, 2).contiguous().to(device)[None, None],
        "proprio": pairs(motion),
        "action_history": pairs(past),
    }, pairs(commands)


class Adapter:
    """Expose a stateless SWM Dynamics model and a physical readout to Bench."""

    def __init__(
        self,
        model: Dynamics,
        readout: Callable[[torch.Tensor], torch.Tensor],
        *,
        device="cpu",
    ):
        if not isinstance(model, Dynamics):
            raise TypeError("Expected Stable Worldmodel Dynamics with encode and rollout")
        self.model = model
        self.readout = readout
        self.device = device
        self.history: list[Observation] = []

    def reset(self, seed: int) -> None:
        # This adapter expects deterministic inference. No global RNG changes.
        self.history.clear()

    def observe(self, observation: Observation) -> None:
        self.history.append(observation)

    @torch.inference_mode()
    def predict(self, commands: tuple[Command, ...]) -> Forecast:
        info, actions = rollout_inputs(tuple(self.history), commands, self.device)
        latent = self.model.rollout(info, actions)["predicted_emb"]
        context = len(self.history)
        if latent.shape[:3] != (1, 1, context + len(commands)):
            raise ValueError("predicted_emb must include context followed by future steps")
        motion = self.readout(latent[:, :, context:])
        if motion.shape != (1, 1, len(commands), 2) or not torch.isfinite(motion).all():
            raise ValueError("Readout must return finite [1, 1, T, 2] speed and yaw rate")
        speed, yaw = motion[0, 0].T.tolist()
        return Forecast(tuple(speed), tuple(yaw))
