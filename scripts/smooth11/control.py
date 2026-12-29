"""Causal command filters for the frozen 1.12 LC26 driver. All controls run at 25 Hz."""
import numpy as np

ARMS = ('stock', 'filtered', 'exit', 'pace')


def command(arm, proposal, previous, motion):
    """Only the proposed controls, last issued controls and current motion enter here."""
    if arm not in ARMS or np.shape(proposal) != (2,) or np.shape(motion) != (2,):
        raise ValueError('Unknown driver or invalid sensor shape')
    steer, pedal = map(float, proposal)
    if not (max(abs(steer), abs(pedal)) <= 1 and np.isfinite(motion).all()
            and np.isfinite(proposal).all()):
        raise ValueError('Invalid normalized request or motion')
    if previous is None or arm == 'stock':
        return np.array(proposal, dtype=np.float32)
    last_steer, last_pedal = map(float, previous)
    speed, yaw = map(float, motion)

    # Suppress alternating tiny corrections, release the filter for a large turn.
    a = min(1., .48 + 3.5 * abs(steer - last_steer))
    steer = last_steer + a * (steer - last_steer)

    # A falling braking request can be smoothed. Never postpone the first
    # brake request or reduce a request for stronger braking.
    if pedal < 0 and pedal < last_pedal:
        return np.array([steer, pedal], dtype=np.float32)

    if arm in ('exit', 'pace') and pedal > 0:
        # Prefer acceleration when the front wheels and car are nearly straight.
        straight = max(0., 1. - abs(yaw) / .65) * max(0., 1. - abs(steer) / .28)
        boost = .22 + .55 * straight if arm == 'exit' else .70 + .90 * straight
        pedal = min(1., pedal * (1. + boost))
    # Smooth noisy throttle requests. Never keep a brake engaged when the
    # driver asks to accelerate. Retain rapid lifts on corner entry.
    if pedal >= 0:
        last_pedal = max(0., last_pedal)
    if pedal == 0:
        value = 0.
    else:
        weight = .46
        if pedal > 0 and pedal < last_pedal:
            weight = min(.90, weight + .48 * (last_pedal - pedal))
        if speed < 10:
            weight = 1.
        value = last_pedal + weight * (pedal - last_pedal)
    return np.array([steer, value], dtype=np.float32)
