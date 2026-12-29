"""Offline controls for the TRAIN archives from scripts.line12.

No part of this module runs in the car. The path and the provenance of each
label are privileged training information. Motion perturbations change the
teaching command, not the saved vehicle state or the world-model transition.
"""
import numpy as np


def _steer(curvature, speed, yaw):
    """LC26 steering calibration from scripts.distill.fit_camera.inverse_steer."""
    angle = (np.arctan(3.4 * curvature) + .001 * speed**2 * curvature
             + 1.7 * (curvature - yaw / np.maximum(speed, 10.)))
    return angle / np.deg2rad(270. / 14.)


def diagnostics(data, motion=None):
    """Make labels for a batch with all three future points valid and ahead.

    Right is positive for steering, yaw and distance to the demonstrated path.
    Speeds use m/s and angles use radians. The correction limits and feedback
    gains are heuristics. They do not establish that a trajectory is feasible.
    """
    episode = np.asarray(data['episode'])
    n = len(episode)
    direct = np.isin(episode, (2, 3, 4, 30, 31, 32, 33))
    if episode.shape != (n,) or not np.all(direct | ((episode >= 10) & (episode <= 25))):
        raise ValueError('Unknown label provenance')

    def array(x, shape):
        a = np.asarray(x, np.float32)
        if a.shape != (n, *shape) or not np.isfinite(a).all():
            raise ValueError('Invalid training array')
        return a

    original = array(data['proprio'], (2,))
    v, yaw = (original if motion is None else array(motion, (2,))).T
    nominal = array(data['speed'], ())
    k = array(data['bend'], ()) / 100.
    line = array(data['line'], (3,))
    ahead = array(data['longitudinal'], (3,))
    future = array(data['lookahead_speed'], (3,))
    offset = array(data['lateral_offset'], ())
    if (np.any(ahead <= 0) or np.any(v < 0) or np.any(nominal <= 0) or
            np.any(future <= 0) or ('valid' in data and not np.all(data['valid']))):
        raise ValueError('Require clean, forward-facing training rows')
    # Original actions on the other rows came from the learner. Never teach
    # the learner to repeat them. Only the direct rows supply recorded controls.
    recorded = np.zeros((n, 2), np.float32)
    if direct.any():
        recorded[direct] = np.asarray(data['action'])[direct]
        if not np.isfinite(recorded).all() or np.any(abs(recorded) > 1):
            raise ValueError('Invalid instructor actions')

    # Use the one-sided derivative through the present expert position and
    # the next 8 and 16 m of expert path. On direct rows, sideslip is already
    # reflected in the demonstrated steering, so there is no heading error.
    dy = 4. * (line[:, 0] - offset) - (line[:, 1] - offset)
    dx = 4. * ahead[:, 0] - ahead[:, 1]
    heading = np.where(direct, 0., np.arctan2(dy, dx))
    # Approach the path gradually. Bound extra curvature so the approximate
    # additional lateral acceleration v^2 * correction stays below 12 m/s^2.
    lead = np.clip(.52 * v, 11., 42.)
    raw = 2. * (.70 * heading / lead + .60 * offset / lead**2)
    limit = np.minimum(.022, 12. / np.maximum(1., v**2))
    correction = np.where(direct, 0., limit * np.tanh(raw / limit))
    # Subtract and add the steering estimate at the original sensor values
    # so a direct teaching command is preserved at the unperturbed motion.
    steer = _steer(k + correction, v, yaw)
    delta = steer - _steer(k, *original.T)
    steer = np.where(direct, recorded[:, 0] + delta, steer)

    # On displaced rows, the teacher did not act from this pose. Estimate
    # braking from v_out^2 - v_in^2 = 2*a*distance over the first 8 m.
    # Preview sustained braking over 16 m. Convert this to a signed pedal
    # request with a gradual transition between throttle and brake.
    a8 = (future[:, 0]**2 - nominal**2) / 16.
    a16 = (future[:, 1]**2 - nominal**2) / 32.
    braking = np.clip((-a8 - 3.) / 6., 0., 1.)
    pedal = .95 * (1. - braking) + braking * np.clip((a8 + 5.) / 30., -1., .15)
    pedal -= np.clip((-a16 - 9.) / 40., 0., .35)
    pedal = np.where(direct, recorded[:, 1], pedal)

    # Reduce demand when displaced or pointing across the intended path.
    penalty = .65 * np.maximum(abs(offset) - 1., 0.) + 16. * np.maximum(abs(heading) - .05, 0.)
    target = np.where(direct, nominal, np.maximum(5., nominal - np.minimum(6., penalty)))
    pedal += .25 * (target - v)
    # Avoid feeding power into a spin. Use a continuous limit on positive
    # throttle only. Do not weaken a brake request or force the car to brake.
    # Keep the reference yaw independent of speed perturbations. At fixed
    # yaw, higher speed must not release this throttle limit.
    expected = np.where(direct, original[:, 1], k * nominal)
    mismatch = np.clip((abs(yaw - expected) - .14) / .35, 0., 1.)
    rotation = mismatch * np.clip((abs(yaw) - .38) / .42, 0., 1.)
    crossed = np.clip((abs(heading) - .08) / .20, 0., 1.)
    pedal = np.minimum(pedal, 1. - np.maximum(rotation, crossed))
    return dict(speed_target=target, heading_error=heading, correction=correction,
                rotation=rotation, steer=np.clip(steer, -1., 1.), pedal=np.clip(pedal, -1., 1.))


def commands(data, motion=None):
    """Return float32 [steering, signed pedal] targets for the supplied rows."""
    out = diagnostics(data, motion)
    return np.column_stack((out['steer'], out['pedal'])).astype(np.float32)
