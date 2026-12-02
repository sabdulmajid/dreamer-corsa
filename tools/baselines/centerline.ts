/** Privileged geometric reference. This is not a learned or camera-based policy. */
import { Quaternion, Vector3 } from 'three';
import type { BuiltTrackData } from '../../vendor/librecorsa/src/lib/track-data';
import { SUZUKI_LIANA_CONFIG } from '../../vendor/librecorsa/src/lib/sim/road/SuzukiLianaConfig';

export const PROFILE = Object.freeze({
  controller: 'privileged_centerline_pure_pursuit_v1',
  learned_driver: false,
  privileged: true,
  target_speed_mps: 8,
  lookahead_base_m: 4,
  lookahead_time_s: 0.8,
  speed_proportional_gain: 0.3,
  pedal_feedforward: 0.14,
  wheelbase_m: SUZUKI_LIANA_CONFIG.chassis.wheelbase,
  max_road_wheel_rad: SUZUKI_LIANA_CONFIG.chassis.maxRoadWheelDeg * Math.PI / 180,
});

export interface ReferenceState {
  position: number[];
  quaternion: number[];
  speed_mps: number;
}

export function control(track: BuiltTrackData, state: ReferenceState, trackDistanceM: number) {
  const lookahead = PROFILE.lookahead_base_m + PROFILE.lookahead_time_s * Math.max(0, state.speed_mps);
  const target = track.getSampleAtDistance(trackDistanceM + lookahead).position;
  const inversePose = new Quaternion().fromArray(state.quaternion).invert();
  const localTarget = target.clone().sub(new Vector3().fromArray(state.position)).applyQuaternion(inversePose);
  // Vehicle local +X is left. External positive steering is right.
  const curvatureLeft = 2 * localTarget.x / Math.max(1, localTarget.x ** 2 + localTarget.z ** 2);
  const steer = -Math.atan(PROFILE.wheelbase_m * curvatureLeft) / PROFILE.max_road_wheel_rad;
  const pedal = PROFILE.pedal_feedforward + PROFILE.speed_proportional_gain * (PROFILE.target_speed_mps - state.speed_mps);
  return {
    action: [Math.max(-1, Math.min(1, steer)), Math.max(-1, Math.min(1, pedal))] as [number, number],
    diagnostic: { lookahead_m: lookahead, target_position: target.toArray(), curvature_left: curvatureLeft },
  };
}
