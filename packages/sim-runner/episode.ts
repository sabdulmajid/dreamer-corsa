import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { getActiveTrackData, setActiveTrack, type RawTrackJson, type BuiltTrackData } from '../../vendor/librecorsa/src/lib/track-data';
import { createSuzukiLianaSim } from '../../vendor/librecorsa/src/lib/sim/road/SuzukiLianaSim';
import type { F12026CarSim } from '../../vendor/librecorsa/src/lib/sim/f12026-car/F12026CarSim';
import { loadGlbGeometry } from '../../vendor/librecorsa/scripts/lib/glb-geometry';
import { TrackEnvironment } from '../../vendor/librecorsa/src/lib/sim/track-environment';
import { DEFAULT_SESSION_CONDITIONS } from '../../vendor/librecorsa/src/lib/sim/weather';
import { FULL_REALISM } from '../../vendor/librecorsa/src/lib/sim/sim-realism';
import { createGroundHit } from '../../vendor/librecorsa/src/lib/sim/f12026-car/TrackColliderQuery';

export const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
export const DT = 0.002;
export const TICKS_PER_ACTION = 20;
export const ACTION_DT = DT * TICKS_PER_ACTION;
const CHECKPOINTS = 16;

export type Action = [number, number];
export interface ResetParams {
  seed?: number;
  track_id?: string;
  mode?: 'agent' | 'teacher';
  max_steps?: number;
  initial_speed_mps?: number;
  random_start?: boolean;
}

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

export class Episode {
  private car!: F12026CarSim;
  private environment!: TrackEnvironment;
  private track!: BuiltTrackData;
  private trackId = '';
  private split = '';
  private seed = 0;
  private initialSpeed = 5;
  private randomStart = false;
  private mode: 'agent' | 'teacher' = 'agent';
  private episodeId = 0;
  private stepId = 0;
  private tick = 0;
  private maxSteps = 12000;
  private ready = false;
  private ended = false;
  private lastS = 0;
  private progress = 0;
  private routeProgress = 0;
  private nextCheckpoint = 1;
  private lapValid = true;
  private offTrackTime = 0;
  private offTrackContinuous = 0;
  private stallTime = 0;
  private contactTime = 0;
  private requested: Action = [0, 0];
  private clipped = false;
  private terminationReason: string | null = null;
  private trackManifest: Record<string, unknown> = {};

  reset(params: ResetParams = {}) {
    const id = params.track_id ?? 'oval_train_001';
    if (!/^[a-z0-9_]+$/.test(id)) throw new Error('Invalid track_id');
    if (params.mode !== undefined && params.mode !== 'agent' && params.mode !== 'teacher') throw new Error('Invalid mode');
    if (params.random_start !== undefined && typeof params.random_start !== 'boolean') throw new Error('random_start must be boolean');
    const seed = params.seed ?? 0;
    if (!Number.isSafeInteger(seed)) throw new Error('seed must be an integer');
    const maxSteps = params.max_steps ?? 12000;
    if (!Number.isSafeInteger(maxSteps) || maxSteps < 1 || maxSteps > 1_000_000) throw new Error('max_steps must be 1..1000000');
    const initialSpeed = params.initial_speed_mps ?? 5;
    if (!Number.isFinite(initialSpeed) || initialSpeed < 0 || initialSpeed > 25) throw new Error('initial_speed_mps must be 0..25');
    const base = resolve(ROOT, 'assets/tracks', id);
    const raw = JSON.parse(readFileSync(resolve(base, 'track_data.json'), 'utf8')) as RawTrackJson;
    this.trackManifest = JSON.parse(readFileSync(resolve(base, 'manifest.json'), 'utf8'));
    setActiveTrack(id, raw);
    this.track = getActiveTrackData(1200);
    const root = loadGlbGeometry(resolve(base, 'track.glb'));
    if (!root.getObjectByName('Track_Collider_Road')) throw new Error('Track_Collider_Road missing: no fallback ground allowed');
    this.car = createSuzukiLianaSim(this.track, root);
    if (!this.car.groundQuery) throw new Error('Collider ground unavailable');
    const hit = createGroundHit();
    for (let i = 0; i < this.track.samples.length; i += Math.max(1, Math.floor(this.track.samples.length / 100))) {
      const sample = this.track.samples[i];
      for (const lateral of [-0.35 * sample.width, 0, 0.35 * sample.width]) {
        const x = sample.position.x + sample.binormal.x * lateral;
        const z = sample.position.z + sample.binormal.z * lateral;
        if (!this.car.groundQuery.query(x, z, sample.position.y + 2, hit) || hit.surface !== 'road') {
          throw new Error(`Road collider coverage failed at sample ${i}, lateral ${lateral}`);
        }
      }
    }
    this.seed = seed;
    this.initialSpeed = initialSpeed;
    this.randomStart = params.random_start ?? false;
    this.mode = params.mode ?? 'agent';
    this.car.assistPreset = 'semi_pro'; // The Liana's ABS, no traction control.
    this.car.gamepadAssistEnabled = false;
    this.car.autoGearbox = true;
    this.car.autoClutch = true;
    this.car.aiAutopilot = this.mode === 'teacher';
    this.car.aiSelfRecovery = false;
    this.car.aiPaceScale = 0.6;
    this.car.aiSpeedCapMs = 16;
    this.car.trackLimitsMode = 'strict';
    this.car.setSimRealism({ ...FULL_REALISM, tyreWearScale: 0, fuelUse: false, coldGarageStart: false });
    this.environment = new TrackEnvironment(this.track, { ...DEFAULT_SESSION_CONDITIONS, seed, weather: 'clear', timeOfDay: 'noon', timeScale: 0 });
    this.environment.setSimRealism({ ...FULL_REALISM, tyreWearScale: 0, fuelUse: false, coldGarageStart: false });
    const rng = seeded(seed);
    const startS = params.random_start ? rng() * this.track.totalLengthM : 0;
    this.car.resetToStartGrid(false);
    this.car.teleportToDistance(startS, initialSpeed, 0);
    this.trackId = id;
    this.split = String(this.trackManifest.split ?? 'unknown');
    this.maxSteps = maxSteps;
    this.episodeId++;
    this.stepId = this.tick = 0;
    this.progress = this.routeProgress = this.offTrackTime = this.offTrackContinuous = this.stallTime = this.contactTime = 0;
    this.nextCheckpoint = 1;
    this.lapValid = true;
    this.lastS = this.car.sMeters;
    this.requested = [0, 0];
    this.clipped = false;
    this.ready = true;
    this.ended = false;
    this.terminationReason = null;
    return this.result(0, false, false);
  }

  step(action: unknown) {
    if (!this.ready) throw new Error('reset required before step');
    if (this.ended) throw new Error('episode ended: reset required');
    if (!Array.isArray(action) || action.length !== 2 || !action.every(v => typeof v === 'number' && Number.isFinite(v))) {
      throw new Error('action must contain two finite numbers');
    }
    this.clipped = action.some(v => Math.abs(v) > 1);
    this.requested = action.map(v => Math.max(-1, Math.min(1, v))) as Action;
    const inputs = { analogSteer: this.requested[0], steerRim: false, throttle: Math.max(this.requested[1], 0), brake: Math.max(-this.requested[1], 0) };
    let reward = 0;
    let failure: string | null = null;
    // Every action spans 40 ms, including the final action. Ending events are latched during its inner ticks.
    for (let k = 0; k < TICKS_PER_ACTION; k++) {
      const previous = this.car.worldPosition.clone();
      this.environment.update(DT, [this.car]);
      this.car.step(DT, inputs);
      this.tick++;
      const t = this.car.telemetry;
      const position = this.car.worldPosition;
      if (![position.x, position.y, position.z, this.car.vxMs, this.car.yawRateRadS].every(Number.isFinite)) failure ??= 'nonfinite_state';
      const displacement = position.distanceTo(previous);
      const length = this.track.totalLengthM;
      let ds = this.car.sMeters - this.lastS;
      if (ds > length / 2) ds -= length;
      if (ds < -length / 2) ds += length;
      this.lastS = this.car.sMeters;
      const plausible = Math.abs(ds) <= displacement * 1.5 + 0.03 && displacement <= 0.5;
      if (!plausible) failure ??= 'invalid_progress';
      const sample = this.track.getSampleAtDistance(this.car.sMeters);
      const onRoad = !t.offTrack && Math.abs(this.car.lateralOffsetM) <= sample.width / 2;
      if (!onRoad) {
        this.offTrackTime += DT;
        this.offTrackContinuous += DT;
        this.lapValid = false;
      } else this.offTrackContinuous = 0;
      if (onRoad && plausible && failure === null) {
        this.progress += ds;
        this.routeProgress += ds;
        reward += ds;
        while (this.nextCheckpoint <= CHECKPOINTS && this.routeProgress >= (length * this.nextCheckpoint) / CHECKPOINTS) this.nextCheckpoint++;
      }
      const channels = t.f12026;
      this.contactTime = channels?.wallContactS ?? this.contactTime;
      if (channels?.wallContact || (channels?.wallImpact?.speedMs ?? 0) > 1) {
        failure ??= 'collision';
        this.lapValid = false;
      }
      if (this.offTrackContinuous >= 0.4) failure ??= 'off_track';
      this.stallTime = Math.abs(this.car.vxMs) < 0.5 ? this.stallTime + DT : 0;
      if (this.stallTime >= 10) failure ??= 'stalled';
    }
    this.stepId++;
    const completed = this.routeProgress >= this.track.totalLengthM && this.nextCheckpoint > CHECKPOINTS;
    const terminated = failure !== null || completed;
    const truncated = !terminated && this.stepId >= this.maxSteps;
    if (failure !== null) {
      reward -= 10;
      this.lapValid = false;
    }
    this.terminationReason = failure ?? (completed ? (this.lapValid ? 'lap_complete' : 'invalid_lap_complete') : truncated ? 'time_limit' : null);
    this.ended = terminated || truncated;
    return this.result(reward, terminated, truncated);
  }

  private result(reward: number, terminated: boolean, truncated: boolean) {
    const p = this.car.worldPosition;
    const q = this.car.worldQuaternion;
    const t = this.car.telemetry;
    return {
      state: { episode_id: this.episodeId, step_id: this.stepId, tick: this.tick, sim_time: this.tick * DT,
        position: [p.x, p.y, p.z], quaternion: [q.x, q.y, q.z, q.w], speed_mps: this.car.vxMs,
        yaw_rate: this.car.yawRateRadS, requested_action: [...this.requested] },
      reward, terminated, truncated,
      info: {
        environment_version: 1, track_id: this.trackId, track_split: this.split, seed: this.seed,
        initial_speed_mps: this.initialSpeed, random_start: this.randomStart, max_steps: this.maxSteps,
        track_glb_path: `${this.trackId}/track.glb`, track_glb_url: `/assets/tracks/${this.trackId}/track.glb`,
        track_length_m: this.track.totalLengthM, source_hash: this.trackManifest.source_hash,
        mode: this.mode, controller_kind: this.mode === 'teacher' ? 'librecorsa_builtin_reference' : 'external_agent',
        vehicle: 'liana', assist_preset: 'semi_pro', auto_gearbox: true, auto_clutch: true,
        action_dt: ACTION_DT, physics_dt: DT, action_clipped: this.clipped,
        valid_progress_m: this.progress, route_progress_m: this.routeProgress,
        lap_count: this.routeProgress >= this.track.totalLengthM ? 1 : 0, lap_valid: this.lapValid,
        completed_checkpoints: this.nextCheckpoint - 1, off_track_time_s: this.offTrackTime,
        wall_contact_time_s: this.contactTime, termination_reason: this.terminationReason,
        off_track: t.offTrack, lateral_offset_m: this.car.lateralOffsetM, track_s_m: this.car.sMeters,
        observed_controls: [this.car.steerAngleNorm, t.throttle - t.brake],
      },
    };
  }
}
