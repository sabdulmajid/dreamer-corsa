"""Constructed unit fixtures only. These are never driving evidence."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np
from audit_game import (AuditError, SKY, audit_records, audit_frozen_test, expected_app_commit,
                        sha256, TRAIN_APP_COMMIT, HELDOUT_APP_COMMIT, HELDOUT_FILES, HELDOUT_PROFILE)


def fixture():
    actions = np.asarray([[.1, .3], [.2, .4], [.3, .5]], np.float32)
    rows = []
    for index in range(3):
        action = actions[index - 1].tolist() if index else [0, 0]
        info = dict(environment='actual_librecorsa_drive_session_v1', native_run_id=1,
            track_id='rwanda_official_short', track_length_m=100, mode='agent', controller_kind='external_agent',
            teacher_enabled=False, teacher_recommendations_allowed=False, ai_autopilot=False,
            native_ai_execution_enabled=False, auto_recovery_enabled=False, human_input_enabled=False,
            main_thread=True, physics_advances_only_on_step=True, action_dt=.04, physics_dt=.002,
            native_physics_ticks=index * 20, native_physics_time_ms=index * 40,
            vehicle='lc26', renderer='original_DriveSession_WebGL_postFX', camera='tv_pod',
            termination_reason='time_limit' if index == 2 else None,
            requested_action_held_for_ticks=20 if index else 0,
            track_s_m=index * .4, valid_progress_m=index * .4, route_progress_m=index * .4,
            off_track_time_s=0, wall_contact_time_s=0, first_failure_tick=None,
            native_lap_count=1, native_lap_count_at_reset=1, lap_count=0, lap_valid=True,
            native_last_lap_valid=None, native_lap_summary=None, native_last_lap_ms=None,
            fidelity=dict(original_car_mesh_loaded=True, original_track_mesh_loaded=True,
                actual_main_thread=True, procedural_fallback_visible=False, racing_line_visible=False,
                authored_track_children=1, actual_car_id='lc26', actual_track_id='rwanda_official_short',
                canvas_width=1280, canvas_height=720, pixel_ratio=1,
                configured_graphics=dict(quality='high', autoQuality=False, renderScale=1),
                effective_graphics_plan=dict(quality='high', renderScale=1, reflections=True, msaa=True,
                    bloom=True, shadows='full'), webgl_renderer='UNIT TEST hardware fixture', sky=copy.deepcopy(SKY),
                driving_setup=dict(fuelKg=35, assistPreset='semi_pro', gamepadAssistEnabled=False,
                    autoGearbox=True, autoClutch=True, autoOvertake=False, realism='full', inputDevice='keyboard')))
        info['applied_controls_per_tick'] = [dict(tick=(index - 1) * 20 + i + 1,
            requested_action=action[:], steer=action[0], throttle=action[1], brake=0, ignitionCut=1)
            for i in range(20)] if index else []
        rows.append(dict(state=dict(episode_id=1, step_id=index, tick=index * 20, sim_time=index * .04,
            position=[0, 0, index * .4], quaternion=[0, 0, 0, 1], speed_mps=10, yaw_rate=0,
            requested_action=action), info=info))
    return rows, actions


class AuditTests(unittest.TestCase):
    def test_valid_failed_trace_is_not_a_lap(self):
        rows, actions = fixture()
        result = audit_records(rows, actions)
        self.assertFalse(result['native_valid_lap'])
        self.assertEqual(result['native_ticks'], 40)

    def test_wrong_actor_action_is_rejected(self):
        rows, actions = fixture()
        actions[0, 0] += .05
        with self.assertRaisesRegex(AuditError, 'actor action'):
            audit_records(rows, actions)

    def test_missing_applied_tick_is_rejected(self):
        rows, actions = fixture()
        rows[1]['info']['applied_controls_per_tick'].pop()
        with self.assertRaisesRegex(AuditError, 'missing native tick'):
            audit_records(rows, actions)

    def test_subtick_action_override_is_rejected(self):
        rows, actions = fixture()
        rows[1]['info']['applied_controls_per_tick'][8]['requested_action'] = [0, 0]
        with self.assertRaisesRegex(AuditError, 'native tick action'):
            audit_records(rows, actions)

    def test_false_lap_is_rejected(self):
        rows, actions = fixture()
        rows[-1]['info'].update(termination_reason='lap_complete', native_lap_count=2,
            lap_count=1, native_last_lap_valid=True, native_last_lap_ms=80,
            native_sector_times_ms=[20, 20, 40], native_lap_summary=dict(valid=True, autopilot=False,
                lapNumber=1, lapTimeMs=80, sectorTimesMs=[20, 20, 40]))
        with self.assertRaisesRegex(AuditError, 'False native full-lap'):
            audit_records(rows, actions)

    def test_old_synthetic_environment_is_rejected(self):
        rows, actions = fixture()
        rows[0]['info']['environment'] = 'sim'
        with self.assertRaisesRegex(AuditError, 'synthetic'):
            audit_records(rows, actions)

    def test_hidden_controller_is_rejected(self):
        rows, actions = fixture()
        rows[1]['info']['ai_autopilot'] = True
        with self.assertRaisesRegex(AuditError, 'ai_autopilot'):
            audit_records(rows, actions)

    def test_legacy_sky_requires_explicit_software_mode(self):
        rows, actions = fixture()
        for row in rows:
            del row['info']['fidelity']['sky']
        with self.assertRaisesRegex(AuditError, 'sky readiness'):
            audit_records(rows, actions)
        result = audit_records(rows, actions, allow_legacy_sky=True)
        self.assertTrue(result['legacy_sky_profile'])
        self.assertFalse(result['current_fidelity_verified'])

    def test_teleport_is_rejected(self):
        rows, actions = fixture()
        rows[1]['state']['position'][2] = 900
        with self.assertRaisesRegex(AuditError, 'implausible route'):
            audit_records(rows, actions)

    def test_heldout_uses_separate_verified_app_identity(self):
        summary = dict(evaluation_source=dict(simulator_commit=TRAIN_APP_COMMIT))
        self.assertEqual(expected_app_commit(summary), TRAIN_APP_COMMIT)
        summary.update(game_evaluation_profile=HELDOUT_PROFILE,
            heldout_app_source=dict(expected_app_commit=HELDOUT_APP_COMMIT,
                observed_git_commit=HELDOUT_APP_COMMIT, files_sha256=dict(HELDOUT_FILES)))
        self.assertEqual(expected_app_commit(summary), HELDOUT_APP_COMMIT)
        summary['heldout_app_source']['expected_app_commit'] = TRAIN_APP_COMMIT
        with self.assertRaisesRegex(AuditError, 'separate pinned identity'):
            expected_app_commit(summary)

    def test_heldout_requires_unchanged_checkpoint_and_exact_freeze(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(evaluation=root, frozen_protocol=root / 'freeze.json',
                                   declared_protocol=root / 'protocol.json')
            declared = dict(training=dict(app_commit=TRAIN_APP_COMMIT),
                test=dict(app_commit=HELDOUT_APP_COMMIT, episodes=1, action_readout='mean',
                          initial_speed_mps=5, policy_seed=271828, max_episode_steps=9000))
            args.declared_protocol.write_text(json.dumps(declared))
            development = dict(checkpoint_sha256='c' * 64, backend='game', action_readout='mean',
                               evaluation=[dict(track_id='rwanda_official_short')])
            development_path = root / 'development.json'
            development_path.write_text(json.dumps(development))
            training = dict(tracks='rwanda_official_short',
                            source=dict(simulator_commit=TRAIN_APP_COMMIT, project_commit='a' * 40))
            summary = dict(checkpoint_sha256='c' * 64, checkpoint_id='checkpoint-01',
                evaluation_source=dict(project_commit='b' * 40), training_updates=3,
                episodes=1, action_readout='mean', initial_speed_mps=5, checkpoint_unchanged=True,
                heldout_app_source=dict(expected_app_commit=HELDOUT_APP_COMMIT))
            frozen = dict(schema_version=1, status='frozen_before_test',
                protocol_sha256=sha256(args.declared_protocol), checkpoint_sha256='c' * 64,
                checkpoint_id='checkpoint-01', training_project_commit='a' * 40,
                evaluation_project_commit='b' * 40, native_dreamer_update_count=3,
                imitation_update_count=0, training_dataset_manifest_sha256=[],
                selected_rise_development_result=dict(path=development_path.name,
                    sha256=sha256(development_path), track_id='rwanda_official_short',
                    checkpoint_sha256='c' * 64))
            args.frozen_protocol.write_text(json.dumps(frozen))
            freeze_hash = sha256(args.frozen_protocol)
            summary.update(frozen_test_protocol_sha256=freeze_hash,
                evaluation=[dict(track_id='spielberg_inner', policy_seed=271828,
                    final_info=dict(max_steps=9000), frozen_test_protocol_sha256=freeze_hash)])
            (root / 'frozen-test-protocol.json').write_text(json.dumps(
                dict(record=frozen, sha256=freeze_hash, declared_protocol=declared)))
            (root / 'heldout-app-source.json').write_text(json.dumps(summary['heldout_app_source']))
            self.assertTrue(audit_frozen_test(args, summary, training)['checkpoint_unchanged'])
            summary['checkpoint_unchanged'] = False
            with self.assertRaisesRegex(AuditError, 'checkpoint changed'):
                audit_frozen_test(args, summary, training)
            summary['checkpoint_unchanged'] = True
            args.frozen_protocol.write_text(json.dumps(frozen) + '\n')
            with self.assertRaisesRegex(AuditError, 'protocol hash mismatch'):
                audit_frozen_test(args, summary, training)


if __name__ == '__main__':
    unittest.main()
