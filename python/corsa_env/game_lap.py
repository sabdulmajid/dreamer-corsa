"""Native game lap proof, distinct from the earlier synthetic checkpoint scorer."""
import math


def valid_native_lap(info, reference=False):
    mode = 'native_reference' if reference else 'agent'
    controller = 'native_planner_reference' if reference else 'external_agent'
    summary = info.get('native_lap_summary') or {}
    sectors = info.get('native_sector_times_ms') or []
    summary_sectors = summary.get('sectorTimesMs') or []
    lap_count = info.get('native_lap_count')
    starting_lap = info.get('native_lap_count_at_reset')
    def positive(values):
        return (len(values) == 3 and all(isinstance(value, (int, float))
                and math.isfinite(value) and value > 0 for value in values))
    one_native_lap = (type(lap_count) is int and type(starting_lap) is int
        and starting_lap >= 0 and lap_count - starting_lap == 1)
    return bool(info.get('environment') == 'actual_librecorsa_drive_session_v1'
        and info.get('mode') == mode and info.get('controller_kind') == controller
        and info.get('teacher_enabled') is reference and info.get('ai_autopilot') is False
        and info.get('native_ai_execution_enabled') is False
        and info.get('termination_reason') == 'lap_complete' and info.get('lap_valid') is True
        and info.get('native_last_lap_valid') is True
        and info.get('lap_count') == 1 and one_native_lap
        and info.get('off_track_time_s') == 0 and info.get('wall_contact_time_s') == 0
        and summary.get('valid') is True and summary.get('autopilot') is False
        and isinstance(summary.get('lapTimeMs'), (int, float))
        and math.isfinite(summary['lapTimeMs']) and summary['lapTimeMs'] > 0
        and positive(sectors) and positive(summary_sectors)
        and sectors == summary_sectors
        and info.get('native_last_lap_ms') == summary['lapTimeMs']
        and abs(sum(sectors) - summary['lapTimeMs']) <= 2)
