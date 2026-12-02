"""Native game lap proof, distinct from the earlier synthetic checkpoint scorer."""
import math


def valid_native_lap(info, reference=False):
    mode = 'native_reference' if reference else 'agent'
    controller = 'native_planner_reference' if reference else 'external_agent'
    summary = info.get('native_lap_summary') or {}
    sectors = info.get('native_sector_times_ms') or []
    summary_sectors = summary.get('sectorTimesMs') or []
    def positive(values):
        return (len(values) == 3 and all(isinstance(value, (int, float))
                and math.isfinite(value) and value > 0 for value in values))
    return bool(info.get('environment') == 'actual_librecorsa_drive_session_v1'
        and info.get('mode') == mode and info.get('controller_kind') == controller
        and info.get('teacher_enabled') is reference and info.get('ai_autopilot') is False
        and info.get('native_ai_execution_enabled') is False
        and info.get('termination_reason') == 'lap_complete' and info.get('lap_valid') is True
        and info.get('native_last_lap_valid') is True
        and info.get('native_lap_count', -1) > info.get('native_lap_count_at_reset', float('inf'))
        and summary.get('valid') is True and summary.get('autopilot') is False
        and isinstance(summary.get('lapTimeMs'), (int, float))
        and math.isfinite(summary['lapTimeMs']) and summary['lapTimeMs'] > 0
        and positive(sectors) and positive(summary_sectors))
