"""The HUD must preserve the game clock, the preceding controls and the recorded field of view."""
from fractions import Fraction

import av
import numpy as np
import pytest

from scripts.pace.overlay import (
    Drive, FPS, HEIGHT, WIDTH, clock, comparison_panel, compose, decode,
    encode, full_panel, sample, verify,
)


def observed(step):
    tick = step*20
    meta = dict(episode_id=1, tick=tick, step_id=step, sim_time=step/FPS)
    controls = [dict(tick=t, steer=-.21, throttle=0, brake=.9)
                for t in range(tick-19,tick+1)] if step else []
    info = dict(track_id='rwanda_official_short', track_length_m=5340, vehicle='lc26',
                camera='tv_pod', environment='actual_librecorsa_drive_session_v1',
                controller_kind='external_agent', mode='agent', teacher_enabled=False,
                ai_autopilot=False, native_ai_execution_enabled=False, human_input_enabled=False,
                native_physics_ticks=tick, native_physics_time_ms=2*tick,
                fidelity=dict(original_car_mesh_loaded=True, original_track_mesh_loaded=True,
                              procedural_fallback_visible=False),
                applied_controls_per_tick=controls, native_lap_count=1, native_lap_count_at_reset=1,
                native_out_lap=step==0, native_current_lap_ms=8, track_s_m=5140 if step==0 else .25,
                native_sector_times_ms=[0,0,0], lap_valid=True, off_track_time_s=0, wall_contact_time_s=0)
    row = dict(state=dict(**meta, speed_mps=50), info=info, output=dict(action=[.8,1.]))
    return row, dict(**meta, frame_index=step, width=WIDTH, height=HEIGHT, source_frame_sha256='f'*64)


def test_clocks_and_preceding_control():
    approach = sample(*observed(0),0,0)
    assert approach.status=='APPROACH' and approach.ms is None and approach.distance==-200
    assert (approach.throttle,approach.brake,approach.steer)==(0,0,0)
    first = sample(*observed(1),1,190)
    assert first.peak==190 and first.speed==180 and first.distance==.25
    assert clock(first.ms)=='0:00.008'
    assert (first.throttle,first.brake,first.steer)==(0,.9,-.21)
    row,capture = observed(2500)
    row['info'].update(native_lap_count=2,native_last_lap_ms=93608,native_current_lap_ms=14)
    finish = sample(row,capture,2500,301)
    assert clock(finish.ms)=='1:33.608' and finish.distance==5340
    assert finish.status=='FINISH'
    row['info']['off_track_time_s'] = .002
    assert sample(row,capture,2500,301).status=='INVALID'


def test_reject_unmatched_frames_and_autopilot():
    row,capture = observed(1)
    with pytest.raises(ValueError, match='do not match'):
        sample(row,dict(capture,tick=10),1,0)
    with pytest.raises(ValueError, match='do not match'):
        sample(row,dict(capture,frame_index=3),1,0)
    row['info']['ai_autopilot'] = True
    with pytest.raises(ValueError,match='external agent'):
        sample(row,capture,1,0)


def test_camera_planes_and_encoded_timing(tmp_path):
    frames = [sample(*observed(i),i,0) for i in range(3)]
    drive = Drive(tmp_path/'test.mp4','Motion spline','Speed + yaw rate','a'*64,frames,
                  False,'time_limit','b'*64,'c'*64)
    # A vertical colour pattern exposes crops, resampling or a chroma shift.
    image = np.arange(HEIGHT*WIDTH*3,dtype=np.uint8).reshape(HEIGHT,WIDTH,3)
    camera = av.VideoFrame.from_ndarray(image,format='rgb24').reformat(format='yuv420p')
    out = compose([camera],full_panel(drive,frames[0]),76)
    for i,(before,after) in enumerate(zip(camera.planes,out.planes)):
        def pixels(p):
            return np.frombuffer(p,dtype=np.uint8).reshape(p.height,p.line_size)[:,:p.width]
        start = 76 if i==0 else 38
        assert np.array_equal(pixels(before),pixels(after)[start:start+before.height])
    smaller = camera.reformat(width=640,height=360)
    pair = compose([smaller,smaller],comparison_panel([drive,drive],frames[1:]),116)
    assert (pair.width,pair.height)==(1280,624)
    encode(drive.video,(av.VideoFrame.from_ndarray(image,format='rgb24') for _ in frames))
    assert [v.time_base*v.pts for v in decode(drive,1,2)]==[Fraction(1,25),Fraction(2,25)]
    video = tmp_path/'overlay.mp4'
    encode(video,[out])
    assert verify(video,[out],1)['checked_frames']==1
    broken = compose([camera],full_panel(drive,frames[2]),76)
    broken.planes[0].update(bytes(broken.planes[0].buffer_size))
    with pytest.raises(ValueError,match='luma differs'):
        verify(video,[broken],1)
