/** Minimal host for the pinned game's real DriveSession. Menus and HUD are unnecessary. */
import { DriveSession } from '@/lib/drive-session';
import { setActiveTrack, getActiveTrackData } from '@/lib/track-data';
import { TrackEnvironment } from '@/lib/sim/track-environment';
import { loadPlayerSettings } from '@/lib/settings/player-settings';

const raw = await (await fetch('/generated.json')).json();
const trackId = raw.metadata.id;
setActiveTrack(trackId, raw);
const track = getActiveTrackData(1200);
const settings = loadPlayerSettings();
const env = new TrackEnvironment(track, settings.conditions);
const noop = () => {};
new DriveSession(document.querySelector<HTMLDivElement>('#game')!, {
  car:'lc26', track, trackId, settings, getTrackEnv:()=>env, cycleCamera:noop,
  handleToggleRacingLine:noop, setSettings:noop, setRaceKind:noop, onRunReset:noop,
});

