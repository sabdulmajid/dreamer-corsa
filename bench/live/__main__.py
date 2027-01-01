"""Run a trusted driver or replay commands in headless LibreCorsa."""
import argparse
from contextlib import closing, nullcontext
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from bench.api import load_factory
from bench.live import command, drive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--driver", default="bench.live:Straight", metavar="MODULE:FACTORY")
    source.add_argument("--commands", type=Path, help="JSON with seed and commands")
    parser.add_argument("--steps", type=int, help="Driver decision limit (default 25)")
    parser.add_argument("--seed", type=int, help="Driver and reset seed (default 0)")
    parser.add_argument("--record", type=Path, help="New directory for frames and readings")
    args = parser.parse_args()
    replay = driver = None
    if args.commands is not None:
        if args.steps is not None or args.seed is not None:
            parser.error("Replay uses the seed and length from --commands")
        inputs = json.loads(args.commands.read_bytes())
        if not isinstance(inputs, dict) or not isinstance(inputs.get("commands"), list):
            parser.error("Expected a JSON object with seed and commands")
        seed, steps = inputs.get("seed"), len(inputs["commands"])
        replay = [command(pair) for pair in inputs["commands"]]
    else:
        seed = 0 if args.seed is None else args.seed
        steps = 25 if args.steps is None else args.steps
    if type(seed) is not int or not 0 <= seed < 2**31 or not 1 <= steps <= 9000:
        parser.error("Use a nonnegative 31-bit seed and 1 to 9000 commands")
    if args.record is not None and args.record.exists():
        parser.error("--record requires a new directory")
    if replay is None:
        driver = load_factory(args.driver)()

    from corsa_env.game import GameEnv
    from scripts.driver.run import game_server
    from scripts.driver.setup import APP, GAME_REV

    if args.record is not None:
        args.record.mkdir(parents=True)
    with TemporaryDirectory() as tmp, game_server(Path(tmp), show=False) as (_, url):
        with closing(GameEnv(seed=seed, max_steps=steps, game_url=url, mode="agent")) as env:
            with ((args.record / "rgb.bin").open("xb") if args.record else nullcontext()) as f:
                data = drive(env, seed, driver=driver, replay=replay, frames=f)
            track = APP / "public/tracks" / env.track_id / "track_data.json"
            summary = dict(
                mode="command_replay" if replay is not None else "driver",
                driver=args.driver if replay is None else None,
                seed=seed, game_commit=GAME_REV, track=env.track_id,
                track_sha256=hashlib.sha256(track.read_bytes()).hexdigest(),
                steps_requested=steps, steps=len(data["commands"]), seconds=env.state["sim_time"],
                termination=env.info["termination_reason"], teacher_enabled=env.info["teacher_enabled"],
                off_track_s=env.info["off_track_time_s"], contact_s=env.info["wall_contact_time_s"])
    if args.record is not None:
        for name, obj in (("recording", data), ("summary", summary)):
            (args.record / (name + ".json")).write_text(json.dumps(obj, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
