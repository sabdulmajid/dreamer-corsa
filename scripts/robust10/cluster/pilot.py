"""Bounded WATcloud hardware pilot using the released visual policy and native clock."""
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import portal
from corsa_env.game import GameEnv
from scripts.driver.run import drive, load_driver


def main():
    start = perf_counter()
    directory = Path(os.environ['DC_RUN_DIR'])
    portal.setup(ipv6=False)
    env = GameEnv(seed=1, max_steps=240, game_url=os.environ['CORSA_GAME_URL'])
    try:
        args = SimpleNamespace(driver='baseline', seed=1,
                               weights=Path(os.environ['DC_WEIGHTS']) / 'lc26-rise-v1.npz')
        policy, state = load_driver(env, args, directory)
        result = drive(env, policy, state, directory)
        if (result['actions'] != 240 or result['ticks'] != 4800
                or 'RTX 3090' not in result['renderer'] or result['reason'] != 'time_limit'
                or env.info['teacher_enabled'] or env.info['ai_autopilot']):
            raise ValueError(f'Unexpected pilot result: {result}')
        result['wall_s'] = round(perf_counter() - start, 3)
        with (directory / 'pilot.json').open('x') as output:
            json.dump(result, output, indent=2)
        print(result)
    finally:
        env.close()


if __name__ == '__main__':
    main()
