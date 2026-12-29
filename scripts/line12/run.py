"""Run and verify one frozen local-line policy in the native RISE game."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import portal

from scripts.evidence.audit_game import require, sha256
from scripts.smooth11 import drive, check
from .policy import install


@contextmanager
def line_driver(model, mix):
    """Bind the experiment to the same single-process drive and audit harness."""
    original, loader = drive.identity, drive.load_driver
    here = Path(__file__).parent

    def identity(weights):
        metadata = original(weights)
        metadata['source'].update({k:sha256(here/k) for k in ('net.py','policy.py','run.py')})
        return dict(**metadata, model_sha256=sha256(model), mix=mix, camera='local_line')

    def load(env,args,out):
        policy, carry = loader(env,args,out)
        install(policy,model,mix)
        return policy, carry

    with patch.object(drive,'identity',identity), patch.object(drive,'load_driver',load):
        yield


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',type=Path,default=Path('runs/weights/lc26-rise-v1.npz'))
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--mix',type=float,required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--url')
    parser.set_defaults(arm='stock')
    args = parser.parse_args()
    with line_driver(args.model,args.mix):
        if args.verify:
            portal.setup(ipv6=False)
            folder = args.out/f'{args.seed}-stock'
            result = check.audit(folder,args.weights,replay=True)
            require(result['smoke']==args.smoke and result['policy_seed']==args.seed
                    and result['arm']=='stock' and result['reproduced_actions']==result['actions'],
                    'Incorrect driver or incomplete replay')
            with (folder/'verified.json').open('x') as f:
                json.dump(result,f,allow_nan=False,indent=2)
            print(result['native_lap_ms'],result['termination_reason'],result['timed_pct'],
                  result['reproduced_actions'])
        else:
            drive.trial(args)
