"""Match generated-course drivers against their separate training records."""
import json
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parents[2] / 'evidence'
PACES = ('a', 'b', 'c', 'd')


def checked_driver(checkpoint, pace):
    if pace is None:
        path = EVIDENCE / 'distill/frozen-pair.json'
        wanted = json.loads(path.read_text())['learners']['student']
    else:
        if pace not in PACES:
            raise ValueError('Unknown pace profile')
        path = EVIDENCE / 'limit' / ('d-training.json' if pace == 'd' else 'training.json')
        item = json.loads(path.read_text())['learners'][pace]
        # The pace fits reuse a checkpoint directory name. Match the contents.
        wanted = dict(checkpoint_id=checkpoint['checkpoint_id'],
                      checkpoint_sha256=item['checkpoint_sha256'],
                      config_sha256=item['config_sha256'],
                      training_sha256=item['training_run_sha256'])
    if checkpoint != wanted:
        raise ValueError('Wrong checkpoint, configuration or training record for this driver')
    return checkpoint


def label(pace):
    return 'v0.4 student' if pace is None else 'v0.5 pace ' + pace.upper()
