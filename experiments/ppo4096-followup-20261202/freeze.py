"""Freeze 32 self-play rounds against PPO 4,096."""
import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parent
EX = ROOT.parent
read = lambda p: json.loads(p.read_bytes())


def plan():
    prev = read(EX / 'ppo-bots-20261128/through-4096.json')
    banks = EX / 'size-pilot-20261115'
    dev = read(banks / 'development-bank.json')['setups']
    fixtures = [*dev, *read(banks / 'final-bank.json')['setups'], *prev['chosen_comparison']['fixtures'],
                *prev['evaluation'], *read(EX / 'ppo-smoke-20261128/schedule.json'),
                *(g for batch in prev['train_rounds'] for g in batch)]
    used = {int(r[k]) for r in fixtures for k in ('seed', 'policy_rng_seed')}
    used.update(r['seed'] for r in read(banks/'data-contract.json')['matches'])
    used.update(r['seed'] for path in EX.glob('v6-eval-*.json') for r in read(path))
    pairs = {(r['stage'], *sorted(r['legends'])) for r in fixtures}
    stages = sorted({r['stage'] for r in dev})
    legends = sorted({hero for r in dev for hero in r['legends']})
    rng = random.Random(20261202)
    rounds = []
    for number in range(1, 33):
        games = []
        for pair in range(4):
            while True:
                seed = rng.randrange(1, 2**31-6)
                stage, fighters = rng.choice(stages), rng.sample(legends, 2)
                identity = (stage, *sorted(fighters))
                if identity not in pairs and used.isdisjoint(range(seed,seed+5)):
                    break
            pairs.add(identity)
            used.update(range(seed,seed+5))
            for slot in (0,1):
                games.append(dict(setup_id=f'selfplay-{number:02d}-{pair}', seed=seed, stage=stage, legends=fighters,
                                  policy_slot=slot, policy_rng_seed=seed+1+slot, opponent_rng_seed=seed+3+slot,
                                  opponent_level=8, difficulty=[8,8], benchmark=ROOT.name, match_limit_ms=480000))
        rounds.append(games)
    endpoint = read(ROOT/'evaluation.json')['checkpoint']
    return dict(study=ROOT.name, rounds=rounds, games=256, opponent='fixed PPO-4096 snapshot',
                checkpoint=endpoint, reference_sha256=prev['parent_sha256'],
                previous_plan_sha256=hashlib.sha256((EX/'ppo-bots-20261128/through-4096.json').read_bytes()).hexdigest())


if __name__=='__main__':
    out = ROOT/'selfplay.json'
    body = json.dumps(plan(),indent=2)+'\n'
    if out.exists() and out.read_text()!=body:
        raise ValueError('Frozen pilot fixtures changed')
    out.write_text(body)
