"""Audit v6 inputs and match identity across frozen train/validation/test splits."""
import argparse
import concurrent.futures
import hashlib
import io
import json
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import state_v5 as v5, state_v6 as v6, v6_assets, v6_data
from .v6_data import load_index, load_manifest


def audit(groups, vocab, assets, workers=8, full_values=False):
    local = threading.local()
    def check(pair):
        split, entry = pair
        if not hasattr(local, 'reader'):
            local.reader = v6_data.Reader()
        try:
            raw = local.reader.read(entry)
            if full_values:
                rec = v6.record_from_npz(raw, vocab, assets)
                for k in v6.PER_TICK:
                    if not np.isfinite(rec[k]).all():
                        raise ValueError(f'non-finite model input: {k}')
            with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                report, _, _, _ = v6.validate_record(z, vocab, assets)
                # NPY headers give dimensions without inflating the large arrays.
                expected = dict(state=(entry['ticks'],2,9), items=(entry['ticks'],8,19),
                                powers=(entry['ticks'],2,4,9), platforms=(entry['ticks'],10,5),
                                spawner=(entry['ticks'],12))
                for key, want in expected.items():
                    with z.zip.open(key+'.npy') as stream:
                        version=np.lib.format.read_magic(stream)
                        read_header={(1,0):np.lib.format.read_array_header_1_0,
                                     (2,0):np.lib.format.read_array_header_2_0}[version]
                        shape, _, _=read_header(stream)
                    if shape != want:
                        raise ValueError(f'{key} shape {shape} != {want}')
                identity = {k: report.get(k) for k in ('seed', 'stage', 'entities', 'difficulty', 'lives')}
            return dict(split=split, name=entry['name'], ticks=entry['ticks'], seed=report.get('seed'),
                        identity=v6_assets.digest(identity), sha256=hashlib.sha256(raw).hexdigest())
        except Exception as error:
            return dict(split=split, name=entry['name'], error=str(error))
    started = time.perf_counter()
    entries = [(s,e) for s,group in groups.items() for e in group]
    counts, identities, issues, hashes, seeds = Counter(), {}, [], {}, set()
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        # map in bounded batches: do not queue tens of thousands of futures.
        for start in range(0, len(entries), 512):
            for row in pool.map(check, entries[start:start+512]):
                counts['checked'] += 1
                if 'error' in row:
                    counts['errors'] += 1
                    if len(issues) < 100: issues.append(row)
                    continue
                counts[row['split']] += 1
                counts['ticks'] += row['ticks']
                previous = identities.get(row['identity'])
                if previous and previous[0] != row['split']:
                    counts['cross_split_duplicates'] += 1
                    if len(issues) < 100:
                        issues.append(dict(name=row['name'], duplicate=previous, error='same game setup crosses splits'))
                identities[row['identity']] = (row['split'],row['name'])
                hashes.setdefault(row['split'], hashlib.sha256()).update((row['name'] + ':' + row['sha256']).encode())
                if row['seed'] is not None: seeds.add(row['seed'])
            if start % 4096 == 0:
                print(json.dumps(dict(audit_checked=counts['checked'], total=len(entries), errors=counts['errors'],
                                      seconds=round(time.perf_counter()-started,1))),flush=True)
    return dict(ok=not counts['errors'] and not counts['cross_split_duplicates'], counts=dict(counts), issues=issues,
                validation='all_values' if full_values else 'schema_counts_build_geometry_identity_and_bytes',
                record_bytes_sha256={k:h.hexdigest() for k,h in hashes.items()},
                index_sha256={k:v6_data.fingerprint(v) for k,v in groups.items()},
                assets_sha256=assets['sha256'], seconds=time.perf_counter()-started, used_game_seeds=sorted(seeds))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_mutually_exclusive_group(required=True)
    s.add_argument('--shards',type=Path);s.add_argument('--manifest',type=Path)
    p.add_argument('--assets',type=Path,default=Path('data/state/v6-assets.json'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--full-values',action='store_true',help='Also decode and check every model input value (slower)')
    p.add_argument('--extra-manifest',type=Path,nargs='*')
    p.add_argument('--exclude-recordings',type=Path)
    p.add_argument('--evaluation-schedule',type=Path)
    a=p.parse_args()
    if a.shards:
        groups={s:load_index(a.shards,s)[0] for s in ['train','val','test']}
        vocab=json.loads((a.shards/'vocab.json').read_text())
    else:
        groups={s:load_manifest(a.manifest,s) for s in ['train','val','test']}
        vocab=v5.make_vocab(json.loads(a.manifest.read_text()))
    for path in a.extra_manifest or []:
        for split in ['train','val']:
            groups[split] += load_manifest(path,split)
    if a.exclude_recordings:
        excluded={e['name'] for e in json.loads(a.exclude_recordings.read_text())['matches']}
        groups={s:[e for e in es if e['name'] not in excluded] for s,es in groups.items()}
    report=audit(groups,vocab,v6_assets.load(a.assets),a.workers,a.full_values)
    if a.evaluation_schedule:
        reserved={e['seed'] for e in json.loads(a.evaluation_schedule.read_text())}
        report['reserved_seed_overlap']=sorted(reserved & set(report['used_game_seeds']))
        report['ok']=report['ok'] and not report['reserved_seed_overlap']
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='used_game_seeds'}),flush=True)
    if not report['ok']:raise SystemExit(1)


if __name__=='__main__':main()
