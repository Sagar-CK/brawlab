#!/usr/bin/env python3
"""Offline data-integrity audit and decoder corruption checks; writes only data/."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zlib

from decode_modern_replay import Bits, parse
from download_replays import ROOT, git_sha


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    collections = []
    all_raw = []
    for path in sorted((ROOT / 'data/raw').rglob('source-manifest.json')):
        manifest = json.loads(path.read_text())
        actual = list(path.parent.rglob('*.replay'))
        assert len(actual) == manifest['fileCount'] == len(manifest['files']), path
        assert sum(row['bytes'] for row in manifest['files']) == manifest['totalBytes']
        for row in manifest['files']:
            file = path.parent / row['path']
            assert file.stat().st_size == row['bytes'] and sha(file) == row['sha256'], file
            if 'gitBlobSha1' in row:
                assert git_sha(file.read_bytes()) == row['gitBlobSha1'], file
            # Test the zlib envelope only. This does not decode legacy inputs.
            decoder = zlib.decompressobj()
            payload = decoder.decompress(file.read_bytes(), 32_000_001)
            assert len(payload) <= 32_000_000 and decoder.eof, file
            assert not decoder.unused_data and not decoder.unconsumed_tail, file
            all_raw.append({**row, 'dataset': str(path.parent.relative_to(ROOT))})
        if 'sourceTreeSha256' in manifest:
            assert sha(path.parent / 'source-tree.json') == manifest['sourceTreeSha256']
        for line in (path.parent/'SHA256SUMS').read_text().splitlines():
            digest, relative = line.split('  ', 1)
            assert sha(path.parent/relative) == digest
        unique = {row['sha256']: row for row in manifest['files']}
        collections.append({'path': str(path.parent.relative_to(ROOT)),
                            'files': manifest['fileCount'], 'bytes': manifest['totalBytes'],
                            'uniqueFiles': len(unique), 'uniqueBytes': sum(r['bytes'] for r in unique.values()),
                            'patchesFromFilenames': dict(Counter(r.get('patchFromFilename', manifest.get('patchFromFilename')) for r in manifest['files'])),
                            'manifestSha256': sha(path)})
    baseline = json.loads((ROOT/'data/research-2026-10-23/preservation-baseline.json').read_text())
    assert all(sha(Path(path)) == digest for path, digest in baseline.items())
    vendor = ROOT/'data/vendor/BrawlhallaReplayLibrary'
    for row in json.loads((vendor/'source-manifest.json').read_text())['files']:
        assert sha(vendor/row['path']) == row['sha256']
    source = ROOT/"data/raw/local/bot-vs-bot-2026-10-23/[11.00] Eternity'sEnd.replay"
    blob = source.read_bytes()
    replay = parse(blob)
    derived = ROOT/'data/derived/local-bot-vs-bot-2026-10-23'
    saved = json.loads((derived/'decoded.json').read_text())
    assert saved == replay
    rows = [json.loads(line) for line in (derived/'inputs.jsonl').read_text().splitlines()]
    expected = [(int(entity), r['timestampRaw'], r['inputMask'])
                for entity, inputs in replay['inputs'].items() for r in inputs]
    assert [(r['entityId'], r['timestampRaw'], r['inputMask']) for r in rows] == expected
    assert all(r['sourceSha256'] == sha(source) for r in rows)
    report = json.loads((derived/'parse-report.json').read_text())
    assert report['sourceSha256'] == sha(source)
    assert report['parserSha256'] == sha(ROOT/'scripts/data/decode_modern_replay.py')
    plain = Bits(blob).data
    xor = bytes(a ^ b for a, b in zip(plain, zlib.decompress(blob)))

    def rewrap(mutated):
        return zlib.compress(bytes(a ^ b for a, b in zip(mutated, xor)))

    checksum_mutation = bytearray(plain)
    bit = replay['objectSequence'][2]['bitOffset'] - 1
    checksum_mutation[bit // 8] ^= 1 << (7 - bit % 8)
    padding_mutation = bytearray(plain)
    padding_mutation[-1] ^= 1
    cases = {'truncated_zlib': blob[:-4], 'trailing_compressed_data': blob+b'X',
             'changed_game_checksum': rewrap(checksum_mutation),
             'nonzero_end_padding': rewrap(padding_mutation)}
    rejected = {}
    for name, content in cases.items():
        try:
            parse(content)
        except (ValueError, zlib.error) as error:
            rejected[name] = str(error)
        else:
            raise AssertionError(f'Corrupt data accepted: {name}')
    catalog = json.loads((ROOT/'content/data-catalog.json').read_text())
    assert set(catalog) == {'updatedAt', 'datasets', 'searchNotes'}
    assert isinstance(catalog['updatedAt'], str)
    fields = {'id', 'title', 'game', 'kind', 'sourceUrl', 'status', 'files', 'bytes',
              'localPath', 'patches', 'observations', 'actions', 'limitations', 'trainingReady'}
    assert len({d['id'] for d in catalog['datasets']}) == len(catalog['datasets'])
    for dataset in catalog['datasets']:
        assert set(dataset) == fields, dataset['id']
        assert all(isinstance(dataset[f], str) for f in fields - {'files','bytes','localPath','patches','trainingReady'})
        assert all(dataset[f] is None or (type(dataset[f]) is int and dataset[f] >= 0) for f in ['files','bytes'])
        assert isinstance(dataset['patches'], list) and all(isinstance(p,str) for p in dataset['patches'])
        assert dataset['trainingReady'] is False
        if dataset['localPath'] is not None:
            assert isinstance(dataset['localPath'], str)
            local = ROOT/dataset['localPath']
            assert local.exists()
            if dataset['kind'] == 'raw-replay':
                payloads = list(local.rglob('*.replay'))
                assert dataset['files'] == len(payloads)
                assert dataset['bytes'] == sum(p.stat().st_size for p in payloads)
            elif dataset['kind'] in {'decoded-inputs', 'video-only'}:
                payloads = [p for p in local.rglob('*') if p.is_file()]
                assert dataset['files'] == len(payloads)
                assert dataset['bytes'] == sum(p.stat().st_size for p in payloads)
    assert all(set(n) == {'sourceUrl', 'finding'} and all(isinstance(v, str) for v in n.values()) for n in catalog['searchNotes'])
    unique = {r['sha256']: r for r in all_raw}
    verification = {'checkedAt': datetime.now(timezone.utc).isoformat(), 'ok': True,
        'collections': collections, 'rawReplayFiles': len(all_raw),
        'rawReplayBytes': sum(r['bytes'] for r in all_raw), 'uniqueRawReplays': len(unique),
        'uniqueRawReplayBytes': sum(r['bytes'] for r in unique.values()),
        'preservedOriginalAndPilotFiles': len(baseline), 'allRawZlibStreamsVerified': True,
        'decodedInputRecords': len(rows), 'knockoutRecords': len(replay['knockoutFaces']),
        'corruptionChecksRejected': rejected, 'catalogEntries': len(catalog['datasets']),
        'scope': 'Totals count data/raw only, excluding preserved pilot duplicates and derived files.'}
    (ROOT/'data/research-2026-10-23/verification.json').write_text(json.dumps(verification, indent=2)+'\n')
    print(json.dumps(verification, indent=2))


if __name__ == '__main__':
    main()
