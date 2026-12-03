#!/usr/bin/env python3
"""Download pinned public .replay files; preserve and verify immutable manifests.

Uses curl's system certificate trust. No credentials, uploads, game access, or
third-party Python dependencies. Scope: data/raw/public and data/research-*.
"""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COMMIT = '9c7f1eb9150d5f09e724ab233caf6b56a17abe31'


def fetch(url, limit=30_000_000):
    return subprocess.check_output([
        'curl', '--fail', '--silent', '--show-error', '--location',
        '--retry', '2', '--connect-timeout', '15', '--max-time', '90',
        '--max-filesize', str(limit), url], timeout=285)


def immutable_write(path, blob):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != blob:
            raise ValueError(f'Refusing to overwrite differing bytes: {path}')
        return
    with path.open('xb') as handle:
        handle.write(blob)


def git_sha(blob):
    return hashlib.sha1(b'blob ' + str(len(blob)).encode() + b'\0' + blob).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', default='dark-fedora/BrawlhallReplays')
    parser.add_argument('--commit', default=DEFAULT_COMMIT)
    parser.add_argument('--name', default='dark-fedora')
    parser.add_argument('--expected-count', type=int, default=529)
    parser.add_argument('--max-total-bytes', type=int, default=100_000_000)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', args.repo):
        raise ValueError('Invalid repository')
    if not re.fullmatch(r'[a-f0-9]{40}', args.commit):
        raise ValueError('A full immutable commit SHA is required')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.name):
        raise ValueError('Invalid local dataset name')
    dest = ROOT / 'data/raw/public' / args.name
    tree_path = dest / 'source-tree.json'
    tree_url = f'https://api.github.com/repos/{args.repo}/git/trees/{args.commit}?recursive=1'
    if tree_path.exists():
        tree_bytes = tree_path.read_bytes()
    elif args.verify_only:
        raise FileNotFoundError(tree_path)
    else:
        tree_bytes = fetch(tree_url)
    tree = json.loads(tree_bytes)
    if tree.get('truncated') or tree.get('sha') != args.commit:
        raise ValueError('Incomplete or incorrect pinned tree')
    rows = sorted((r for r in tree['tree'] if r['type'] == 'blob'
                   and r['path'].lower().endswith('.replay')), key=lambda r: r['path'])
    if len(rows) != args.expected_count:
        raise ValueError(f'Expected {args.expected_count} replays, found {len(rows)}')
    if sum(r['size'] for r in rows) > args.max_total_bytes:
        raise ValueError('Corpus exceeds explicit byte bound')
    immutable_write(tree_path, tree_bytes)

    def one(row):
        rel = PurePosixPath(row['path'])
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError('Unsafe source path')
        path = dest / 'replays' / str(rel)
        url = f'https://raw.githubusercontent.com/{args.repo}/{args.commit}/{quote(str(rel), safe="/")}'
        if path.exists():
            blob = path.read_bytes()
        elif args.verify_only:
            raise FileNotFoundError(path)
        else:
            blob = fetch(url, limit=max(row['size'], 1))
        if len(blob) != row['size'] or git_sha(blob) != row['sha']:
            raise ValueError(f'Git blob/size mismatch: {rel}')
        immutable_write(path, blob)
        match = re.search(r'\[(\d+\.\d+)\]', str(rel))
        return {'path': 'replays/' + str(rel), 'sourcePath': str(rel),
                'sourceUrl': url, 'bytes': len(blob), 'gitBlobSha1': row['sha'],
                'sha256': hashlib.sha256(blob).hexdigest(),
                'patchFromFilename': match.group(1) if match else None}

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        files = list(pool.map(one, rows))
    manifest = {'schemaVersion': 1, 'repository': f'https://github.com/{args.repo}',
                'commit': args.commit, 'sourceTreeUrl': tree_url,
                'sourceTreeSha256': hashlib.sha256(tree_bytes).hexdigest(),
                'kind': 'raw-replay', 'decoded': False, 'pixelAlignmentVerified': False,
                'files': files, 'fileCount': len(files),
                'totalBytes': sum(f['bytes'] for f in files)}
    manifest_blob = (json.dumps(manifest, indent=2, ensure_ascii=False)+'\n').encode()
    immutable_write(dest / 'source-manifest.json', manifest_blob)
    checksums = ''.join(f"{f['sha256']}  {f['path']}\n" for f in files)
    checksums += f"{hashlib.sha256(manifest_blob).hexdigest()}  source-manifest.json\n"
    checksums += f"{hashlib.sha256(tree_bytes).hexdigest()}  source-tree.json\n"
    immutable_write(dest / 'SHA256SUMS', checksums.encode())
    print(json.dumps({'dataset': args.name, 'files': len(files),
                      'bytes': manifest['totalBytes'], 'verified': True,
                      'manifestSha256': hashlib.sha256(manifest_blob).hexdigest()}))


if __name__ == '__main__':
    main()
