"""Replay-backed visual datasets, with explicit clock uncertainty and match splits.

Raw replays remain immutable. OCR-derived alignment is provisional until reviewed;
training must explicitly opt into it. Missing/ambiguous buttons are masked, not zero.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image

from ..replay_format import INPUT_FLAGS, parse
from .storage import file_hash

FORMAT = 'brawl_replay_visual_v1'
CLOCK = re.compile(r'(\d{1,2}):(\d{2})\s*/\s*(\d{1,2}):(\d{2})')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as out:
        json.dump(value, out, indent=2, allow_nan=False)
        out.write('\n')


def inventory(directory, output):
    """Audit all unique bytes; never infer human control from a replay's bot bit."""
    rows, seen = [], {}
    for path in sorted(Path(directory).rglob('*.replay')):
        sha = file_hash(path)
        row = {'path': str(path), 'sha256': sha, 'bytes': path.stat().st_size}
        if sha in seen:
            row.update(duplicate_of=seen[sha], parsed=None)
        else:
            seen[sha] = str(path)
            try:
                replay = parse(path.read_bytes())
                row.update(parsed=True, version=replay['version'],
                    players=len(replay['gameData']['entities']),
                    inputs=sum(len(x) for x in replay['inputs'].values()),
                    knockouts=len(replay['knockoutFaces']))
            except (ValueError, UnicodeError, IndexError, KeyError) as exc:
                row.update(parsed=False, error=str(exc))
        rows.append(row)
    result = {'files': len(rows), 'unique_replays': len(seen),
              'decoded_unique': sum(r.get('parsed') is True for r in rows), 'files_detail': rows}
    write_json(output, result)
    return {k: v for k, v in result.items() if k != 'files_detail'}


def decode_directory(directory, output):
    """Materialize one checked decode per unique replay, keeping rejects in a report."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows, seen = [], {}
    parsers = {p.name: file_hash(p) for p in (Path(__file__).parents[1]/'replay_format.py',
                                            Path(__file__).parents[1]/'replay_legacy.py')}
    for path in sorted(Path(directory).rglob('*.replay')):
        sha = file_hash(path)
        row = {'source_path': str(path.resolve()), 'sha256': sha, 'bytes': path.stat().st_size}
        if sha in seen:
            row.update(duplicate_of=seen[sha], parsed=None)
        else:
            seen[sha] = str(path.resolve())
            try:
                replay = parse(path.read_bytes())
            except (ValueError, UnicodeError, IndexError, KeyError) as exc:
                row.update(parsed=False, error=str(exc))
            else:
                row.update(parsed=True, version=replay['version'],
                           input_events=sum(map(len, replay['inputs'].values())), output=f'{sha}.json')
                write_json(output/row['output'], {'source_sha256': sha, 'source_path': str(path.resolve()),
                    'parser_sha256': parsers, 'controller_provenance': 'unverified',
                    'training_ready': False, 'replay': replay})
        rows.append(row)
    result = {'files': len(rows), 'unique_replays': len(seen),
        'decoded_unique': sum(r.get('parsed') is True for r in rows),
        'input_events': sum(r.get('input_events', 0) for r in rows),
        'training_ready': False, 'files_detail': rows}
    write_json(output/'report.json', result)
    return {k: v for k, v in result.items() if k != 'files_detail'}


def verify_capture_identity(capture, replay_path, replay, events, ocr, controllers):
    """Require an operator's source binding plus consistent filename/clock evidence.

    A filename cannot prove which bytes the game loaded. Keep this distinction
    explicit rather than treating an OCR match as a cryptographic identity check.
    """
    notes = json.loads((Path(capture)/'notes.json').read_text())
    sha = file_hash(replay_path)
    if notes.get('replay_sha256') != sha or notes.get('identity_reviewed') is not True:
        raise ValueError('Capture notes must bind the reviewed replay_sha256')
    if notes.get('controller_provenance') != controllers:
        raise ValueError('Controller provenance differs from capture notes')
    frames = {e['index']: e for e in events if e.get('kind') == 'frame'}
    rows = {r['index']: r for r in ocr}
    if len(rows) != len(ocr) or set(rows) != set(frames):
        raise ValueError('OCR must cover every captured frame once')
    if any(rows[i]['path'] != e['path'] for i, e in frames.items()):
        raise ValueError('OCR paths do not match capture events')
    normalize = lambda s: re.sub(r'[^a-z0-9]', '', s.lower())
    expected = normalize(Path(replay_path).stem)
    matches = sum(any(expected in normalize(t['text']) and t.get('confidence',0) >= .3
                      for t in r.get('texts',[])) for r in ocr)
    if matches < max(10, .8*len(frames)):
        raise ValueError('Replay filename is not consistently visible in capture OCR')
    samples = clock_samples(events, ocr)
    totals = {s['total_s'] for s in samples}
    if len(totals) != 1 or not 0 <= next(iter(totals))*1000-replay['results'][0]['lengthRaw'] <= 5000:
        raise ValueError('Visible replay duration differs from the selected replay')
    return {'basis': 'operator-attested SHA-256 plus OCR filename and duration',
            'cryptographically_bound_to_render': False, 'notes_sha256': file_hash(Path(capture)/'notes.json'),
            'ocr_sha256': file_hash(Path(capture)/'ocr.jsonl'),
            'events_sha256': file_hash(Path(capture)/'events.jsonl'), 'matching_filename_frames': matches}


def clock_samples(events, ocr):
    recognized = {r['index']: r for r in ocr}
    samples = []
    for e in events:
        if e.get('kind') != 'frame':
            continue
        row = recognized.get(e['index'], {})
        texts = [t['text'] for t in row.get('texts', []) if t.get('confidence', 0) >= .3]
        matches = [CLOCK.search(t.replace('O', '0')) for t in texts]
        matches = [m for m in matches if m]
        if len(matches) != 1 or not any('pause' in t.lower() for t in texts):
            continue
        a, b, c, d = map(int, matches[0].groups())
        if b >= 60 or d >= 60:
            continue
        t = (float(e['capture_request_s']) + float(e['capture_complete_s'])) / 2
        samples.append({'index': e['index'], 'capture_s': t, 'clock_s': a*60+b,
                        'total_s': c*60+d, 'capture_span_s': e['capture_complete_s']-e['capture_request_s']})
    return samples


def fit_clock(samples, playback_speed=1.):
    """Fit clock transitions, retaining residuals and excluding pauses/gaps.

    UI integer seconds are assumed to floor the replay's millisecond clock.
    This assumption is recorded, and must be independently checked against events.
    """
    if not math.isfinite(playback_speed) or not .05 <= playback_speed <= 4:
        raise ValueError('Invalid expected playback speed')
    if len(samples) < 30:
        raise ValueError('Too few readable playing frames for clock alignment')
    if len({s['total_s'] for s in samples}) != 1:
        raise ValueError('Capture contains different replay durations')
    boundaries = []
    for a, b in zip(samples, samples[1:]):
        delta = b['clock_s'] - a['clock_s']
        gap = b['capture_s'] - a['capture_s']
        if delta < 0 or gap <= 0:
            raise ValueError('Replay was rewound or timestamps are out of order')
        if delta == 1 and gap < .4:
            boundaries.append([(a['capture_s']+b['capture_s'])/2, b['clock_s']*1000,
                               gap/2 + max(a['capture_span_s'], b['capture_span_s'])/2])
    if len(boundaries) < 10:
        raise ValueError('Need at least ten clean second-boundary observations')
    arr = np.array(boundaries)
    origin = arr[0, 0]
    x = arr[:, 0] - origin
    slope, intercept = np.polyfit(x, arr[:, 1], 1)
    residual = arr[:, 1] - (slope*x+intercept)
    if not 800*playback_speed < slope < 1200*playback_speed or np.max(np.abs(residual)) > 250:
        raise ValueError('Clock has pauses, speed changes, or excessive drift; segment the capture')
    uncertainty = max(48., float(np.quantile(np.abs(residual), .99) + np.max(arr[:, 2])*slope + 32))
    return {'capture_origin_s': float(origin), 'raw_origin_ms': float(intercept), 'expected_playback_speed': playback_speed,
            'raw_ms_per_capture_s': float(slope), 'uncertainty_ms': uncertainty,
            'boundary_count': len(arr), 'residual_p95_ms': float(np.quantile(abs(residual), .95)),
            'residual_max_ms': float(np.max(abs(residual))),
            'first_capture_s': samples[0]['capture_s'], 'last_capture_s': samples[-1]['capture_s'],
            'clock_assumption': 'UI seconds = floor(raw replay timestamp / 1000)',
            'status': 'provisional_clock_fit', 'verified_against_game_events': False,
            'uncertainty_is_estimated_not_a_hard_bound': True,
            'boundaries': [{'capture_s': r[0], 'raw_ms': r[1]} for r in boundaries]}


def timeline(rows):
    # Last record at a repeated timestamp takes precedence, preserving order.
    times = np.array([r['timestampRaw'] for r in rows], dtype=np.float64)
    masks = np.array([r['inputMask'] for r in rows], dtype=np.int64)
    if not len(times) or np.any(np.diff(times) < 0):
        raise ValueError('Missing or unordered replay inputs')
    return times, masks


def buttons_at(times, masks, when, uncertainty=0):
    query = np.asarray(when, dtype=np.float64)
    flat = query.reshape(-1)
    indices = np.searchsorted(times, flat, side='right')-1
    bits = ((masks[np.maximum(indices, 0), None] >> np.arange(14)) & 1).astype(np.float32)
    known = np.broadcast_to((indices >= 0)[:, None], bits.shape).copy()
    for i, t in enumerate(flat):
        lo, hi = np.searchsorted(times, [t-uncertainty, t+uncertainty], side='right')
        if lo == 0:
            known[i] = False
            continue
        possibilities = ((masks[lo-1:hi, None] >> np.arange(14)) & 1)
        known[i] &= np.all(possibilities == bits[i], axis=0)
    return bits.reshape(*query.shape, 14), known.reshape(*query.shape, 14)


def control_segments(streams, start, end, max_segments=48):
    """Preserve the order/duration of both players' inputs inside each interval."""
    boundaries = {float(start), float(end)}
    for times, _ in streams:
        boundaries.update(float(t) for t in times[(times > start) & (times < end)])
    boundaries = sorted(boundaries)
    if len(boundaries)-1 > max_segments:
        raise ValueError('Too many input changes for one frame interval')
    segments = np.zeros((max_segments, 29), np.float32)
    for i, (a, b) in enumerate(zip(boundaries, boundaries[1:])):
        segments[i, :28] = np.concatenate([buttons_at(t, m, a)[0] for t, m in streams])
        segments[i, 28] = (b-a)/1000
    return segments, len(boundaries)-1


def export_capture(capture, replay_path, output, *, controller_provenance, chunk=4, chunk_ms=64., playback_speed=1.):
    capture, output = Path(capture), Path(output)
    if output.exists():
        raise FileExistsError(output)
    if controller_provenance not in {'bot_vs_bot', 'human_vs_bot', 'human_vs_human', 'scripted_vs_bot', 'unknown'}:
        raise ValueError('Explicit controller provenance required')
    if type(chunk) is not int or not 1 <= chunk <= 32 or not math.isfinite(chunk_ms) or chunk_ms <= 0:
        raise ValueError('Invalid action chunk')
    replay = parse(Path(replay_path).read_bytes())
    if replay['gameData']['settings'] is None:
        raise ValueError('Legacy replay settings and rendering are not verified')
    entities = replay['gameData']['entities']
    if len(entities) != 2 or len(replay['results']) != 1:
        raise ValueError('Visual dataset currently requires a two-player single-result replay')
    sha = file_hash(replay_path)
    events = [json.loads(l) for l in (capture/'events.jsonl').read_text().splitlines()]
    ocr = [json.loads(l) for l in (capture/'ocr.jsonl').read_text().splitlines()]
    identity = verify_capture_identity(capture, replay_path, replay, events, ocr, controller_provenance)
    fit = fit_clock(clock_samples(events, ocr), playback_speed=playback_speed)
    streams = [timeline(replay['inputs'][str(e['entityId'])]) for e in entities]
    end_raw = replay['results'][0]['lengthRaw']
    start_raw = min(t[m != 0][0] for t, m in streams if np.any(m != 0))
    frames, selected, timestamps, hashes = [], [], [], []
    for e in events:
        if e.get('kind') != 'frame':
            continue
        capture_s = (e['capture_request_s']+e['capture_complete_s'])/2
        raw = fit['raw_origin_ms']+(capture_s-fit['capture_origin_s'])*fit['raw_ms_per_capture_s']
        if not (fit['first_capture_s'] <= capture_s <= fit['last_capture_s'] and
                start_raw+fit['uncertainty_ms'] <= raw <= end_raw-fit['uncertainty_ms']):
            continue
        path = (capture/e['path']).resolve()
        if not path.is_relative_to(capture.resolve()):
            raise ValueError('Frame path escapes capture directory')
        with Image.open(path) as im:
            w, h = im.size
            # Remove title bar and ALL future-revealing replay timeline/KO markers.
            image = im.convert('RGB').crop((0, math.ceil(h*.031), w, math.floor(h*.89)))
            image = image.resize((128, 72), Image.Resampling.BILINEAR)
            frames.append(np.asarray(image).transpose(2, 0, 1))
        selected.append(e['index']); timestamps.append(raw); hashes.append(file_hash(path))
    if len(frames) < 20:
        raise ValueError('Too few active-match frames')
    timestamps = np.array(timestamps)
    dt = np.diff(timestamps)/1000
    if np.any(dt <= 0) or np.max(dt) > .5:
        raise ValueError('Capture has non-increasing times or a >500ms gap; segment it first')
    query = timestamps[:, None]+np.arange(chunk)[None, :]*chunk_ms
    actions, known = [], []
    for times, masks in streams:
        values, valid = buttons_at(times, masks, query, fit['uncertainty_ms'])
        valid &= (query[:, :, None]+fit['uncertainty_ms'] < end_raw)
        actions.append(values); known.append(valid)
    segments, lengths = zip(*(control_segments(streams, a, b) for a, b in zip(timestamps, timestamps[1:])))
    metadata = {'format': FORMAT, 'source': 'real_brawlhalla_replay_render', 'replay_sha256': sha,
        'replay_version': replay['version'], 'level_id': replay['gameData']['levelId'],
        'controller_provenance': controller_provenance, 'entity_ids': [e['entityId'] for e in entities],
        'capture': str(capture.resolve()), 'capture_manifest_sha256': file_hash(capture/'manifest.json'),
        'capture_identity': identity,
        'source_frame_sha256': hashes, 'alignment': fit, 'training_ready': False,
        'input_flags': INPUT_FLAGS, 'chunk_steps': chunk, 'chunk_ms': chunk_ms,
        'crop_fraction_xyxy': [0, .031, 1, .89], 'reward_labels_available': False,
        'terminal_labels_available': False, 'split_group': sha,
        'knockout_events_unverified': replay['knockoutFaces'], 'results_raw': replay['results'],
        'initial_stocks': replay['gameData']['settings']['startingLives']}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as f:
        np.savez_compressed(f, frames=np.stack(frames), raw_ms=timestamps, capture_indices=np.array(selected),
            action_chunks=np.stack(actions, axis=1), action_known=np.stack(known, axis=1),
            controls=np.stack(segments), control_lengths=np.array(lengths, dtype=np.int64),
            metadata=np.array(json.dumps(metadata, allow_nan=False)))
    report = {'path': str(output), 'sha256': file_hash(output), 'frames': len(frames),
        'transitions': len(frames)-1, 'known_button_fraction': float(np.mean(known)),
        'raw_ms_range': [float(timestamps[0]), float(timestamps[-1])],
        'controller_provenance': controller_provenance, 'training_ready': False, 'alignment': fit,
        'known_active_buttons': int((np.stack(actions)*np.stack(known)).sum()),
        'total_active_buttons': int(np.stack(actions).sum()),
        'known_active_fraction': float((np.stack(actions)*np.stack(known)).sum()/max(1,np.stack(actions).sum()))}
    write_json(output.with_suffix('.json'), report)
    return report


def load_visual(path, *, allow_provisional=False):
    with np.load(path, allow_pickle=False) as data:
        result = {k: data[k] for k in data.files}
    meta = json.loads(str(result.pop('metadata')))
    if meta.get('format') != FORMAT or meta.get('source') != 'real_brawlhalla_replay_render':
        raise ValueError('Not a real replay visual dataset')
    if not meta.get('training_ready') and not allow_provisional:
        raise ValueError('Provisional alignment: use --allow-provisional only for exploratory experiments')
    n, h = len(result['frames']), meta['chunk_steps']
    shapes = {'frames': (n,3,72,128), 'raw_ms': (n,), 'action_chunks': (n,2,h,14),
              'action_known': (n,2,h,14), 'controls': (n-1,48,29), 'control_lengths': (n-1,)}
    for key, shape in shapes.items():
        if result[key].shape != shape or not np.all(np.isfinite(result[key])):
            raise ValueError(f'Invalid visual dataset field: {key}')
    if result['frames'].dtype != np.uint8 or result['action_known'].dtype != np.bool_:
        raise ValueError('Invalid frame/action-mask dtype')
    if not np.isin(result['action_chunks'], [0,1]).all() or np.any(np.diff(result['raw_ms']) <= 0):
        raise ValueError('Invalid buttons or timestamps')
    if np.any(result['control_lengths'] < 1) or np.any(result['control_lengths'] > 48):
        raise ValueError('Invalid control sequence lengths')
    if not np.issubdtype(result['control_lengths'].dtype, np.integer):
        raise ValueError('Control sequence lengths must be integers')
    for i, length in enumerate(result['control_lengths']):
        segment = result['controls'][i, :length]
        if not np.isin(segment[:,:28], [0,1]).all() or np.any(segment[:,28] <= 0):
            raise ValueError('Invalid control segments')
        if not np.isclose(segment[:,28].sum(), np.diff(result['raw_ms'])[i]/1000, atol=1e-6):
            raise ValueError('Control segment duration does not match frames')
    return result, meta


def split_matches(paths, output, valid_fraction=.2, seed=0):
    if not 0 < valid_fraction < 1:
        raise ValueError('Validation fraction must be between zero and one')
    groups = {}
    for path in paths:
        _, meta = load_visual(path, allow_provisional=True)
        groups.setdefault(meta['replay_sha256'], []).append(str(Path(path).resolve()))
    if len(groups) < 2:
        raise ValueError('Need at least two independent matches; rerendering is not another match')
    ordered = sorted(groups, key=lambda x: hashlib.sha256(f'{seed}:{x}'.encode()).hexdigest())
    count = max(1, min(len(groups)-1, round(len(groups)*valid_fraction)))
    valid = set(ordered[:count])
    result = {'format': 1, 'seed': seed, 'group_by': 'replay_sha256',
        'train': [p for g, ps in groups.items() if g not in valid for p in ps],
        'valid': [p for g, ps in groups.items() if g in valid for p in ps],
        'hashes': {p: file_hash(p) for ps in groups.values() for p in ps}}
    write_json(output, result)
    return result
