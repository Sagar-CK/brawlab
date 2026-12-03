#!/usr/bin/env python3
"""Read-only Python port of allhailcheese/BrawlhallaReplayLibrary (MIT).

Pinned upstream: a4d6a6615af64b1b1951bbdd7d345a72a9c5317b (10.09+).
Copyright (c) 2024 AllHailCheese. See LICENSE.BrawlhallaReplayLibrary.
Does not launch the game, modify replays, or reconstruct gameplay physics.
Raw timestamps are retained without assuming a unit or aligning video frames.
Adds strict zlib, footer, bounds, reference, and chronological checks.
"""
import zlib

UPSTREAM = 'a4d6a6615af64b1b1951bbdd7d345a72a9c5317b'
INPUT_FLAGS = ['AimUp', 'Drop', 'MoveLeft', 'MoveRight', 'Jump',
               'PrioritiseNeutralOverSide', 'HeavyAttack', 'LightAttack',
               'DodgeDash', 'PickUpThrow', 'TauntUp', 'TauntRight',
               'TauntDown', 'TauntLeft']


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Bits:
    def __init__(self, blob):
        decoder = zlib.decompressobj()
        try:
            unpacked = decoder.decompress(blob, 32_000_001)
        except zlib.error as exc:
            raise ValueError(f'Invalid replay zlib stream: {exc}') from exc
        require(len(unpacked) <= 32_000_000, 'Decompressed replay exceeds bound')
        require(decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail,
                'Incomplete zlib stream or extra compressed data')
        # Pinned MIT upstream ReplayUtils.cs, independent of downloaded files.
        key = bytes.fromhex("6b10de3c444bd146a01052c1b231d36afbac11de066808788cd5b3f96a40d6130cae9dc5d46b5472fc575d1a0673c2514bb0c98c7804117aef743e4639a0c7a6")
        self.data = bytes(value ^ key[i % 64] for i, value in enumerate(unpacked))
        self.pos = 0

    def read(self, count):
        require(0 <= count <= 32, 'Invalid bit count')
        require(self.pos + count <= len(self.data) * 8, f'EOF at bit {self.pos}')
        value = 0
        for _ in range(count):
            value = (value << 1) | ((self.data[self.pos // 8] >> (7 - self.pos % 8)) & 1)
            self.pos += 1
        return value

    def boolean(self):
        return bool(self.read(1))

    def u32(self):
        return self.read(32)

    def signed(self, width=32):
        value = self.read(width)
        return value - (1 << width) if value & (1 << (width - 1)) else value

    def string(self):
        length = self.read(16)
        return bytes(self.read(8) for _ in range(length)).decode('utf-8')


def hero(bits):
    h = {key: bits.u32() for key in ['heroId', 'costumeId', 'stanceIndex']}
    h['ignoredBit'] = bits.boolean()
    h['weaponSkin2'] = bits.read(15)
    h['morphWeapon2'] = bits.boolean()
    h['weaponSkin1'] = bits.read(15)
    return h


def player(bits, hero_count, version=271):
    fields = ['colorSchemeId', 'spawnBotId', 'companionId', 'emitterId', 'trailEffectId', 'playerThemeId']
    p = {key: bits.u32() for key in fields}
    p['taunts'] = [bits.u32() for _ in range(8)]
    p['winTauntId'], p['loseTauntId'] = bits.read(16), bits.read(16)
    p['ownedTauntBitfields'] = []
    while bits.boolean():
        require(len(p['ownedTauntBitfields']) < 4096, 'Too many taunt bitfields')
        p['ownedTauntBitfields'].append(bits.u32())
    p['avatarId'], p['team'], p['connectionTime'] = bits.read(16), bits.signed(), bits.signed()
    p['heroTypes'] = [hero(bits) for _ in range(hero_count)]
    p['isBot'], p['handicapsEnabled'] = bits.boolean(), bits.boolean()
    for field in ['handicapStockCount', 'handicapDamageDoneMult', 'handicapDamageTakenMult']:
        p[field] = bits.u32() if p['handicapsEnabled'] else None
    return p


def checksum(game, *, include_handicaps=True):
    total = game['levelId'] * 47
    for entity in game['entities']:
        p = entity['playerData']
        for field, multiplier in [('colorSchemeId', 5), ('spawnBotId', 93),
                                  ('emitterId', 97), ('playerThemeId', 53),
                                  ('winTauntId', 37), ('loseTauntId', 41), ('team', 43)]:
            total += p[field] * multiplier
        total += sum(t * (13 + i) for i, t in enumerate(p['taunts']))
        total += sum(t.bit_count() * (11 + i) for i, t in enumerate(p['ownedTauntBitfields']))
        for i, h in enumerate(p['heroTypes']):
            packed = (h['weaponSkin2'] << 16) | h['weaponSkin1'] | (int(h['morphWeapon2']) << 15)
            total += h['heroId'] * (17 + i) + h['costumeId'] * (7 + i)
            total += h['stanceIndex'] * (3 + i) + packed * (2 + i)
        if not include_handicaps:
            continue
        if p['handicapsEnabled']:
            total += p['handicapStockCount'] * 31
            total += round(p['handicapDamageDoneMult'] / 10) * 3
            total += round(p['handicapDamageTakenMult'] / 10) * 23
        else:
            total += 29
    return (total & 0xFFFFFFFF) % 173


def game_data(bits, version=271):
    setting_names = ['flags', 'maxPlayers', 'duration', 'roundDuration', 'startingLives',
                     'scoringTypeId', 'scoreToWin', 'gameSpeed', 'damageMultiplier',
                     'levelSetId', 'itemSpawnRuleSetId', 'weaponSpawnRateId',
                     'gadgetSpawnRateId', 'customGadgetSelection', 'variation']
    game = {'settings': {name: bits.u32() for name in setting_names}, 'levelId': bits.u32()}
    count = bits.read(16)
    require(1 <= count <= 5, f'Invalid hero count: {count}')
    game['heroCount'] = count
    game['entities'] = []
    while bits.boolean():
        require(len(game['entities']) < 31, 'Too many entities')
        game['entities'].append({'entityId': bits.signed(), 'playerId': bits.signed() if version != 263 else None,
                                 'name': bits.string(), 'playerData': player(bits, count, version)})
    require(game['entities'], 'No entities')
    game['checksum'] = bits.u32()
    game['calculatedChecksum'] = checksum(game)
    require(game['checksum'] == game['calculatedChecksum'], 'Game-data checksum mismatch')
    return game


def faces(bits):
    rows = []
    while bits.boolean():
        rows.append({'entityId': bits.read(5), 'timestampRaw': bits.signed()})
        require(len(rows) <= 100_000, 'Too many faces')
    return rows


def parse(blob):
    bits = Bits(blob)
    version = bits.u32()
    if version > 1000 and bits.data[0] >> 5 == 3:
        from .replay_legacy import parse_legacy
        return parse_legacy(blob)
    require(version in {263, 271}, f'Unsupported modern replay format {version}')
    result = {'version': version, 'results': [], 'objectSequence': []}
    seen = set()
    while True:
        offset = bits.pos
        tag = bits.read(4)
        result['objectSequence'].append({'tag': tag, 'bitOffset': offset})
        require(len(result['objectSequence']) < 1000, 'Too many objects')
        if tag == 2:
            break
        require(tag in {1, 3, 4, 5, 6, 7}, f'Unknown or invalid object {tag} at bit {offset}')
        if tag != 6:
            require(tag not in seen, f'Duplicate singleton object {tag}')
        seen.add(tag)
        if tag == 3:
            seed, playlist = bits.u32(), bits.u32()
            result['header'] = {'randomSeed': seed, 'playlistId': playlist,
                                'playlistName': bits.string() if playlist else None,
                                'onlineGame': bits.boolean()}
        elif tag == 4:
            result['gameData'] = game_data(bits, result['version'])
        elif tag in (5, 7):
            result['knockoutFaces' if tag == 5 else 'otherFaces'] = faces(bits)
        elif tag == 6:
            row = {'lengthRaw': bits.u32(), 'scores': {}}
            if bits.boolean():
                while bits.boolean():
                    entity_id, score = str(bits.read(5)), bits.signed(16)
                    require(entity_id not in row['scores'], 'Duplicate score entity')
                    row['scores'][entity_id] = score
            row['endOfMatchFanfareId'] = bits.u32()
            result['results'].append(row)
        elif tag == 1:
            result['inputs'] = {}
            while bits.boolean():
                entity_id, count = str(bits.read(5)), bits.signed()
                require(0 <= count <= 1_000_000, f'Invalid input count {count}')
                require(entity_id not in result['inputs'], 'Repeated input entity block; not silently merging')
                rows = []
                for _ in range(count):
                    timestamp = bits.signed()
                    mask = bits.read(14) if bits.boolean() else 0
                    rows.append({'timestampRaw': timestamp, 'inputMask': mask})
                result['inputs'][entity_id] = rows
    require({1, 3, 4, 5}.issubset(seen), 'Missing required replay objects')
    # Upstream Load stops after the first End. Its Save adds another End plus
    # a footer; native 11.00 instead stops at End followed by zero bit padding.
    # Accept precisely these two complete encodings, never ignore extra bytes.
    remaining = len(bits.data) * 8 - bits.pos
    footer_present = remaining > 7
    if footer_present:
        require(bits.read(4) == 2, 'Missing second end marker in library-writer footer')
    padding = (-bits.pos) % 8
    require(bits.read(padding) == 0, 'Nonzero alignment padding')
    if footer_present:
        footer_version, magic = bits.u32(), bits.u32()
        require(footer_version == result['version'], 'Footer version mismatch')
        require(magic == 0xC7EE5EE1, f'Footer magic mismatch: {magic:#x}')
    require(bits.pos == len(bits.data) * 8, 'Trailing undecoded data')
    ids = {str(e['entityId']) for e in result['gameData']['entities']}
    require(len(ids) == len(result['gameData']['entities']), 'Duplicate entity IDs')
    require(set(result['inputs']).issubset(ids), 'Unknown input entity IDs')
    for entity_id, rows in result['inputs'].items():
        times = [r['timestampRaw'] for r in rows]
        require(times == sorted(times) and all(t >= 0 for t in times), 'Invalid input chronology')
    for key in ['knockoutFaces', 'otherFaces']:
        for row in result.get(key, []):
            require(str(row['entityId']) in ids and row['timestampRaw'] >= 0, 'Invalid face record')
    for row in result['results']:
        require(set(row['scores']).issubset(ids), 'Unknown result entity IDs')
    result['validation'] = {'zlibStreamComplete': True, 'gameDataChecksum': True,
                            'footerPresent': footer_present,
                            'footerVersionMatches': True if footer_present else None,
                            'footerMagicMatches': True if footer_present else None,
                            'endMarkerAndPadding': True,
                            'entirePayloadConsumed': True, 'inputChronology': True,
                            'entityReferences': True, 'decompressedBytes': len(bits.data),
                            'timestampUnit': 'unverified raw game time',
                            'pixelAlignmentVerified': False, 'trainingReady': False}
    return result

