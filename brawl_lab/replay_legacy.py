"""Strict format-196/197/198 reader for the pinned patch-5.05--5.07 archive.

Settings are preserved as opaque bits (299 bits in 196/197, 320 in 198): their
field meanings have not been fully reconstructed. Player layout is based on the
MIT replay reader with observed version differences (connectionTime starts in
198; none of these versions stores handicap or result-fanfare fields). Version repetitions,
checksum, entity references, chronology, and entire payload consumption are
required. No byte scanning, footer bypass, or compatibility rewriting.
Layout reference: brawlhalla-replay-reader 1.0.3, Copyright (c) 2022 Harry
Whittle, MIT. See LICENSE.brawlhalla-replay-reader. Local version adaptations
are verified against the pinned archive; opaque settings are not game state.
"""
from .replay_format import Bits, require, hero, checksum, faces


def legacy_player(bits, count, version=196):
    p={key:bits.u32() for key in ['colorSchemeId','spawnBotId','emitterId','playerThemeId']}
    p.update(companionId=None,trailEffectId=None,connectionTime=None)
    p['taunts']=[bits.u32() for _ in range(8)]
    p['winTauntId'],p['loseTauntId']=bits.read(16),bits.read(16)
    p['ownedTauntBitfields']=[]
    while bits.boolean():
        require(len(p['ownedTauntBitfields'])<4096,'Too many taunt fields')
        p['ownedTauntBitfields'].append(bits.u32())
    p['avatarId'],p['team']=bits.read(16),bits.signed()
    if version == 198:
        p['connectionTime'] = bits.signed()
    p['heroTypes']=[hero(bits) for _ in range(count)]
    p['isBot'],p['handicapsEnabled']=bits.boolean(),None
    for key in ['handicapStockCount','handicapDamageDoneMult','handicapDamageTakenMult']:
        p[key]=bits.u32() if p['handicapsEnabled'] else None
    return p


def parse_legacy(blob):
    bits=Bits(blob)
    result={'results':[],'objectSequence':[]}
    seen=set()
    while True:
        offset=bits.pos;tag=bits.read(3)
        result['objectSequence'].append({'tag':tag,'bitOffset':offset})
        require(len(result['objectSequence'])<1000,'Too many objects')
        if tag==2:break
        require(tag in {1,3,4,5,6,7},f'Unknown legacy tag {tag}')
        if tag!=6:
            require(tag not in seen,'Duplicate legacy singleton record')
        seen.add(tag)
        if tag==3:
            seed,version,playlist=bits.u32(),bits.u32(),bits.u32()
            require(version in {196,197,198},f'Unsupported legacy format {version}')
            result['version']=version
            result['header']={'randomSeed':seed,'playlistId':playlist,
                'playlistName':bits.string() if playlist else None,'onlineGame':bits.boolean()}
        elif tag==4:
            require(result.get('version') in {196,197,198},'Header must precede game data')
            settings=''.join(str(bits.read(1)) for _ in range(320 if result['version']==198 else 299))
            game={'settingsRawBits':settings,'settings':None,'levelId':bits.u32(),'heroCount':bits.read(16),'entities':[]}
            require(1<=game['heroCount']<=5,'Invalid legacy hero count')
            while bits.boolean():
                require(len(game['entities'])<31,'Too many entities')
                game['entities'].append({'entityId':bits.signed(),'playerId':None,'name':bits.string(),
                    'playerData':legacy_player(bits,game['heroCount'],result['version'])})
            require(game['entities'],'No legacy entities')
            require(bits.u32()==result['version'],'Legacy game-data version mismatch')
            game['checksum']=bits.u32();game['calculatedChecksum']=checksum(game,include_handicaps=False)
            require(game['checksum']==game['calculatedChecksum'],'Legacy game-data checksum mismatch')
            result['gameData']=game
        elif tag==1:
            result['inputs']={}
            while bits.boolean():
                entity,count=str(bits.read(5)),bits.signed()
                require(0<=count<=1_000_000,'Invalid input count')
                require(entity not in result['inputs'],'Duplicate entity input block')
                rows=[]
                for _ in range(count):
                    timestamp=bits.signed();mask=bits.read(14) if bits.boolean() else 0
                    rows.append({'timestampRaw':timestamp,'inputMask':mask})
                result['inputs'][entity]=rows
        elif tag in (5,7):
            result['knockoutFaces' if tag==5 else 'otherFaces']=faces(bits)
        elif tag==6:
            row={'lengthRaw':bits.u32(),'scores':{}}
            require(bits.u32()==result['version'],'Legacy result version mismatch')
            if bits.boolean():
                while bits.boolean():
                    entity,score=str(bits.read(5)),bits.signed(16)
                    require(entity not in row['scores'],'Repeated result entity')
                    row['scores'][entity]=score
            row['endOfMatchFanfareId']=None
            result['results'].append(row)
    require({1,3,4,5}.issubset(seen),'Missing required legacy records')
    padding=(-bits.pos)%8
    require(bits.read(padding)==0,'Nonzero legacy padding')
    require(bits.pos==len(bits.data)*8,'Trailing legacy data')
    ids={str(e['entityId']) for e in result['gameData']['entities']}
    require(len(ids)==len(result['gameData']['entities']),'Duplicate legacy entity')
    require(set(result['inputs']).issubset(ids),f"Unknown legacy input entities {sorted(set(result['inputs'])-ids)}")
    for rows in result['inputs'].values():
        times=[r['timestampRaw'] for r in rows]
        require(times==sorted(times) and all(t>=0 for t in times),'Invalid legacy chronology')
    for key in ['knockoutFaces','otherFaces']:
        for row in result.get(key,[]):
            require(str(row['entityId']) in ids and row['timestampRaw']>=0,'Invalid legacy event reference')
    for row in result['results']:
        require(set(row['scores']).issubset(ids),'Unknown legacy result entity')
    result['validation']={'zlibStreamComplete':True,'gameDataChecksum':True,'repeatedVersionsMatch':True,
        'endMarkerAndPadding':True,'entirePayloadConsumed':True,'inputChronology':True,'entityReferences':True,
        'decompressedBytes':len(bits.data),'timestampUnit':'unverified raw game time',
        'pixelAlignmentVerified':False,'trainingReady':False,'settingsDecoded':False}
    return result
