"""Offline fixtures; no test controls Brawlhalla or calls a capture API."""
import json
from pathlib import Path
import zlib

import numpy as np
import pytest
import torch

from brawl_lab.legacy.models import PortableAdaptivePool
from brawl_lab.legacy.replay_capture import ReplayBackend
from brawl_lab.legacy.replay_data import buttons_at, control_segments, fit_clock, timeline, split_matches, verify_capture_identity, inventory
from brawl_lab.replay_format import parse, Bits
from brawl_lab.legacy.replay_train import ChunkPolicy, ReplayWorld, history, load_replay_model


def test_uncertain_inputs_remain_unknown_and_bit_specific():
    times, masks = timeline([{'timestampRaw':100,'inputMask':4},
                             {'timestampRaw':200,'inputMask':4|128},
                             {'timestampRaw':216,'inputMask':4}])
    bits, known = buttons_at(times,masks,np.array([50,150,205,250]),uncertainty=20)
    assert not known[0].any()  # before the first recorded event
    assert known[1].all() and bits[1,2] == 1
    assert known[2,2] and not known[2,7]  # movement stable; brief attack ambiguous
    assert bits[2,7] == 1  # value retained, mask carries uncertainty
    assert known[3].all() and bits[3,7] == 0


def test_joint_control_segments_preserve_short_taps_and_order():
    left=(np.array([0,20,36]),np.array([0,128,0]))
    right=(np.array([0,25]),np.array([8,4]))
    segments,length=control_segments([left,right],10,50)
    assert length==4
    np.testing.assert_allclose(segments[:length,28],[.010,.005,.011,.014])
    assert segments[1,7]==segments[2,7]==1 and segments[3,7]==0
    assert segments[1,14+3]==1 and segments[2,14+2]==1
    assert not segments[length:].any()


def sample_clock(speed=1000):
    return [{'index':i,'capture_s':100+i/20,'clock_s':int(i/20*speed/1000),
             'total_s':30,'capture_span_s':.02} for i in range(500)]


def test_clock_fit_and_discontinuity_rejection():
    fit=fit_clock(sample_clock())
    assert fit['raw_ms_per_capture_s']==pytest.approx(1000,abs=1)
    assert fit['uncertainty_ms']>=48 and not fit['verified_against_game_events']
    samples=sample_clock()
    samples[200]['clock_s']=1
    with pytest.raises(ValueError,match='rewound'):
        fit_clock(samples)
    with pytest.raises(ValueError,match='Too few'):
        fit_clock([])
    slower=fit_clock(sample_clock(500),playback_speed=.5)
    assert slower['raw_ms_per_capture_s']==pytest.approx(500,abs=1)
    with pytest.raises(ValueError,match='speed changes'):
        fit_clock(sample_clock(500))


def test_rerender_is_not_a_new_match(monkeypatch,tmp_path):
    import brawl_lab.legacy.replay_data as module
    monkeypatch.setattr(module,'load_visual',lambda *a,**kw: ({},{'replay_sha256':'same-match'}))
    with pytest.raises(ValueError,match='two independent'):
        split_matches([tmp_path/'render1.npz',tmp_path/'render2.npz'],tmp_path/'split.json')
    assert not (tmp_path/'split.json').exists()


def test_history_is_causal_and_handles_start_padding():
    frames=np.stack([np.full((3,72,128),i,dtype=np.uint8) for i in range(8)])
    assert history(frames,1)[:,0,0].tolist()==[0]*9+[1]*3
    assert history(frames,5)[:,0,0].tolist()==[2]*3+[3]*3+[4]*3+[5]*3


def test_models_learn_from_masked_buttons_and_ordered_controls():
    torch.manual_seed(8)
    torch.set_num_threads(1)
    pixels=torch.randint(0,256,(2,12,72,128),dtype=torch.uint8)
    policy=ChunkPolicy(4)
    logits=policy(pixels,torch.tensor([0,1]))
    known=torch.zeros_like(logits);known[:,:,2]=1
    target=torch.ones_like(logits)
    loss=(torch.nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none')*known).sum()/known.sum()
    loss.backward()
    assert policy.actor[-1].weight.grad.abs().sum()>0
    world=ReplayWorld()
    controls=torch.zeros(2,48,29);controls[:,0,2]=1;controls[:,0,28]=.08
    lengths=torch.ones(2,dtype=torch.int64)
    first,state=world(pixels,controls,lengths)
    assert first.shape==(2,3,72,128) and state.shape==(2,128)
    second,_=world(torch.cat([pixels[:,3:].float()/255,first],1),controls,lengths,state)
    (second-pixels[:,-3:].float()/255).square().mean().backward()
    assert world.control.weight_ih_l0.grad.abs().sum()>0
    # Padding cannot change model output.
    padded=controls.clone();padded[:,1:,:]=100
    with torch.no_grad():
        np.testing.assert_allclose(world(pixels,padded,lengths)[0].numpy(),first.detach().numpy(),atol=1e-6)


def test_replay_backend_has_explicit_opt_in(tmp_path):
    with pytest.raises(RuntimeError,match='live-approved'):
        ReplayBackend(tmp_path/'never')
    assert not (tmp_path/'never').exists()


@pytest.mark.skipif(not torch.backends.mps.is_available(),reason='Mac GPU check')
def test_mps_pool_matches_cpu_values_and_gradients():
    torch.manual_seed(4)
    cpu=torch.randn(2,3,7,14,requires_grad=True)
    mps=cpu.detach().to('mps').requires_grad_()
    reference=PortableAdaptivePool((3,4))(cpu)
    actual=PortableAdaptivePool((3,4))(mps)
    np.testing.assert_allclose(actual.detach().cpu(),reference.detach(),atol=1e-6)
    actual.sum().backward();reference.sum().backward()
    np.testing.assert_allclose(mps.grad.cpu(),cpu.grad,atol=1e-6)


def test_decoder_fails_closed_on_invalid_compression():
    for value in [b'',b'not a replay',zlib.compress(b'')+b'junk']:
        with pytest.raises((ValueError,zlib.error)):
            parse(value)


def test_installed_replay_decode_is_unchanged():
    path=Path(__file__).parents[1]/"data/raw/local/bot-vs-bot-2026-10-23/[11.00] Eternity'sEnd.replay"
    if not path.exists():pytest.skip('Local game data is intentionally not checked into Git')
    replay=parse(path.read_bytes())
    assert replay['version']==271
    assert sum(len(r) for r in replay['inputs'].values())==1940
    assert len(replay['knockoutFaces'])==5
    with pytest.raises(ValueError):parse(path.read_bytes()+b'junk')


def test_audit_records_bad_compression_and_continues(tmp_path):
    (tmp_path/'bad.replay').write_bytes(b'not zlib')
    result=inventory(tmp_path,tmp_path/'audit.json')
    assert result['files']==1 and result['decoded_unique']==0
    assert 'zlib' in json.loads((tmp_path/'audit.json').read_text())['files_detail'][0]['error']


def test_capture_identity_rejects_wrong_replay_or_incomplete_ocr(tmp_path):
    import hashlib
    replay_path=tmp_path/'[11.00] TestMap.replay';replay_path.write_bytes(b'fixture identity only')
    notes={'replay_sha256':hashlib.sha256(replay_path.read_bytes()).hexdigest(),
           'identity_reviewed':True,'controller_provenance':'bot_vs_bot'}
    (tmp_path/'notes.json').write_text(json.dumps(notes))
    events=[{'kind':'frame','index':i,'path':f'{i}.jpg','capture_request_s':i,'capture_complete_s':i+.01} for i in range(10)]
    ocr=[{'index':i,'path':f'{i}.jpg','texts':[{'text':t,'confidence':1} for t in ['[11.00] TestMap','Pause','00:05/00:30']]} for i in range(10)]
    for name,rows in [('events',events),('ocr',ocr)]:
        (tmp_path/f'{name}.jsonl').write_text('\n'.join(map(json.dumps,rows)))
    replay={'results':[{'lengthRaw':28000}]}
    proof=verify_capture_identity(tmp_path,replay_path,replay,events,ocr,'bot_vs_bot')
    assert proof['matching_filename_frames']==10 and not proof['cryptographically_bound_to_render']
    with pytest.raises(ValueError,match='every captured frame'):
        verify_capture_identity(tmp_path,replay_path,replay,events,ocr[:-1],'bot_vs_bot')
    with pytest.raises(ValueError,match='provenance'):
        verify_capture_identity(tmp_path,replay_path,replay,events,ocr,'human_vs_human')
    replay_path.write_bytes(b'different replay')
    with pytest.raises(ValueError,match='replay_sha256'):
        verify_capture_identity(tmp_path,replay_path,replay,events,ocr,'bot_vs_bot')


@pytest.mark.parametrize('version',[196,197,198,263,271])
def test_each_installed_format_rejects_corruption(version):
    root=Path(__file__).parents[1]
    report=root/'data/research-2026-10-23/full-decoder-audit.json'
    if not report.exists():pytest.skip('Downloaded data intentionally stays outside Git')
    row=next(r for r in json.loads(report.read_text())['files_detail'] if r.get('version')==version)
    blob=(root/row['path']).read_bytes();replay=parse(blob)
    assert replay['validation']['entirePayloadConsumed']
    assert sum(map(len,replay['inputs'].values()))==row['inputs']
    assert (replay['gameData']['settings'] is None)==(version<200)
    plain=Bits(blob).data;xor=bytes(a^b for a,b in zip(plain,zlib.decompress(blob)))
    game_index=next(i for i,r in enumerate(replay['objectSequence']) if r['tag']==4)
    bad_checksum=bytearray(plain);bit=replay['objectSequence'][game_index+1]['bitOffset']-1
    bad_checksum[bit//8]^=1<<(7-bit%8)
    corrupt=zlib.compress(bytes(a^b for a,b in zip(bad_checksum,xor)))
    for value in [blob[:-4],blob+b'extra',corrupt]:
        with pytest.raises(ValueError):parse(value)


def test_old_and_new_world_checkpoints_roundtrip(tmp_path):
    for timed in [False,True]:
        model=ReplayWorld(timed=timed)
        path=tmp_path/f'{timed}.pt'
        torch.save({'format':'brawl_replay_model_v1','kind':'world',
                    'architecture':'timed_recurrent_visual_v2' if timed else 'recurrent_visual_v1',
                    'state_dict':model.state_dict()},path)
        loaded,_=load_replay_model(path)
        assert (loaded.timing is not None)==timed
        assert all(torch.equal(v,loaded.state_dict()[k]) for k,v in model.state_dict().items())
