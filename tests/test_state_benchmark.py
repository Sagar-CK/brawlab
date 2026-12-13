import copy
import json
import zlib
from pathlib import Path

import numpy as np
import pytest

from brawl_lab.collector_dataset import record_dtype
from brawl_lab.collector_dataset import convert
from brawl_lab.state_arena import complete, header_key, score, summarize
from brawl_lab.state_benchmark import development_schedule, validate_header


def bank():
    return dict(game_build="b4352ef2a1c9", cadence_ms=16, lives=3, match_limit_ms=480000,
                action_mode="sample", temperature=1., draw_score=.5,
                setups=[dict(setup_id="development-4-00", seed=99, policy_slot=i,
                             policy_rng_seed=99+i, opponent_level=4, stage="SmallFangwild",
                             legends=["lordvraxx", "ragnir"]) for i in (0, 1)])


def test_adapter_mirrors_without_swapping_legends():
    rows = development_schedule(bank(), ["development-4-00"])
    assert [r["difficulty"] for r in rows] == [[8, 4], [4, 8]]
    assert rows[0]["legends"] == rows[1]["legends"]
    assert rows[0]["seed"] == rows[1]["seed"]
    assert rows[0]["policy_rng_seed"] != rows[1]["policy_rng_seed"]
    with pytest.raises(ValueError, match="development"):
        development_schedule(bank(), ["final-4-00"])
    broken = bank(); broken["setups"].pop()
    with pytest.raises(ValueError, match="both slots"):
        development_schedule(broken, ["development-4-00"])


def test_score_both_slots_and_draw(tmp_path):
    h = dict(entity_ids=[1,2], config=dict(difficulty=[8,4], forced_seed=99, entry={}),
             entities=[dict(id=i, hero=dict(mDisplayName="a")) for i in (1,2)],
             layout=dict(SLOTS=["damage"], BOOLS=[], EFIELDS=[], IFIELDS=["mask"], CFIELDS=[],
                         types=dict(E={}, I={"mask":3}, C={}), aliases=dict(damage="S:damage", input_mask="I:mask")),
             result=dict(reason="game_over", match_start=0, final=[dict(id=1,life_state=0),dict(id=2,life_state=7)],
                         kos=[dict(id=2,t=16),dict(id=2,t=32),dict(id=2,t=48)]), ticks=dict(real_ms=100))
    rec = np.zeros(5, record_dtype(h)); rec["t"] = np.arange(5)*16
    rec["e1_I:mask"] = [0,1,2,3,4]; rec["e2_I:mask"] = [0,5,6,7,8]
    p=tmp_path/"match.json"; p.with_suffix(".bin.z").write_bytes(zlib.compress(rec.tobytes()))
    keys=[]
    for slot in (0,1):
        h["config"]["entry"]={"policy_slot":slot}; p.write_text(json.dumps(h))
        np.savez(p.with_suffix(".policy.npz"), t=np.arange(4)*16,
                 mask=[1,2,3,4] if slot==0 else [5,6,7,8], ms=[1]*4, entropy=[1]*4)
        r=score(p)
        assert r["outcome"] == ("win" if slot==0 else "loss")
        assert r["level"] == (4 if slot==0 else 8)
        assert r["applied_match"] == 1.
        keys.append(header_key(h))
    assert keys[0] != keys[1]
    h["result"].update(reason="max_match_sim_ms",kos=[],final=[dict(id=i,life_state=0) for i in (1,2)])
    assert not complete(h)
    h["config"]["entry"]["benchmark"]="development"
    assert not complete(h)
    h["config"]["entry"]["match_limit_ms"]=480000
    h["ticks"]["last_t"]=480000
    assert complete(h)
    h["config"]["entry"].pop("benchmark")
    p.write_text(json.dumps(h)); r=score(p)
    assert r["outcome"] == "draw"
    assert summarize([r])["match_score"] == .5
    assert summarize([r])["win_rate"] == 0.


def test_wrong_legend_slot_stage_or_cadence_cannot_pass():
    row = development_schedule(bank(), ["development-4-00"])[1]
    h = dict(version="brawl-lab-arena-2b/b4352ef2a1c9", config=dict(entry=row,forced_seed=99),
             level={"_-02r":"SmallFangwild"}, entity_ids=[1,2], lives_setting=3,
             layout=dict(mode_duration_s=480), ticks=dict(gaps=0), policy=dict(entity_index=1),
             entities=[dict(id=1,hero=dict(mDisplayName="LORD VRAXX"),bot_difficulty=4),
                       dict(id=2,hero=dict(mDisplayName="RAGNIR"),bot_difficulty=8)])
    assert validate_header(h) == []
    unicode_hero=copy.deepcopy(h)
    unicode_hero["config"]["entry"]["legends"][0]="bödvar"
    unicode_hero["entities"][0]["hero"]["mDisplayName"]="BÖDVAR"
    assert validate_header(unicode_hero) == []
    for change in (lambda x:x["policy"].update(entity_index=0),
                   lambda x:x["level"].update({"_-02r":"SmallDragon"}),
                   lambda x:x["entities"][0]["hero"].update(mDisplayName="ORION"),
                   lambda x:x["ticks"].update(gaps=1)):
        broken=copy.deepcopy(h); change(broken)
        assert validate_header(broken)


def test_deadline_rejects_partial_or_late_failure():
    h = dict(config=dict(entry=dict(benchmark="development",match_limit_ms=480000)),
             result=dict(reason="max_match_sim_ms",match_start=1000,final=[]),ticks=dict(last_t=480984))
    assert not complete(h)
    h["ticks"]["last_t"]=481000
    assert complete(h)
    h["ticks"]["last_t"]=481016
    assert complete(h)
    h["ticks"]["last_t"]=481032
    assert not complete(h)
    h["ticks"]["last_t"]=481000
    h["result"]["reason"]="policy_timeout"
    assert not complete(h)


def test_capped_conversion_is_diagnostic_only_and_requires_full_ticks(tmp_path):
    row = development_schedule(bank(), ["development-4-00"])[0]
    fields = ["x","y","vx","vy","damage","life_state","mask","extra"]
    h = dict(version="brawl-lab-arena-2b/b4352ef2a1c9",entity_ids=[1,2],lives_setting=3,
             config=dict(entry=row,forced_seed=99),level={"_-02r":"SmallFangwild","mDisplayName":"Small Fangwild"},
             entities=[dict(id=1,hero=dict(mDisplayName="LORD VRAXX"),bot_difficulty=8),
                       dict(id=2,hero=dict(mDisplayName="RAGNIR"),bot_difficulty=4)],
             layout=dict(SLOTS=fields,BOOLS=[],EFIELDS=[],IFIELDS=[],CFIELDS=[],types=dict(E={},I={},C={}),
                         mode_duration_s=480,aliases={k:"S:"+k for k in fields if k != "extra"}),
             result=dict(reason="max_match_sim_ms",match_start=1000,kos=[],winners=[1,2],
                         final=[dict(id=i,life_state=0) for i in (1,2)]),
             ticks=dict(n=30001,last_t=481000,gaps=0))
    h["layout"]["aliases"]["input_mask"] = h["layout"]["aliases"].pop("mask")
    rec=np.zeros(30001,record_dtype(h));rec["t"]=1000+np.arange(30001)*16
    p=tmp_path/"cap.json";p.write_text(json.dumps(h))
    p.with_suffix(".bin.z").write_bytes(zlib.compress(rec.tobytes()))
    out=tmp_path/"diagnostic";out.mkdir()
    assert convert(p,out)[0] is None
    path,status=convert(p,out,diagnostic_benchmark=True)
    assert status=="converted"
    with np.load(path) as z:
        report=json.loads(str(z["report"]))
        assert report["diagnostic_only"] and report["winners"] is None
        assert z["t_ms"][-1]==480000
    Path(path).unlink()
    p.with_suffix(".bin.z").write_bytes(zlib.compress(rec[:-1].tobytes()))
    assert convert(p,out,diagnostic_benchmark=True)[1]=="invalid_benchmark_ticks"
