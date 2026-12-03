"""Offline fixtures only. These tests never construct NativeBackend with approval."""
import copy
import io
import base64
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from brawl_lab.legacy.backend import NativeBackend
from brawl_lab.legacy.config import PLAYERS, action_keys, contract, digest, load_config, validate_config
from brawl_lab.legacy.env import BrawlParallelEnv
from brawl_lab.legacy.models import Policy, WorldModel
from brawl_lab.legacy.perception import PerceptionError, State, StockReward, TemplateObserver
from brawl_lab.legacy.storage import file_hash, history_at, load_episode, load_model, save_episode, save_model
from brawl_lab.legacy.train import advantages, train_ppo, train_world
from brawl_lab.legacy.planner import choose_action

torch.set_num_threads(1)


@pytest.fixture
def config():
    return load_config(Path(__file__).parents[1]/"legacy/mac-adapter/configs/mac.example.json")


def test_live_access_requires_approval_and_routing(config, tmp_path):
    with pytest.raises(RuntimeError, match="approval"):
        NativeBackend(config, tmp_path/"never")
    config.update(controls_verified=True, calibration_reviewed=True)
    with pytest.raises(RuntimeError, match="routing"):
        NativeBackend(config, tmp_path/"never", live_approved=True)
    assert not (tmp_path/"never").exists()


def test_actions_and_player_bindings(config):
    assert action_keys(config, PLAYERS[0], 4) == ["a", "w"]
    with pytest.raises(ValueError):
        action_keys(config, PLAYERS[0], -1)
    broken = copy.deepcopy(config)
    broken["bindings"][PLAYERS[1]]["left"] = "a"
    with pytest.raises(ValueError, match="distinct"):
        validate_config(broken)
    broken = copy.deepcopy(config)
    broken["max_step_seconds"] = float("nan")
    with pytest.raises(ValueError, match="max_step"):
        validate_config(broken)
    broken = copy.deepcopy(config)
    broken["reset_recipe"] = [{"keys": ["command"], "ms": 100}]
    with pytest.raises(ValueError, match="menu"):
        validate_config(broken)


def test_reward_is_zero_sum_and_rejects_resets():
    r = StockReward(3)
    r.reset(State("match", (3,3)))
    assert r.update(State("match", (3,2))) == ((1.0,-1.0), False)
    with pytest.raises(PerceptionError, match="stock jump"):
        r.update(State("match", (3,3)))
    assert r.update(State("win_2", None, 1)) == ((-3.0,3.0), True)
    with pytest.raises(RuntimeError):
        r.update(State("win_2", None, 1))


def test_gae_bootstraps_time_limits_but_not_death():
    args = dict(rewards=np.array([1.]), values=np.array([2.]), next_values=np.array([10.]),
                dt=np.array([.1]), reference_dt=.1, gamma=.9)
    assert advantages(**args, terminated=np.array([True]), truncated=np.array([False]))[0] == -1
    assert advantages(**args, terminated=np.array([False]), truncated=np.array([True]))[0] == 8
    args["dt"] = np.array([.2])
    assert advantages(**args, terminated=np.array([False]), truncated=np.array([True]))[0] == pytest.approx(7.1)


def test_template_confidence_rejects_ambiguous_readings(tmp_path):
    templates=[]
    for region, x, labels in (("phase",0,["match","win_1","win_2"]),("stock_1",2,["2","3"]),("stock_2",4,["2","3"])):
        for i,label in enumerate(labels):
            buffer=io.BytesIO()
            Image.new("RGB",(2,2),(i*100,)*3).save(buffer,format="PNG")
            templates.append({"region":region,"label":label,"box":[x,0,2,2],"png":base64.b64encode(buffer.getvalue()).decode()})
    calibration=tmp_path/"calibration.json"
    calibration.write_text(json.dumps({"schema_version":1,"frame_size":[6,2],"templates":templates}))
    observer=TemplateObserver(calibration)
    image=Image.new("RGB",(6,2),0)
    path=tmp_path/"fixture.png"
    image.save(path)
    assert observer.read(path) == State("match",(2,2))
    Image.new("RGB",(6,2),(50,50,50)).save(path)
    with pytest.raises(PerceptionError):
        observer.read(path)


def test_parallel_environment_joint_action_and_termination(config, tmp_path):
    image=tmp_path/"fixture.png"
    Image.new("RGB",(128,72),(3,4,5)).save(image)
    class FixtureBackend:
        source="synthetic_test_fixture"
        time=0.0
        last=None
        closed=False
        def observe(self):
            self.time+=.1
            return {"path":str(image),"capture_complete_s":self.time,"capture_request_s":self.time-.01}
        def step(self, keys, ms):
            self.last=keys
            return self.observe()
        def close(self): self.closed=True
    class FixtureObserver:
        def __init__(self): self.states=iter([State("match",(3,3)),State("match",(3,2)),State("win_1",None,0)])
        def read(self,path): return next(self.states)
    backend=FixtureBackend()
    env=BrawlParallelEnv(backend,FixtureObserver(),config)
    obs,_=env.reset(options={"already_in_match":True})
    assert all(env.observation_space(p).contains(obs[p]) for p in PLAYERS)
    with pytest.raises(ValueError): env.step({PLAYERS[0]:1.5,PLAYERS[1]:2})
    obs,rewards,ends,cuts,info=env.step({PLAYERS[0]:1,PLAYERS[1]:2})
    assert backend.last==[["a"],["right"]]
    assert rewards=={PLAYERS[0]:1,PLAYERS[1]:-1}
    assert not any(ends.values())
    _,_,ends,_,_=env.step({PLAYERS[0]:0,PLAYERS[1]:0})
    assert all(ends.values()) and env.agents==[]
    env.close()
    assert backend.closed


def fixture_episode(config, path, policy, checkpoint, session="fixture-A"):
    frames=np.zeros((10,3,72,128),np.uint8)
    rows=[]
    for t in range(6):
        pixels=torch.from_numpy(history_at(frames,t))[None].repeat(2,1,1,1)
        with torch.no_grad():
            dist,value=policy(pixels,torch.tensor([0,1]))
            actions=torch.tensor([1,2])
            logs=dist.log_prob(actions).numpy()
        rows.append({"actions":actions.numpy(),"log_probs":logs,"values":value.numpy(),"next_values":value.numpy(),
                     "rewards":[float(t==5),-float(t==5)],"terminated":t==5,"truncated":False,"dt":.1})
    sha=file_hash(checkpoint)
    meta={"format":1,"source":"synthetic_test_fixture","contract_hash":digest(contract(config)),
          "learner_hash":sha,"policy_hashes":[sha,sha],"learner_slot":0,"evaluation":False,"session_id":session}
    save_episode(path,frames,rows,meta)


def test_checkpoint_and_training_version_checks(config,tmp_path):
    policy=Policy(len(config["actions"]))
    checkpoint=tmp_path/"policy.pt"
    save_model(checkpoint,policy,"policy",config)
    data=tmp_path/"data";data.mkdir()
    fixture_episode(config,data/"a.npz",policy,checkpoint)
    with pytest.raises(ValueError,match="real game"):
        load_episode(data/"a.npz",config)
    result=train_ppo(config,checkpoint,data,tmp_path/"updated.pt",epochs=1,batch_size=3,device="cpu",allow_fixture=True)
    assert result["updates"]==2
    updated,_=load_model(tmp_path/"updated.pt",config)
    assert any(not torch.equal(a,b) for a,b in zip(policy.parameters(),updated.parameters()))
    with pytest.raises(ValueError,match="exact learner"):
        train_ppo(config,tmp_path/"updated.pt",data,tmp_path/"bad.pt",device="cpu",allow_fixture=True)


def test_world_model_training_and_session_leakage(config,tmp_path):
    policy=Policy(len(config["actions"]))
    checkpoint=tmp_path/"policy.pt";save_model(checkpoint,policy,"policy",config)
    train=tmp_path/"train";valid=tmp_path/"valid";train.mkdir();valid.mkdir()
    fixture_episode(config,train/"a.npz",policy,checkpoint,"fixture-A")
    fixture_episode(config,valid/"b.npz",policy,checkpoint,"fixture-B")
    result=train_world(config,train,valid,tmp_path/"world.pt",epochs=1,batch_size=2,horizon=2,device="cpu",allow_fixture=True)
    assert np.isfinite(result["valid_loss"])
    world,_=load_model(tmp_path/"world.pt",config,kind="world")
    action,info=choose_action(policy,world,np.zeros((12,72,128),np.uint8),0,opponent=policy,horizon=2,candidates=2,branches=2)
    assert 0<=action<len(config["actions"]) and info["imagined_transitions"]==8
    with pytest.raises(ValueError,match="same recording"):
        train_world(config,train,train,tmp_path/"bad.pt",epochs=1,device="cpu",allow_fixture=True)
