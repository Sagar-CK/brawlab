"""Causality, symmetry, label alignment, and training/live parity for the entity policy."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from brawl_lab import state_v5 as v5, state_v6 as v6, v6_data as data, v6_assets
from brawl_lab.state_fields import COLUMNS, EXTRA_COLUMNS, V3_COLUMNS
from brawl_lab.state_play import PlayerV5, REQUEST_COLUMNS, load_model


torch.set_num_threads(1)


@pytest.fixture
def fixture(tmp_path):
    vocab = dict(legends=["a", "b"], stages=["stage"])
    assets = dict(format=1, build=v6.BUILD, weapons=["unknown", "unarmed", "gadget", "sword", "hammer"],
                  legends={"a": ["sword", "hammer"], "b": ["hammer", "sword"]},
                  stages={"stage": dict(camera=[0, 0, 1000, 1000], collisions=[dict(type="HardCollision", x1=0,
                          y1=800, x2=1000, y2=800, normal=[0, -1]), dict(type="SoftCollision", x1=0, y1=500,
                          x2=100, y2=500, normal=[0, -1], plat_id=2)])})
    assets["sha256"] = v6_assets.digest(assets)
    n = 24
    rng = np.random.default_rng(42)
    state = np.zeros((n, 2, 9)); state[..., :4] = rng.normal(0, 50, (n, 2, 4)); state[..., 8] = 3
    state[..., 6] = np.arange(n)[:, None] % 1024
    fields = {**COLUMNS, **EXTRA_COLUMNS, **V3_COLUMNS}
    raw = np.zeros((n, 2, len(fields)))
    for name, value in [("held_kind", 1), ("held_slot", 1)]:raw[..., list(fields).index(name)] = value
    items = np.zeros((n, 8, 19)); items[:, 0, :7] = [1, 3, 1, 200, 350, 3, 4]; items[:, 0, 7] = 1
    powers = np.zeros((n, 2, 4, 9)); powers[:, :, 0, :5] = [1, 45, 1, 200, 300]
    platforms = np.zeros((n, 10, 5)); platforms[:, 0] = [1, 2, 150, 200, 1]
    spawner = np.zeros((n, 12)); spawner[:, 4] = 6750; spawner[:, -1] = 480000 - np.arange(n) * 16
    report = dict(build="collector/" + v6.BUILD, stage="stage", entities={"1": "a", "2": "b"},
                  difficulty={"1": 8, "2": 6}, level_rects={"_-A5B": [0, 0, 1000, 1000]})
    z = dict(t_ms=np.arange(n)*16, state=state, fields=v5.FIELDS, raw=raw, raw_fields=list(fields.values()),
             items=items, item_fields=v5.ITEM_FIELDS, powers=powers, power_fields=v5.POWER_FIELDS,
             platforms=platforms, platform_fields=v5.PLATFORM_FIELDS, spawner=spawner, spawner_fields=v5.SPAWNER_FIELDS,
             item_count=np.ones(n), power_count=np.ones((n,2)), report=json.dumps(report))
    for key in ("state", "raw", "items", "powers", "platforms", "spawner"):
        z[key] = z[key].astype(np.float32)  # collector-3 storage boundary
    path = tmp_path / "match.npz"; np.savez(path, **z)
    rec = v6.record_from_npz(path, vocab, assets)
    return vocab, assets, z, rec, path


def policy(fixture, variant="entity"):
    vocab, assets, *_ = fixture
    return v6.Policy(vocab, assets, width=32, layers=3, heads=2, history=7, chunk=4,
                     entity_width=16, entity_heads=2, entity_layers=2, variant=variant).eval()


@pytest.mark.parametrize("ablation", ["loose-weapons", "opponent-buttons"])
@pytest.mark.parametrize("view", [0, 1])
def test_entity_ablation_matches_hand_masked_baseline(fixture, ablation, view, tmp_path):
    from brawl_lab.state_play_cpu import load_cpu_policy

    vocab, assets, _, rec, _ = fixture
    baseline = policy(fixture)
    torch.manual_seed(101)
    masked = v6.Policy(vocab, assets, **baseline.config(), input_ablation=ablation).eval()
    baseline.load_state_dict({k: masked.state_dict()[k] for k in baseline.state_dict()})
    batch = v6.batch_tensors([v6.chunk_of(rec, 0, 8, view)])
    batch["mask"][..., 0] = 2 + view
    batch["mask"][..., 1] = 127 - view
    batch["itc"][..., :3] = torch.tensor(
        [[1, 1, 4], [1, 103, 0], [1, 1, 2], [1, 103, 1], [1, 103, 6], [1, 2, 0], [1, 4, 1], [0, 0, 0]])
    batch["itf"][..., 0] = torch.arange(8)
    expected = {k: v.clone() for k, v in batch.items()}
    if ablation == "opponent-buttons":
        expected["mask"][..., 1] = 0
    else:
        expected["itc"][..., :3, :] = 0
        expected["itf"][..., :3, :] = 0
    with torch.inference_mode():
        assert torch.equal(masked(batch), baseline(expected))
        assert not torch.equal(masked(batch), baseline(batch))
    path = tmp_path / "ablation.pt"
    torch.save(dict(format="v6", model=masked.state_dict(), config=masked.config(), vocab=vocab, assets=assets), path)
    deployed = load_cpu_policy(path, 1)[0]
    old_cache, new_cache = baseline.new_cache(), deployed.new_cache()
    for t in range(8):
        def tick(data):
            return {k: (v if k == "static" else v[:, t:t+1]) for k, v in data.items()}
        with torch.inference_mode():
            assert torch.equal(deployed.step(tick(batch), new_cache), baseline.step(tick(expected), old_cache))


@pytest.mark.parametrize("variant", ["entity", "pooled"])
@pytest.mark.parametrize("view", [0, 1])
def test_cache_and_causality(fixture, variant, view):
    model, rec = policy(fixture, variant), fixture[3]
    b = v6.batch_tensors([v6.chunk_of(rec, 0, 24, view)])
    with torch.no_grad():
        full = model(b)
        cache = model.new_cache()
        steps = torch.stack([model.step(v6.batch_tensors([v6.chunk_of(rec, i, 1, view)]), cache) for i in range(24)], 1)
        torch.testing.assert_close(steps, full, atol=3e-6, rtol=1e-5)
        changed = {k: v.clone() for k, v in b.items()}
        changed["ff"][:, :17, :, 1:3] += 10
        # 24 - 7 = 17: the last output cannot depend on any earlier tick.
        torch.testing.assert_close(model(changed)[:, -1], full[:, -1], atol=3e-6, rtol=1e-5)
        changed = {k: v.clone() for k, v in b.items()}
        changed["ff"][:, 10:, :, 1:3] += 10
        torch.testing.assert_close(model(changed)[:, :10], full[:, :10], atol=3e-6, rtol=1e-5)
        tail = {k: v[:, -7:] if k in v6.PER_TICK else v for k, v in b.items()}
        torch.testing.assert_close(model(tail)[:, -1], full[:, -1], atol=3e-6, rtol=1e-5)


@pytest.mark.parametrize("variant", ["entity", "pooled"])
def test_object_order_and_absent_slots(fixture, variant):
    model = policy(fixture, variant)
    b = v6.batch_tensors([v6.chunk_of(fixture[3], 0, 3, 0)])
    with torch.no_grad():
        want = model(b)
        for keys, axis in [(["itf", "itc"], 2), (["pwf", "pwc", "pwid"], 3), (["plf", "plc"], 2)]:
            b = {k: v.flip(axis) if k in keys else v for k, v in b.items()}
        torch.testing.assert_close(model(b), want, atol=3e-6, rtol=1e-5)
        b["itf"] += (b["itc"][..., :1] == 0) * 1000
        b["pwf"] += (b["pwc"][..., :1] == 0) * 1000
        torch.testing.assert_close(model(b), want, atol=3e-6, rtol=1e-5)


def test_targets_teacher_gaps_and_burn(fixture):
    rec = fixture[3]
    rec["expert"] = rec["mask"].copy() + 100
    rec["expert"][4, 0] = -1
    c = data.make_chunk(rec, 2, 12, 0)
    inputs, y, valid, _, _ = data.split(data.stack([c]), 8, 4, 3, "cpu")
    assert y[0, 0, 0] == 103 and y[0, 0, 3] == 106
    assert not valid[:, :3].any()
    assert not valid[0, 1, 0]  # missing teacher label at raw tick 4
    assert inputs["mask"][0, 0, 0] == 2  # observed action stays in inputs
    c = data.make_chunk(rec, 0, 12, 0)
    _, _, valid, _, _ = data.split(data.stack([c]), 8, 4, 3, "cpu")
    assert valid[0, 0, :3].all() and not valid[0, 0, 3] and not valid[0, 3, 0]


def test_deterministic_indexed_batches_resume(fixture):
    vocab, assets, _, _, path = fixture
    e = dict(name=path.name, path=str(path), ticks=24, offset=0, size=path.stat().st_size)
    a = data.Batches([e], vocab, assets, 8, 4, 4, 10, seed=7)
    b = data.Batches([e], vocab, assets, 8, 4, 4, 10, seed=7, start=5)
    for k, v in a[5].items():
        torch.testing.assert_close(v, b[0][k])
    assert a.selection(5) == b.selection(5)


@pytest.mark.parametrize("view", [0, 1])
def test_live_and_recorded_inputs(fixture, view):
    vocab, assets, z, rec, _ = fixture
    from brawl_lab.state_fields import extract
    status = extract(z)
    rec["levels"][view] = 8
    model = policy(fixture)
    captured = []
    def capture(batch, cache):
        captured.append(batch)
        return torch.zeros(1, 4, 1024)
    model.step = capture
    player = PlayerV5(model, vocab, 8, "argmax", 1., np.random.default_rng(0))
    for t in range(8):
        state = z["state"][t]
        world = {k: z[k][t].copy() for k in ("items", "powers", "platforms", "spawner", "item_count", "power_count")}
        # Reconstruct the arena's absolute world clock.
        world["spawner"][4] += 100000
        entities = [[i+1, True, *state[i, :6], int(state[i, 6]), 8 if i == 0 else 6] for i in range(2)]
        request = dict(version=4, entities=entities, index=view, t=t*16, world=world, legends=["a", "b"], stage="stage",
                       column_names=REQUEST_COLUMNS[4], columns=[[status[n][t,i] for n in REQUEST_COLUMNS[4]] for i in range(2)])
        player.step(request)
        expected = v6.batch_tensors([v6.chunk_of(rec, t, 1, view)])
        for key in expected:
            torch.testing.assert_close(captured[-1][key], expected[key])


@pytest.mark.parametrize("view", [0, 1])
@pytest.mark.parametrize("variant", ["entity", "pooled"])
def test_default_live_matches_float32_training_at_rounding_boundaries(fixture, view, variant, tmp_path):
    """Exercise actual float32 collector storage against float64 bridge requests."""
    from brawl_lab.state_fields import extract
    vocab, assets, source, _, _ = fixture
    z = {k: np.array(v, copy=True) for k, v in source.items()}
    fields = {**COLUMNS, **EXTRA_COLUMNS, **V3_COLUMNS}
    z["raw"] = z["raw"].astype(np.float64)
    z["raw"][..., list(fields).index("stun_amount")] = 62.817384096794996
    for name, col in [("items", v5.ITEM_FIELDS.index("x")), ("powers", v5.POWER_FIELDS.index("x")),
                      ("platforms", v5.PLATFORM_FIELDS.index("x"))]:
        z[name] = z[name].astype(np.float64)
        z[name][..., col] = 628.17384096794996
    packed = dict(z)
    for key in ("state", "raw", "items", "powers", "platforms", "spawner"):
        packed[key] = z[key].astype(np.float32)
    report = json.loads(str(packed["report"]))
    report["difficulty"] = {"1": 8 if view == 0 else 6, "2": 8 if view == 1 else 6}
    packed["report"] = json.dumps(report)
    path = tmp_path / "collector-float32.npz"
    np.savez(path, **packed)
    training = v6.record_from_npz(path, vocab, assets)
    torch.manual_seed(17)
    model = policy(fixture, variant)
    reference = copy.deepcopy(model)
    ref_cache = reference.new_cache()
    actual_step, captured, live_logits = model.step, [], []
    def capture(batch, cache):
        captured.append(batch)
        result = actual_step(batch, cache)
        live_logits.append(result.clone())
        return result
    model.step = capture
    player = PlayerV5(model, vocab, 8, "sample", 1., np.random.default_rng(91))
    expected_rng = np.random.default_rng(91)
    status = extract(z)
    for t in range(8):
        world = {k: z[k][t].astype(np.float64).copy() for k in ("items", "powers", "platforms", "spawner", "item_count", "power_count")}
        world["spawner"][4] += 100000
        entities = [[i+1, True, *z["state"][t, i, :6], int(z["state"][t, i, 6]), 8 if i == view else 6] for i in range(2)]
        action = player.step(dict(version=4, entities=entities, index=view, t=t*16, world=world,
                                 legends=["a", "b"], stage="stage", column_names=REQUEST_COLUMNS[4],
                                 columns=[[status[n][t, i] for n in REQUEST_COLUMNS[4]] for i in range(2)]))
        batch = v6.batch_tensors([v6.chunk_of(training, t, 1, view)])
        for key in batch:
            torch.testing.assert_close(captured[-1][key], batch[key], atol=0, rtol=0)
        with torch.inference_mode():
            logits = reference.step(batch, ref_cache)
        torch.testing.assert_close(live_logits[-1], logits, atol=0, rtol=0)
        logp = logits[0, 0].double().numpy()
        probs = np.exp(logp-logp.max()); probs /= probs.sum()
        assert action == expected_rng.choice(len(probs), p=probs)
    dest = tmp_path / "live.policy.npz"
    player.save(dest, {"input_precision": "caller-cannot-override"})
    with np.load(dest) as saved:
        assert json.loads(str(saved["meta"]))["input_precision"] == v6.INPUT_PRECISION


def _live_precision_record(header, raw, packed, vocab, assets, *, input_precision=v6.LEGACY_LIVE_PRECISION):
    from brawl_lab.collector_dataset import world_arrays

    report, order, names, stage = v6.validate_record(packed, vocab, assets)
    start = header["result"]["match_start"]
    if np.any(raw["t"] < start):
        raw = raw[raw["t"] >= start]
    ticks = raw["t"].astype(np.int64) - start
    if not np.array_equal(ticks, packed["t_ms"]):
        raise ValueError("raw/converted tick mismatch")
    entities = header["entity_ids"]
    fields = {**COLUMNS, **EXTRA_COLUMNS, **V3_COLUMNS}
    status = {name: np.stack([raw[f"e{entity}_{col}"].astype(np.float64)
                              for entity in entities], axis=1) for name, col in fields.items()}
    world = world_arrays(header, raw, start, dtype=np.float64)
    rec = v6.build(ticks, packed["state"], status, world["items"], world["powers"],
                   world["platforms"], world["spawner"], entities, input_precision=input_precision)
    rec["legends"] = np.array([vocab["legends"].index(n) + 1 for n in names], np.int16)
    rec["stage"] = np.int16(vocab["stages"].index(stage) + 1)
    rec["levels"] = np.array([int((report.get("difficulty") or {}).get(k) or 0) for k in order], np.int16)
    return rec


@pytest.mark.parametrize("view", [0, 1])
def test_raw_live_parity_at_float16_rounding_boundary(fixture, view, tmp_path):
    from brawl_lab.collector_dataset import TIME_FIELDS, world_arrays
    from brawl_lab.state_fields import extract

    vocab, assets, z, _, _ = fixture
    fields = {**COLUMNS, **EXTRA_COLUMNS, **V3_COLUMNS}
    z["raw"] = z["raw"].astype(np.float64)
    z["items"] = z["items"].astype(np.float64)
    z["raw"][..., list(fields).index("stun_amount")] = 62.817384096794996
    z["items"][:, 0, v5.ITEM_FIELDS.index("x")] = 628.17384096794996
    start = 100000
    layout = dict(K_ITEMS=8, K_POW=4, K_PLAT=10, ITEM_FIELDS=v5.ITEM_FIELDS[1:],
                  POW_FIELDS=v5.POWER_FIELDS[1:], PLAT_FIELDS=v5.PLATFORM_FIELDS[1:],
                  SPAWN_FIELDS=v5.SPAWNER_FIELDS)
    header = dict(entity_ids=[1, 2], result=dict(match_start=start), layout=dict(WORLD=layout))
    columns = {"t": z["t_ms"] + start, "w_n_items": z["item_count"], "w_n_platforms": np.ones(24)}
    for j, entity in enumerate(header["entity_ids"]):
        columns[f"e{entity}_n_powers"] = z["power_count"][:, j]
        for i, col in enumerate(fields.values()):
            columns[f"e{entity}_{col}"] = z["raw"][:, j, i]

    def block(prefix, names, values):
        for k, name in enumerate(names):
            value = values[:, k]
            columns[prefix + name] = np.where(value > 0, value + start, value) if name in TIME_FIELDS else value

    for k in range(8): block(f"it{k}_", v5.ITEM_FIELDS, z["items"][:, k])
    for j, entity in enumerate(header["entity_ids"]):
        for k in range(4): block(f"e{entity}_pw{k}_", v5.POWER_FIELDS, z["powers"][:, j, k])
    for k in range(10): block(f"pl{k}_", v5.PLATFORM_FIELDS, z["platforms"][:, k])
    block("sp_", v5.SPAWNER_FIELDS, z["spawner"])
    raw = np.zeros(24, dtype=[(name, np.float64) for name in columns])
    for name, value in columns.items(): raw[name] = value
    packed = {k: np.asarray(v) for k, v in z.items()}
    for k in ("state", "raw", "items", "powers", "platforms", "spawner"):
        packed[k] = packed[k].astype(np.float32)
    packed["report"] = np.asarray(json.dumps({**json.loads(str(packed["report"])),
                                             "difficulty": {"1": 8 if view == 0 else 6, "2": 8 if view == 1 else 6}}))
    path = tmp_path / "rounded.npz"; np.savez(path, **packed)
    training = v6.record_from_npz(path, vocab, assets)
    reconstructed = _live_precision_record(header, raw, packed, vocab, assets)
    assert training["ff"][0, view, 8] != reconstructed["ff"][0, view, 8]
    assert training["itf"][0, 0, 0] != reconstructed["itf"][0, 0, 0]
    assert world_arrays(header, raw, start)["items"].dtype == np.float32

    model = policy(fixture)
    captured = []
    def capture(batch, cache):
        captured.append(batch)
        return torch.zeros(1, 4, 1024)
    model.step = capture
    player = PlayerV5(model, vocab, 8, "argmax", 1., np.random.default_rng(0),
                      input_precision=v6.LEGACY_LIVE_PRECISION)
    status = extract(z)
    world = {k: z[k][0].astype(np.float64).copy() for k in ("items", "powers", "platforms", "spawner", "item_count", "power_count")}
    world["spawner"][4] += start
    entities = [[i + 1, True, *z["state"][0, i, :6], int(z["state"][0, i, 6]), 8 if i == view else 6]
                for i in range(2)]
    player.step(dict(version=4, entities=entities, index=view, t=0, world=world, legends=["a", "b"], stage="stage",
                     column_names=REQUEST_COLUMNS[4], columns=[[status[n][0, i] for n in REQUEST_COLUMNS[4]] for i in range(2)]))
    expected = v6.batch_tensors([v6.chunk_of(reconstructed, 0, 1, view)])
    for key in expected:
        torch.testing.assert_close(captured[-1][key], expected[key], atol=0, rtol=0)
    dest = tmp_path / "legacy.policy.npz"
    player.save(dest, {})
    with np.load(dest) as saved:
        assert json.loads(str(saved["meta"]))["input_precision"] == v6.LEGACY_LIVE_PRECISION
    raw["t"][0] += 16
    with pytest.raises(ValueError, match="tick mismatch"):
        _live_precision_record(header, raw, packed, vocab, assets)


def test_data_validation_and_checkpoint(fixture, tmp_path):
    vocab, assets, z, rec, path = fixture
    model = policy(fixture)
    ckpt = dict(format="v6", model=model.state_dict(), config=model.config(), vocab=vocab, assets=assets)
    dest = tmp_path / "model.pt"; torch.save(ckpt, dest)
    restored, _, history, _, _, version, _ = load_model(dest, 1)
    assert version == "v6" and history == 7
    assert restored.input_precision == v6.INPUT_PRECISION  # untagged training checkpoints
    b = v6.batch_tensors([v6.chunk_of(rec, 0, 5, 0)])
    torch.testing.assert_close(restored(b), model(b))
    for precision in v6.INPUT_PRECISIONS:
        tagged = v6.load_checkpoint({**ckpt, "input_precision": precision})
        assert tagged.input_precision == precision
        torch.testing.assert_close(tagged(b), model(b), atol=0, rtol=0)
    with pytest.raises(ValueError, match="unsupported v6 input precision"):
        v6.load_checkpoint({**ckpt, "input_precision": "unknown-version"})
    with pytest.raises(ValueError, match="unsupported v6 input precision"):
        PlayerV5(model, vocab, 8, "argmax", 1., np.random.default_rng(0), input_precision="unknown-version")
    z["power_count"][0,0] = 5; np.savez(path, **z)
    with pytest.raises(ValueError, match="overflow"):
        v6.record_from_npz(path, vocab, assets)


def test_history_schedule():
    assert v6.windows_for(32, 8) == (5,5,5,5,5,5,5,4)
    for h in [1,16,32,128]:
        assert 1 + sum(w-1 for w in v6.windows_for(h,8)) == h


def test_first_four_powers_only_for_evaluation(fixture):
    vocab, assets, z, _, path = fixture
    z["power_count"][1] = [5, 6]
    np.savez(path, **z)
    with pytest.raises(ValueError, match="only to evaluation"):
        v6.record_from_npz(path, vocab, assets, first_four_powers=True)
    z["report"] = json.dumps(dict(json.loads(z["report"]), diagnostic_only=True))
    np.savez(path, **z)
    with pytest.raises(ValueError, match="power recorder overflow"):
        v6.record_from_npz(path, vocab, assets)
    projected = v6.record_from_npz(path, vocab, assets, first_four_powers=True)
    for field in v6.PER_TICK:
        assert np.array_equal(projected[field], fixture[3][field], equal_nan=True)
    z["item_count"][1] = 9
    np.savez(path, **z)
    with pytest.raises(ValueError, match="item recorder overflow"):
        v6.record_from_npz(path, vocab, assets, first_four_powers=True)


@pytest.mark.parametrize("pause_flags,paused_step", [
    (["--max-seconds", ".000001"], 1),
    (["--stop-after-step", "2"], 2),
])
@pytest.mark.parametrize("tracking_mode", ["disabled", "native", "added_on_resume"])
def test_training_resume_and_microbatch_equivalence(fixture, tmp_path, pause_flags, paused_step, tracking_mode, monkeypatch):
    from brawl_lab.train_v6 import main
    import sys
    import types
    tracker_runs = []
    class FakeRun:
        def __init__(self, **kwargs):
            torch.rand(1)  # SDK initialization must not perturb training RNG.
            self.id = kwargs['id'] or 'native-' + kwargs['name']
            self.url, self.resumed = 'https://example.invalid/' + self.id, bool(kwargs['id'])
            self.summary, self.logs = {}, []
            tracker_runs.append(self)
        def define_metric(self, *args, **kwargs):pass
        def log(self, metrics, **kwargs):self.logs.append((metrics, kwargs))
        def finish(self):pass
    monkeypatch.setitem(sys.modules, 'wandb', types.SimpleNamespace(init=FakeRun,Settings=lambda **kw:kw))
    tracking_flags = ['--wandb-project','test-native'] if tracking_mode != 'disabled' else []
    vocab, assets, z, _, source = fixture
    train = tmp_path / 'train.npz'; val = tmp_path / 'val.npz'
    np.savez(train, **z); np.savez(val, **z)
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'matches':[dict(file=str(p),ticks=24,split=s) for p,s in [(train,'train'),(val,'val')]]}))
    vp, ap = tmp_path/'vocab.json', tmp_path/'assets.json'
    vp.write_text(json.dumps(vocab)); ap.write_text(json.dumps(assets))
    common = ['--train-manifest', str(manifest), '--vocab', str(vp), '--assets', str(ap),
              '--width','16','--layers','2','--heads','2','--entity-width','8','--entity-heads','2',
              '--history','4','--seq','8','--batch-size','4','--steps','5','--warmup','3','--pool','2',
              '--workers','0','--val-matches','1','--val-per-match','1','--eval-every','3',
              '--save-every','3','--log-every','1','--device','cpu']
    if tracking_mode == 'native':
        common += tracking_flags
    main(common + ['--out',str(tmp_path/'full'),'--micro-batch','2'])
    main(common + ['--out',str(tmp_path/'resumed'),'--micro-batch','2',*pause_flags])
    paused = torch.load(tmp_path/'resumed'/'last.pt',weights_only=False)
    assert paused['step'] == paused_step
    assert paused['args']['steps'] == 5 and paused['args']['warmup'] == 3
    assert not json.loads((tmp_path/'resumed'/'metrics.json').read_text())['complete']
    assert not (tmp_path/'resumed'/'policy.pt').exists()
    for change in [['--steps','6'], ['--warmup','4']]:
        with pytest.raises(ValueError, match='configuration/data changed'):
            main(common + ['--out',str(tmp_path/'resumed'),'--micro-batch','2','--resume',*change])
    with pytest.raises(ValueError, match='already reached stop-after-step'):
        main(common + ['--out',str(tmp_path/'resumed'),'--micro-batch','2','--resume',
                       '--stop-after-step',str(paused_step)])
    main(common + ['--out',str(tmp_path/'resumed'),'--micro-batch','2','--resume',*tracking_flags])
    main(common + ['--out',str(tmp_path/'micro'),'--micro-batch','4'])
    ckpts = [torch.load(tmp_path/n/'last.pt',weights_only=False) for n in ['full','resumed','micro']]
    deployed, _, _, _, _, version, _ = load_model(tmp_path/'full'/'policy.pt', 1)
    assert version == 'v6'
    for k,v in ckpts[0]['model'].items():
        torch.testing.assert_close(v,ckpts[1]['model'][k],atol=0,rtol=0)
        # Reduction order changes tiny near-zero gradients under Adam's epsilon.
        torch.testing.assert_close(v,ckpts[2]['model'][k],atol=1e-5,rtol=1e-4)
    assert len({c['targets_seen'] for c in ckpts}) == 1
    assert ckpts[0]['sched'] == ckpts[1]['sched']
    assert ckpts[0]['optim']['param_groups'] == ckpts[1]['optim']['param_groups']
    for param, state in ckpts[0]['optim']['state'].items():
        for key, value in state.items():
            torch.testing.assert_close(value,ckpts[1]['optim']['state'][param][key],atol=0,rtol=0)
    torch.testing.assert_close(ckpts[0]['rng'],ckpts[1]['rng'],atol=0,rtol=0)
    logs = [[json.loads(line) for line in (tmp_path/n/'train.jsonl').read_text().splitlines()]
            for n in ['full','resumed']]
    assert [r['lr'] for r in logs[0]] == [r['lr'] for r in logs[1]]
    assert paused['sched']['_last_lr'][0] == logs[0][paused_step-1]['lr']
    if tracking_mode != 'disabled':
        resumed_run = next(r for r in reversed(tracker_runs) if r.id == 'native-resumed')
        assert ckpts[1]['wandb_id'] == resumed_run.id
        assert any('val/loss' in metrics for metrics, _ in resumed_run.logs)
        if tracking_mode == 'added_on_resume':
            assert [kw['step'] for _,kw in resumed_run.logs][:paused_step] == list(range(1,paused_step+1))


def test_inventory_audit_and_reserved_seeds(fixture):
    from brawl_lab.audit_v6 import audit
    vocab, assets, z, rec, path = fixture
    report=json.loads(str(z['report']));report['seed']=123
    z['report']=json.dumps(report);np.savez(path,**z)
    entry=dict(name=path.name,path=str(path),ticks=24,offset=0,size=path.stat().st_size)
    result=audit({'train':[entry]},vocab,assets,workers=1)
    assert result['ok'] and result['used_game_seeds']==[123]
    result=audit({'train':[entry],'val':[entry]},vocab,assets,workers=1)
    assert not result['ok'] and result['counts']['cross_split_duplicates']==1
    dataset=data.Batches([entry],vocab,assets,8,4,4,2,excluded_seeds={123})
    with pytest.raises(ValueError,match='reserved'):
        dataset[0]


def test_v5_defaults_preserved(fixture):
    vocab, _, _, _, path=fixture
    old=v5.record_from_npz(path,vocab)
    new=fixture[3]
    assert old['itf'].shape[1]==6 and old['plf'].shape[1]==6
    assert new['itf'].shape[1]==8 and new['plf'].shape[1]==10
    for k in ['ff','fc','mask','pwf','pwc','pwid','wf','wc']:
        np.testing.assert_array_equal(old[k],new[k])


def test_frozen_expert_perspectives_and_content_checks(fixture):
    import hashlib
    vocab, assets, z, rec, path = fixture
    report = json.loads(z['report']); report['seed'] = 17
    z['report'] = json.dumps(report); np.savez(path, **z)
    entry = dict(name=path.name, path=str(path), offset=0, size=path.stat().st_size, ticks=24)
    spec = dict(name=path.name, split='train', ticks=24, size=entry['size'], seed=17,
                views=[0], sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    entries = data.apply_contract([entry], {'matches':[spec]}, 'train')
    batches = data.Batches(entries, vocab, assets, 8, 4, 8, 20, pool=2)
    assert {view for step in range(20) for _,_,_,view in batches.selection(step)} == {0}
    assert len(data.validation(entries,vocab,assets,8,4,matches=1,per_match=2)) == 2
    batches[0]
    changed = [{**entries[0], 'views':[1]}]
    with pytest.raises(ValueError, match='expert perspective'):
        data.Batches(changed,vocab,assets,8,4,1,1,pool=1)[0]
    with pytest.raises(ValueError, match='missing'):
        data.apply_contract([], {'matches':[spec]}, 'train')
    assert data.fingerprint(changed) != data.fingerprint(entries)
    raw = path.read_bytes()
    path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
    with pytest.raises(ValueError, match='bytes changed'):
        data.Batches(entries,vocab,assets,8,4,1,1,pool=1)[0]


def test_allocation_endpoints_include_startup_and_preserve_both_policies(fixture, tmp_path):
    from brawl_lab.allocation_endpoints import AllocationEndpoints
    from brawl_lab.train_v6 import main
    vocab, assets, z, _, _ = fixture
    entries = []
    for split in ("train", "val"):
        path = tmp_path / f"{split}.npz"
        np.savez(path, **z)
        entries.append(dict(file=str(path), ticks=24, split=split))
    for name, data in [("data", {"matches": entries}), ("vocab", vocab), ("assets", assets)]:
        (tmp_path/f"{name}.json").write_text(json.dumps(data))
    now = 10.
    def clock():
        nonlocal now
        now += 1.
        return now
    endpoints = AllocationEndpoints(0., (30, 70), 10, clock)
    run = tmp_path/"run"
    main(["--train-manifest", str(tmp_path/"data.json"), "--vocab", str(tmp_path/"vocab.json"),
          "--assets", str(tmp_path/"assets.json"), "--out", str(run), "--device", "cpu",
          "--variant", "pooled", "--width", "16", "--entity-width", "8", "--heads", "2",
          "--layers", "2", "--seq", "8", "--history", "4", "--steps", "100", "--batch-size", "4",
          "--micro-batch", "2", "--workers", "0", "--val-matches", "1"], allocation=endpoints)
    records = json.loads((run/"allocation-endpoints.json").read_text())
    assert [r["endpoint_seconds"] for r in records] == [30, 70]
    assert records[0]["step"] < records[1]["step"] and records[0]["targets_seen"] < records[1]["targets_seen"]
    for r in records:
        model, *_ = load_model(run/r["checkpoint"], 1)
        assert model.config()["width"] == 16
        assert r["endpoint_seconds"] - 10 <= r["update_seconds"] <= r["saved_seconds"] < r["endpoint_seconds"]
    assert json.loads((run/"metrics.json").read_text())["complete"]
    with pytest.raises(TimeoutError):
        AllocationEndpoints(0., (10,), 2, lambda: 12.).due()


@pytest.mark.parametrize("variant", ["pooled", "entity"])
def test_cpu_bridge_exact_at_cache_wrap_and_new_match(fixture, variant, tmp_path):
    from brawl_lab.state_play_cpu import load_cpu_policy

    original = policy(fixture, variant)
    vocab, assets, _, rec, _ = fixture
    path = tmp_path / "checkpoint.pt"
    torch.save(dict(format="v6", model=original.state_dict(), config=original.config(),
                    vocab=vocab, assets=assets), path)
    optimized = load_cpu_policy(path, 1)[0]
    for view, length in ((1, 260), (0, 12)):
        left = original.new_cache()
        right = optimized.new_cache()
        for i in range(length):
            batch = v6.batch_tensors([v6.chunk_of(rec, i % len(rec["ff"]), 1, view)])
            with torch.inference_mode():
                expected, observed = original.step(batch, left), optimized.step(batch, right)
            assert torch.equal(expected, observed)
        for (k1, v1), (k2, v2) in zip(left["kv"], right["kv"]):
            assert torch.equal(k1, k2) and torch.equal(v1, v2)


def test_cpu_bridge_accepts_completed_request_after_partial_write():
    import struct
    from brawl_lab.state_play_cpu import fresh_requests
    from brawl_lab.state_play import HEAD, MAGIC, parse

    read = fresh_requests(parse)
    for seq in (7, 8):
        header = HEAD.pack(MAGIC, seq, 1, 1, 100.0, 16, 0, 0)
        assert read(header) is None
        assert read(header + struct.pack("<i", seq - 1)) is None
        complete = header + struct.pack("<i", seq)
        assert read(complete) == parse(complete)
        assert read(complete) is None


def test_pooled_cpu_bridge_sees_in_place_object_changes(fixture, tmp_path):
    from brawl_lab.state_play_cpu import load_cpu_policy

    original = policy(fixture, "pooled")
    vocab, assets, _, record, _ = fixture
    path = tmp_path / "checkpoint.pt"
    torch.save(dict(format="v6", model=original.state_dict(), config=original.config(),
                    vocab=vocab, assets=assets), path)
    optimized = load_cpu_policy(path, 1)[0]
    batch = v6.batch_tensors([v6.chunk_of(record, 0, 1, 0)])
    caches = [original.new_cache(), optimized.new_cache()]
    with torch.inference_mode():
        for field in (None, "itf", "pwf", "plf", "itc", "pwc", "plc"):
            if field:
                batch[field].reshape(-1)[0] += 1
            assert torch.equal(original.step(batch, caches[0]), optimized.step(batch, caches[1]))
