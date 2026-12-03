"""Small, measured replay-data baselines. These are separate from on-policy PPO."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from .models import Encoder
from .replay_data import load_visual, write_json
from .storage import file_hash


class ChunkPolicy(nn.Module):
    def __init__(self, chunk_steps=4, timed=True):
        super().__init__()
        self.chunk_steps = chunk_steps
        self.timed = timed
        self.encoder = Encoder(12)
        self.actor = nn.Sequential(nn.Linear(133 if timed else 130, 128), nn.ReLU(), nn.Linear(128, chunk_steps*14))

    def forward(self, history, player, history_dt=None):
        role = nn.functional.one_hot(player.long(), 2).float()
        if history_dt is None:
            history_dt = torch.zeros((len(history),3),device=history.device)
        inputs = [self.encoder(history), role]
        if self.timed:
            inputs.append(history_dt.float())
        return self.actor(torch.cat(inputs, -1)).reshape(-1, self.chunk_steps, 14)


class ReplayWorld(nn.Module):
    """Recurrent control sequence + visual history, residual pixel prediction.

    No reward/continuation heads are trained without independently checked labels.
    Consequently this checkpoint cannot be used as a reward-scoring planner.
    """
    def __init__(self, timed=True):
        super().__init__()
        self.encoder = Encoder(12)
        self.timing = nn.Linear(3,128,bias=False) if timed else None
        self.control = nn.GRU(29, 128, batch_first=True)
        self.context = nn.Linear(256,128)
        self.decode = nn.Sequential(nn.Linear(128,32*9*16), nn.Unflatten(1,(32,9,16)),
            nn.ConvTranspose2d(32,32,4,2,1), nn.ReLU(), nn.ConvTranspose2d(32,16,4,2,1), nn.ReLU(),
            nn.ConvTranspose2d(16,3,4,2,1), nn.Tanh())

    def forward(self, history, controls, lengths, hidden=None, history_dt=None):
        pixels = history.float()/255 if history.dtype == torch.uint8 else history
        visual = self.encoder(pixels)
        if self.timing is not None and history_dt is not None:
            visual = visual + self.timing(history_dt.float())
        initial = visual if hidden is None else torch.tanh(self.context(torch.cat([visual,hidden],-1)))
        packed = nn.utils.rnn.pack_padded_sequence(controls, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, memory = self.control(packed, initial[None])
        state = memory[0]
        prediction = (pixels[:, -3:] + self.decode(state)*.25).clamp(0,1)
        return prediction, state


def history(frames, index):
    return frames[np.maximum(0, np.arange(index-3, index+1))].reshape(12,72,128)


class ReplayDataset(Dataset):
    def __init__(self, paths, *, allow_provisional=False, kind='bc', horizon=3):
        self.matches = [load_visual(p, allow_provisional=allow_provisional) for p in paths]
        self.kind, self.horizon = kind, horizon
        self.samples = []
        for match, (data, _) in enumerate(self.matches):
            for i in range(3, len(data['frames']) - (horizon if kind == 'world' else 1)):
                if kind == 'bc':
                    for player in range(2):
                        if data['action_known'][i, player].any():
                            self.samples.append((match, i, player))
                else:
                    self.samples.append((match, i, 0))
        if not self.samples:
            raise ValueError('No usable replay samples')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        match, i, player = self.samples[index]
        data, _ = self.matches[match]
        indices = np.maximum(0, np.arange(i-3, i+1))
        item = {'history': history(data['frames'], i),
                'history_dt': (np.diff(data['raw_ms'][indices])/1000).astype(np.float32)}
        if self.kind == 'bc':
            item.update(player=np.int64(player), target=data['action_chunks'][i,player],
                        known=data['action_known'][i,player])
        else:
            item.update(target=data['frames'][i+1:i+1+self.horizon],
                        controls=data['controls'][i:i+self.horizon],
                        lengths=data['control_lengths'][i:i+self.horizon])
        return item


def resolve_splits(split_path, *, smoke_data=None):
    if smoke_data is not None:
        return [Path(smoke_data)], [], {'mode':'training_smoke_only', 'held_out_evaluation':False}
    split = json.loads(Path(split_path).read_text())
    train, valid = [Path(p) for p in split['train']], [Path(p) for p in split['valid']]
    if not train or not valid:
        raise ValueError('Both match splits must be nonempty')
    identities = []
    for paths in (train, valid):
        groups = set()
        for path in paths:
            if file_hash(path) != split['hashes'][str(path)]:
                raise ValueError('Dataset changed since split creation')
            _, meta = load_visual(path, allow_provisional=True)
            groups.add(meta['replay_sha256'])
        identities.append(groups)
    if identities[0] & identities[1]:
        raise ValueError('Train/validation contain the same replay, including rerenders')
    return train, valid, {'mode':'held_out_matches', 'held_out_evaluation':True,
                          'train_matches':len(identities[0]), 'valid_matches':len(identities[1])}


def device_for(name):
    if name != 'auto':
        return torch.device(name)
    return torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')


def load_replay_model(path, device='cpu'):
    """Read our tensor-only checkpoints, including the preserved first smoke runs."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get('format') != 'brawl_replay_model_v1':
        raise ValueError('Not a replay model checkpoint')
    architecture = checkpoint.get('architecture')
    if checkpoint['kind'] == 'bc':
        if architecture not in {'timed_chunk_policy_v2', 'chunk_policy_v1', None}:
            raise ValueError('Unsupported replay policy architecture')
        timed = checkpoint['state_dict']['actor.0.weight'].shape[1] == 133
        model = ChunkPolicy(checkpoint['chunk_steps'], timed=timed)
    elif checkpoint['kind'] == 'world' and architecture in {'recurrent_visual_v1', 'timed_recurrent_visual_v2', None}:
        model = ReplayWorld(timed='timing.weight' in checkpoint['state_dict'])
    else:
        raise ValueError('Unsupported replay model architecture')
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    return model.to(device).eval(), checkpoint


def train_replay(kind, output, *, split_path=None, smoke_data=None, allow_provisional=False,
                 epochs=3, batch_size=32, device='auto', seed=0, max_updates=200, horizon=3, action_free=False,
                 balance_buttons=False):
    if kind not in {'bc','world'} or min(epochs,batch_size,max_updates,horizon) < 1:
        raise ValueError('Invalid training settings')
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    train, valid, split_info = resolve_splits(split_path, smoke_data=smoke_data)
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(min(4,torch.get_num_threads()))
    target_device = device_for(device)
    dataset = ReplayDataset(train, allow_provisional=allow_provisional, kind=kind, horizon=horizon)
    validation = ReplayDataset(valid, allow_provisional=allow_provisional, kind=kind, horizon=horizon) if valid else None
    contracts = {(m['chunk_steps'],m['chunk_ms'],tuple(m['input_flags']),tuple(m['crop_fraction_xyxy']))
                 for _,m in dataset.matches+(validation.matches if validation else [])}
    if len(contracts) != 1:
        raise ValueError('Replay observation/action contracts differ')
    chunk_steps, chunk_ms, flags, crop = contracts.pop()
    model = (ChunkPolicy(chunk_steps) if kind == 'bc' else ReplayWorld()).to(target_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    valid_loader = DataLoader(validation,batch_size=batch_size,shuffle=False,num_workers=0) if validation else None
    # Training-only class prior, used as the no-image policy baseline.
    positive = sum((d['action_chunks']*d['action_known']).sum(axis=0) for d,_ in dataset.matches)
    total = sum(d['action_known'].sum(axis=0) for d,_ in dataset.matches)
    prior = torch.from_numpy(np.clip(positive/np.maximum(total,1),.001,.999).astype(np.float32)).to(target_device)
    pos_weight = torch.from_numpy(np.clip((total-positive)/np.maximum(positive,1),1,100).astype(np.float32)).to(target_device)

    def run_batch(batch):
        batch = {k:v.to(target_device) for k,v in batch.items()}
        if kind == 'bc':
            logits = model(batch['history'],batch['player'],batch['history_dt'])
            known = batch['known'].float()
            target = batch['target'].float()
            bce = nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none')
            training_bce = nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none',
                pos_weight=pos_weight[batch['player']]) if balance_buttons else bce
            loss = (training_bce*known).sum()/known.sum().clamp_min(1)
            pred = logits > 0
            baseline = prior[batch['player']]
            return loss, {'button_bce':float((bce*known).sum().detach()/known.sum().clamp_min(1)),
                'prior_bce':float((nn.functional.binary_cross_entropy(baseline,target,reduction='none')*known).sum()/known.sum().clamp_min(1)),
                'tp':float((pred*target*known).sum()), 'fp':float((pred*(1-target)*known).sum()),
                'fn':float(((~pred)*target*known).sum()), 'known_buttons':float(known.sum())}
        pixels = batch['history'].float()/255
        hidden = None; losses=[]; errors=[]; persistence=[]
        history_dt = batch['history_dt']
        initial = pixels[:,-3:]
        for t in range(horizon):
            commands = batch['controls'][:,t].clone()
            if action_free:
                commands[:,:,:28] = 0
            predicted, hidden = model(pixels,commands,batch['lengths'][:,t],hidden,history_dt)
            target = batch['target'][:,t].float()/255
            errors.append((predicted-target).square().mean())
            persistence.append((initial-target).square().mean())
            # Moving pixels matter more than the mostly static arena.
            weight = 1+5*(target-initial).abs()
            losses.append(((predicted-target).square()*weight).mean())
            pixels = torch.cat([pixels[:,3:],predicted],1)
            history_dt = torch.cat([history_dt[:,1:],commands[:,:,28].sum(1,keepdim=True)],1)
        loss = torch.stack(losses).mean()
        metrics={'pixel_mse':float(torch.stack(errors).mean().detach()),
                 'persistence_mse':float(torch.stack(persistence).mean().detach()),
                 'last_step_mse':float(errors[-1].detach())}
        return loss,metrics

    def evaluate(loader):
        model.eval(); totals={}; count=0
        with torch.no_grad():
            for batch in loader:
                _, metrics=run_batch(batch)
                n=len(batch['history']);count+=n
                for key,value in metrics.items():
                    weight = (metrics['known_buttons'] if key in {'button_bce','prior_bce'} else
                              1 if key in {'tp','fp','fn','known_buttons'} else n)
                    totals[key]=totals.get(key,0)+value*weight
        result={k:v/(totals['known_buttons'] if k in {'button_bce','prior_bce'} else
                      1 if k in {'tp','fp','fn','known_buttons'} else count) for k,v in totals.items()}
        if kind=='bc':
            result['active_button_f1']=2*result['tp']/max(1,2*result['tp']+result['fp']+result['fn'])
        return result

    before=evaluate(valid_loader or DataLoader(dataset,batch_size=batch_size))
    started=time.perf_counter();updates=0;losses=[]
    for epoch in range(epochs):
        model.train()
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss,_=run_batch(batch)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
            losses.append(float(loss.detach()));updates+=1
            if updates>=max_updates:break
        print(json.dumps({'epoch':epoch+1,'updates':updates,'loss':losses[-1]}),flush=True)
        if updates>=max_updates:break
    elapsed=time.perf_counter()-started
    after=evaluate(valid_loader or DataLoader(dataset,batch_size=batch_size))
    evaluated_sources = sorted({m['controller_provenance'] for _,m in (validation or dataset).matches})
    # Measure synchronized batch-one inference on this machine.
    sample=next(iter(DataLoader(dataset,batch_size=1)))
    latency=[]
    with torch.no_grad():
        for i in range(25):
            if target_device.type=='mps':torch.mps.synchronize()
            if target_device.type=='cuda':torch.cuda.synchronize()
            start=time.perf_counter();run_batch(sample)
            if target_device.type=='mps':torch.mps.synchronize()
            if target_device.type=='cuda':torch.cuda.synchronize()
            if i>=5:latency.append((time.perf_counter()-start)*1000)
    result={'kind':kind,'device':str(target_device),'updates':updates,'epochs_requested':epochs,
        'train_samples':len(dataset),'valid_samples':len(validation) if validation else 0,
        'seconds':elapsed,'before':before,'after':after,**split_info,
        'evaluation_scope':('held-out bot matches' if evaluated_sources == ['bot_vs_bot'] else
                            'held-out matches; control sources recorded separately') if valid else
                           'same training match; not generalization',
        'evaluated_controller_sources':evaluated_sources,
        'alignment_status':'provisional' if any(not m['training_ready'] for _,m in dataset.matches+(validation.matches if validation else [])) else 'reviewed',
        'action_free':action_free,'horizon':horizon if kind=='world' else chunk_steps,
        'balance_buttons':balance_buttons,'prior_conditioned_on_player':True,
        'batch_one_loss_and_inference_p50_ms':float(np.median(latency)),
        'batch_one_loss_and_inference_p95_ms':float(np.quantile(latency,.95)),
        'trained_reward_or_value':False,'gameplay_win_rate_measured':False,
        'files':{str(p):file_hash(p) for p in train+valid},
        'train_files':[str(p) for p in train], 'valid_files':[str(p) for p in valid],
        'optimizer':'AdamW','learning_rate':3e-4,'batch_size':batch_size,'max_updates':max_updates,
        'torch_version':str(torch.__version__),'trainer_sha256':file_hash(Path(__file__)), 'seed':seed}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('xb') as file:
        torch.save({'format':'brawl_replay_model_v1','architecture':'timed_chunk_policy_v2' if kind=='bc' else 'timed_recurrent_visual_v2',
            'kind':kind,'chunk_steps':chunk_steps,'chunk_ms':chunk_ms,
            'input_flags':list(flags),'crop_fraction_xyxy':list(crop),
            'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'metrics':result},file)
    write_json(output.with_suffix('.json'),result)
    return result
