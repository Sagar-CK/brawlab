"""Offline visual review of held-out predictions. No game access or reward claims."""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw
import torch

from .replay_data import load_visual, write_json
from .replay_train import history, load_replay_model
from .storage import file_hash


def review_predictions(data_path, model_path, action_free_path, output, *, allow_provisional=False, horizon=3):
    if type(horizon) is not int or not 1 <= horizon <= 30:
        raise ValueError('Review horizon must be 1 through 30')
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    data,meta=load_visual(data_path,allow_provisional=allow_provisional)
    models=[]
    for path,expected_action_free in [(model_path,False),(action_free_path,True)]:
        model,checkpoint=load_replay_model(path)
        if checkpoint['kind']!='world' or checkpoint['metrics']['action_free']!=expected_action_free:
            raise ValueError('Need one conditioned and one independently trained action-free world model')
        if (tuple(checkpoint['input_flags'])!=tuple(meta['input_flags']) or
            checkpoint['crop_fraction_xyxy']!=meta['crop_fraction_xyxy']):
            raise ValueError('Model observation/action contract differs from dataset')
        if str(Path(data_path).resolve()) not in checkpoint['metrics'].get('valid_files',[]):
            raise ValueError('Visual review requires a recorded held-out dataset')
        if checkpoint['metrics']['files'][str(Path(data_path).resolve())]!=file_hash(data_path):
            raise ValueError('Held-out dataset has changed')
        models.append(model)
    count=len(data['frames'])-horizon
    if count<15:raise ValueError('Insufficient frames for review')
    # Three disjoint time ranges, most visual change within each. This diagnostic
    # selection is disclosed and is separate from whole-match aggregate metrics.
    motion=np.mean(np.abs(data['frames'][horizon:].astype(np.float32)-data['frames'][:-horizon]),axis=(1,2,3))
    indices=[int(part[np.argmax(motion[part])]) for part in np.array_split(np.arange(3,count),3)]
    output.mkdir(parents=True)
    canvas=Image.new('RGB',(824,80+len(indices)*145),'#f8fafc');draw=ImageDraw.Draw(canvas)
    draw.text((12,8),'Held-out bot match: three high-motion examples (3 predicted steps)',fill='#111827')
    labels=['Last real frame','Actual future','Repeat last frame','With controls','Without controls']
    for col,label in enumerate(labels):draw.text((8+col*164,34),label,fill='#111827')
    records=[]
    torch.set_num_threads(min(4,torch.get_num_threads()))
    with torch.no_grad():
        for row,i in enumerate(indices):
            initial=torch.from_numpy(history(data['frames'],i))[None].float()/255
            first=data['frames'][i];target=data['frames'][i+horizon]
            predictions=[]
            for model,action_free in zip(models,[False,True]):
                pixels=initial.clone();hidden=None
                dt=torch.from_numpy((np.diff(data['raw_ms'][i-3:i+1])/1000).astype(np.float32))[None]
                for step in range(horizon):
                    controls=torch.from_numpy(data['controls'][i+step])[None].clone()
                    lengths=torch.tensor([data['control_lengths'][i+step]])
                    if action_free:controls[:,:,:28]=0
                    pred,hidden=model(pixels,controls,lengths,hidden,dt)
                    pixels=torch.cat([pixels[:,3:],pred],1)
                    dt=torch.cat([dt[:,1:],controls[:,:,28].sum(1,keepdim=True)],1)
                predictions.append(pred[0].clamp(0,1).numpy())
            y=62+row*145
            for col,arr in enumerate([first,target,first,*[np.rint(p*255).astype(np.uint8) for p in predictions]]):
                image=Image.fromarray(arr.transpose(1,2,0)).resize((160,90),Image.Resampling.NEAREST)
                canvas.paste(image,(8+col*164,y))
            elapsed=(data['raw_ms'][i+horizon]-data['raw_ms'][i])/1000
            draw.text((8,y+95),f"Replay time {data['raw_ms'][i]/1000:.2f}s; prediction interval {elapsed:.3f}s",fill='#334155')
            records.append({'index':i,'raw_ms':float(data['raw_ms'][i]),'prediction_seconds':float(elapsed),
                'conditioned_last_step_mse':float(np.mean((predictions[0]-target/255)**2)),
                'action_free_last_step_mse':float(np.mean((predictions[1]-target/255)**2)),
                'persistence_last_step_mse':float(np.mean((first/255-target/255)**2))})
    canvas.save(output/'predictions.png')
    result={'dataset_sha256':file_hash(data_path),'replay_sha256':meta['replay_sha256'],
        'models':{str(p):file_hash(p) for p in [model_path,action_free_path]},
        'selection':'highest visual change within each of three disjoint time ranges',
        'alignment':'provisional','controller_provenance':meta['controller_provenance'],
        'horizon':horizon,'examples':records,'image':str(output/'predictions.png')}
    write_json(output/'report.json',result)
    return result
