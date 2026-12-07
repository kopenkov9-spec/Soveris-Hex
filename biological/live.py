"""Bounded observation objective used by the MAIN continuous SOVERIS trainer."""
from collections import deque
from functools import lru_cache
import json
import numpy as np
from .sources import DATA

LIBRARY=DATA/'live_library'


def prepare(layout,theta,frames=64):
    from .pipeline import records
    from .retarget import adapt,valid_window,validate
    from actuators import MotorConfig
    from soveris.audit import ROOT
    from soveris.joint_training import atomic_json
    hardware=json.loads((ROOT/'soveris'/'hardware_config.json').read_text(encoding='utf-8'))
    motor=MotorConfig.parse(json.dumps(hardware['motor_config']))
    LIBRARY.mkdir(parents=True,exist_ok=True);rows=[]
    for split in ('train','validation','test'):
        for row,source in records(split):
            target=valid_window(adapt(source,motor),frames)
            verdict=validate(target,layout,theta,len(target['q']))
            if verdict['accepted']:
                path=LIBRARY/(row['id']+'.npz')
                np.savez_compressed(path,toes=target['toes'],confidence=target['confidence'],contact=target['contact'],
                                    q=target['q'],source=source['body_skeleton'][target['source_frame']])
            rows.append(dict(id=row['id'],split=split,accepted=verdict['accepted'],physics=verdict,
                             source_sha256=row['source_sha256'],time_scale=target['time_scale']))
    if not all(any(r['accepted'] and r['split']==split for r in rows) for split in ('train','validation')):
        raise RuntimeError('No valid biological train/validation records')
    atomic_json(LIBRARY/'index.json',dict(records=rows,frames=frames,category='observed fly walking',
        note='Published 3D estimates; no original video. Other species/categories remain uncovered.'))
    references.cache_clear();return rows


@lru_cache(maxsize=3)
def references(split):
    index=json.loads((LIBRARY/'index.json').read_text(encoding='utf-8'));result=[]
    for row in index['records']:
        if row['accepted'] and row['split']==split:
            with np.load(LIBRARY/(row['id']+'.npz'),allow_pickle=False) as f:
                result.append({**row,**{k:f[k].copy() for k in f.files}})
    if not result:raise RuntimeError('Biological reference bank is empty: '+split)
    return result


class ObservationObjective:
    def __init__(self,split,seed):
        self.bank=references(split);self.offset=seed%len(self.bank);self.buffer=deque(maxlen=64)
        self.scores=[];self.last_error=None;self.windows=0;self.total=0
    def __call__(self,s):
        w=s.world;rot=w.d.xmat[0].reshape(3,3)
        toes=(w.feet-w.d.qpos[:3])@rot-np.c_[s.h.HIP,np.zeros(6)]
        self.buffer.append(toes);self.total+=1
        if len(self.buffer)==64:self.flush()
    def flush(self):
        if len(self.buffer)<2:return
        ref=self.bank[(self.offset+self.windows)%len(self.bank)];n=min(len(self.buffer),len(ref['toes']))
        actual=np.array(self.buffer)[:n];target=ref['toes'];conf=ref['confidence']
        losses=[np.mean((actual-target[j:j+n])**2) for j in range(len(target)-n+1)]
        j=int(np.argmin(losses));weights=conf[j:j+n,:,None]
        mse=float(np.sum(weights*(actual-target[j:j+n])**2)/max(1e-8,3*weights.sum()))
        temporal=float(np.mean((np.diff(actual,axis=0)-np.diff(target[j:j+n],axis=0))**2))
        self.scores.append(.8*np.exp(-mse/.0036)+.2*np.exp(-temporal/.0004))
        self.last_error=mse;self.windows+=1;self.buffer.clear()
    def result(self):
        self.flush()
        return dict(biology_similarity=float(np.mean(self.scores)) if self.scores else 0.,
                    biology_state_mse=self.last_error,biology_windows=self.windows,biology_samples=self.total,
                    biology_records=len(self.bank))
