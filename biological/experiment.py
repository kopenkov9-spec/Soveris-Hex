"""Matched, isolated A/B/C trials using the existing SOVERIS ES+Adam learner."""
import copy
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import shutil
import threading
import numpy as np
from .sources import ROOT,DATA,sha256
from .pipeline import records,functional_features
from .retarget import adapt,valid_window,validate,forward
from soveris.joint_training import JointTrainer,Config,load_checkpoint,physical_rollout,atomic_json


def archive_live(destination):
    """Atomic-replace checkpoints can be opened coherently without stopping the writer."""
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
    source=ROOT/'runs_soveris/joint'; files=[]
    for path in sorted(source.glob('*.npz')):
        target=destination/path.name
        with path.open('rb') as src,target.open('wb') as dst:shutil.copyfileobj(src,dst,1024*1024)
        files.append(dict(name=path.name,sha256=sha256(target),bytes=target.stat().st_size))
    layout,arrays,meta=load_checkpoint(destination/'latest.npz')
    atomic_json(destination/'archive.json',dict(files=files,iteration=meta['iteration'],
                                              note='Each checkpoint is coherent; archive spans live-training time.'))
    return layout,arrays,meta


def bank(split,layout,theta,maximum=80):
    from actuators import MotorConfig
    from soveris.audit import ARCHIVE
    with np.load(ARCHIVE/'latest.npz',allow_pickle=False) as f:motor=MotorConfig.parse(str(f['motor_config']))
    result=[]
    for row,record in records(split):
        candidate=valid_window(adapt(record,motor),maximum)
        verdict=validate(candidate,layout,theta,steps=len(candidate['q']))
        entry=dict(id=row['id'],split=split,physics=verdict,time_scale=candidate['time_scale'],gain=candidate['gain'])
        if verdict['accepted']:result.append((row,record,candidate,entry))
        # One small recording segment per individual suffices for the smoke experiment.
        if result:break
    if not result:raise RuntimeError(f'No physically feasible {split} trajectory. Biological training stays disabled.')
    return result


class Recorder:
    def __init__(self,reference=None,blocked_leg=None,capture=False):
        self.reference=reference;self.blocked_leg=blocked_leg;self.capture=capture
        self.toes=[];self.contacts=[];self.up=[];self.positions=[];self.goals=[];self.frames=[];self.power=[]
        self.last_goal=None;self.goal_start=0;self.reach_times=[];self.prediction=[]
    def __call__(self,s):
        w=s.world;rot=w.d.xmat[0].reshape(3,3)
        toes=(w.feet-w.d.qpos[:3])@rot-np.c_[s.h.HIP,np.zeros(6)]
        self.toes.append(toes);self.contacts.append((w.foot_load>1e-6).astype(float))
        self.up.append(float(w.imu.up[2]));self.positions.append(w.d.qpos[:3].copy())
        self.goals.append(int(w.goal_serial));self.power.append(float(getattr(w,'motor_power',0.)))
        if self.last_goal is None:self.last_goal=w.goal_serial
        if w.goal_serial!=self.last_goal:
            self.reach_times.append((s.steps-self.goal_start)*s.h.DT);self.goal_start=s.steps;self.last_goal=w.goal_serial
        if self.capture:
            from soveris.scene_renderer import obstacle_mesh
            nodes=[w.body]+[n for leg in w.legs for n in leg]
            masses=np.array([n.node().getMass() for n in nodes])
            # Bullet body origins are the simulator's mass-frame positions.
            com=np.average(np.array([list(n.getPos()) for n in nodes]),axis=0,weights=masses)
            self.frames.append(dict(center=w.d.qpos[:3].copy(),rotation=rot.copy(),
                legs=np.array(w.visual_legs()),guards=np.array(w.visual_guards()),feet=w.feet.copy(),
                contacts=w.d.sensordata.copy(),loads=w.foot_load.copy(),goal=w.target.copy(),
                terrain=np.concatenate([v[0] for v in w.tiles.values()]),obstacles=obstacle_mesh(w),
                ground_z=float(w.height_at(w.d.qpos[None,:2])[0]),com=com,
                agents={n:float(np.linalg.norm(a.last_output)) for n,a in s.colony.agents.items()}))
    def summary(self):
        if not self.positions:raise RuntimeError('No valid physical observation in rollout')
        p=np.array(self.positions);toes=np.array(self.toes);c=np.array(self.contacts)
        length=float(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1).sum()) if len(p)>1 else 0.
        times=len(p)*.02
        out=dict(speed_m_s=length/max(times,.02),distance_m=length,upright_fraction=float(np.mean(np.array(self.up)>.85)),
                 time_to_goal_s=self.reach_times or None,goal_success_fraction=len(self.reach_times)/max(1,len(self.reach_times)+1),
                 goal_success_definition='reached / (reached + final censored target); finite-window metric',
                 limb_contact_fraction=c.mean(axis=0).tolist(),limb_motion_m=np.linalg.norm(np.diff(toes,axis=0),axis=2).sum(axis=0).tolist(),
                 contact_pattern_count=len(set(tuple(x.astype(int)) for x in c)),
                 support_statistics=functional_features(c).tolist(),mean_power_w=float(np.mean(self.power)))
        if self.reference is not None and len(toes)>1:
            ref=self.reference;target=ref['toes'];conf=ref['confidence']
            # Phase-free observation matching: no forced tripod or fixed cycle.
            count=min(len(toes),len(target));observed=toes[:count]
            losses=[np.mean((observed-target[j:j+count])**2) for j in range(len(target)-count+1)]
            j=int(np.argmin(losses));ids=j+np.arange(count)
            weights=conf[ids,:,None]
            state=float(np.sum(weights*(observed-target[ids])**2)/max(1e-8,weights.sum()*3))
            dt=np.diff(target[ids],axis=0);actual_dt=np.diff(observed,axis=0)
            temporal=float(np.mean((actual_dt-dt)**2))
            out.update(observation_state_mse=state,temporal_delta_mse=temporal,
                       observation_similarity=float(np.exp(-state/.0036)),temporal_similarity=float(np.exp(-temporal/.0004)))
        return out


class BlockedMotor:
    """Physical failure probe: lock one limb to its measured initial position."""
    def __init__(self,base,leg,q):self.base=base;self.leg=leg;self.q=q.copy()
    def __getattr__(self,key):return getattr(self.base,key)
    def envelope(self,target,q,omega):
        target=np.array(target);sl=slice(self.leg*3,self.leg*3+3);target[sl]=self.q
        return self.base.envelope(target,q,omega)


def evaluate(layout,theta,seed,config,reference=None,cancel=lambda:False,capture=False,blocked_leg=None):
    recorder=Recorder(reference,blocked_leg,capture)
    def observe(s):
        # Lock installed after the first common warmup tick for all compared models.
        if blocked_leg is not None and not isinstance(s.world.motors,BlockedMotor):
            s.world.motors=BlockedMotor(s.world.motors,blocked_leg,s.world.d.qpos[7:].reshape(6,3)[blocked_leg])
        recorder(s)
    score,metrics=physical_rollout(layout,theta,seed,config,cancel,observer=observe)
    # Do not impose the old reference posture or demand every foot lift in this experiment.
    score+=metrics['posture_cost']+sum(metrics.get('prolonged_support_cost',[]))
    metrics.update(recorder.summary());metrics['task_score']=score
    metrics['self_rightings']=metrics['recoveries'];metrics['automatic_repositionings']=metrics['automatic_resets']
    return score,metrics,recorder


class BiologicalTrainer(JointTrainer):
    def __init__(self,directory,mode,train,validation,rounds,cancel_event):
        self.mode=mode;self.train_reference=train;self.validation_reference=validation
        self.total_rounds=rounds;self.local_round=0;self.external_cancel=cancel_event
        super().__init__(directory,evaluator=self.biological_rollout)
    def cancel(self):return self.external_cancel.is_set() or super().cancel()
    def biological_rollout(self,layout,theta,seed,cfg,cancel):
        reference=self.validation_reference if seed>=1000001 else self.train_reference
        task,metrics,_=evaluate(layout,theta,seed,cfg,reference,cancel)
        weight=(.5/(1+self.local_round/10)) if self.mode=='B' else (1. if self.mode=='C' and self.local_round<max(1,self.total_rounds//2) else 0.)
        similarity=.8*metrics['observation_similarity']+.2*metrics['temporal_similarity']
        pretrain=self.mode=='C' and weight>0
        metrics.update(biology_weight=weight,pretraining=pretrain)
        return (weight*similarity if pretrain else task+weight*similarity),metrics
    def round(self):
        row=super().round()
        row['retention_rejected']=not self.candidate_allowed(row['before_metrics'],row['candidate_metrics'])
        self.local_round+=1
        atomic_json(self.directory/'last_comparison.json',row)
        return row
    def candidate_allowed(self,old_metrics,new_metrics):
        return np.mean([m['task_score'] for m in new_metrics])>=np.mean([m['task_score'] for m in old_metrics])-1e-7


def run(rounds=2,steps=24,cancel_event=None,progress=print):
    if not 2<=rounds<=100 or not 8<=steps<=500:raise ValueError('Use 2..100 rounds, 8..500 steps')
    cancel_event=cancel_event or threading.Event()
    tag=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    root=ROOT/'runs_biological'/tag;root.mkdir(parents=True)
    progress('Archiving live checkpoints without stopping training...')
    layout,arrays,meta=archive_live(root/'archive')
    progress('Validating small observed trajectories in the existing physics...')
    train=bank('train',layout,arrays['theta'],maximum=max(32,steps))
    validation=bank('validation',layout,arrays['theta'],maximum=max(32,steps))
    test=bank('test',layout,arrays['theta'],maximum=max(32,steps))
    atomic_json(root/'retarget_validation.json',[x[3] for x in train+validation+test])
    config=replace(Config(**meta['config']),pairs=1,steps=steps,validation_seeds=1,continuous=False,reflexes=False,goal_curriculum=False)
    results={};traces={};updates={}
    for mode in 'ABC':
        if cancel_event.is_set():break
        folder=root/mode;folder.mkdir();shutil.copy2(root/'archive/latest.npz',folder/'latest.npz')
        trainer=BiologicalTrainer(folder,mode,train[0][2],validation[0][2],rounds,cancel_event)
        trainer.config=config;trainer.save();updates[mode]=[]
        active=layout.size-sum(sl.stop-sl.start for n,sl in layout.slices.items() if n.startswith('reflex_'))
        trainer.status_update(continuous=False,reflexes=False,validation_window_seconds=steps*.02,trainable_parameters=active)
        for r in range(rounds):
            if cancel_event.is_set():break
            progress(f'{mode}: short training round {r+1}/{rounds}')
            row=trainer.round();updates[mode].append(dict(accepted=row['accepted'],retention_rejected=row.get('retention_rejected',False)))
        if cancel_event.is_set():break
        results[mode]={}
        for label,profile,seed,blocked in [('familiar','nursery',620001,None),('novel','routes',620002,None),('blocked_limb','nursery',620003,0)]:
            progress(f'{mode}: {label} comparison')
            cfg=replace(config,world_profile=profile)
            _,baseline,_=evaluate(layout,arrays['theta'],seed,cfg,test[0][2],cancel_event.is_set,blocked_leg=blocked)
            _,metrics,trace=evaluate(layout,trainer.theta,seed,cfg,test[0][2],cancel_event.is_set,capture=label=='novel',blocked_leg=blocked)
            metrics['retained_task_score_delta']=metrics['task_score']-baseline['task_score']
            results[mode][label]=metrics
            if label=='novel':traces[mode]=trace
        trainer.status_update(state='stopped',stage='short experiment complete')
    report=dict(checkpoint_sha256=sha256(root/'archive/latest.npz'),checkpoint_iteration=meta['iteration'],
                modes=results,updates=updates,rounds=rounds,steps=steps,config=config.__dict__,
                training_physics_step_budget_per_mode=rounds*4*steps,matching='same copied weights, optimizer, RNG, seeds and physics-step budget',
                status='cancelled' if cancel_event.is_set() else 'complete',
                scope='smoke/engineering check; no statistical claim of acquired skills',
                model_parameters=layout.size,fp32_weight_bytes=layout.size*4,
                int8_weight_bytes=layout.size,esp32='not compiled; quantization accuracy and full runtime footprint unvalidated')
    atomic_json(root/'report.json',report)
    for mode,trace in traces.items():
        export_trace(root/mode/'viewer.json',trace,test[0][1],test[0][2])
        from .compact import export
        compact=export(root/mode/'latest.npz',root/mode/'compact_controller.npz')
        atomic_json(root/mode/'compact_report.json',compact)
    if report['status']=='complete':atomic_json(ROOT/'runs_biological/latest.json',dict(directory=str(root)))
    progress(f'Finished: {root}')
    return root,report


def export_trace(path,trace,record,adapted):
    def convert(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,dict):return {k:convert(v) for k,v in x.items()}
        if isinstance(x,list):return [convert(v) for v in x]
        if isinstance(x,np.generic):return x.item()
        return x
    # Terrain is static in these short capture windows; keep it once, not every frame.
    frames=[]
    for f in trace.frames:
        frame={k:v for k,v in f.items() if k not in ('terrain','obstacles')};frames.append(frame)
    atomic_json(path,convert(dict(frames=frames,terrain=trace.frames[0]['terrain'],obstacles=trace.frames[0]['obstacles'],
        source=record['source_skeleton'],skeleton=record['body_skeleton'],adapted=adapted['toes'],
        source_frame=adapted['source_frame'],q=adapted['q'],confidence=adapted['confidence'],
        note='Original video unavailable in this mini dataset. Source panel shows published 3D estimates, not synthetic video.')))
