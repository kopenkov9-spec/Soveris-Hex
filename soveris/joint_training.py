"""Joint, reward-driven parameter search over the existing motor and all neural modules.

Initial abilities remain the analytical/reference weights. Training uses paired
parameter perturbations (antithetic ES), so threshold and recurrent neurons are
trainable without fictitious derivatives. Safety code is never in the vector.
"""
import copy
from dataclasses import asdict,dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid
import numpy as np
from .audit import ROOT,ARCHIVE,digest
from .hexapod_adapter import HexapodSession,sensory_spec,intent_spec
from .library import load_library,reception_spec
from .neural import Circuit,Network

RUN=ROOT/'runs_soveris'/'joint'
HARDWARE=ROOT/'soveris'/'hardware_config.json'


def handoff_spec():
    c=Circuit(7)
    outputs=[]
    for i in range(3):
        legacy=c.mul(i,6)
        outputs.append(c.signed(c.affine((3+i,.8),(legacy,.2))))
    return c.pack('motor_handoff',outputs,formula='.8*colony_intent + .2*motor_navigation*requested_speed; all coefficients trainable',domain=[[-1,1]]*6+[[0,1]])


def flatten(spec):return np.array([v for n in spec['nodes'] for v in [*n['weights'],n['bias']]],np.float32)


def assign_coefficients(template,values):
    spec=copy.deepcopy(template);k=0
    for node in spec['nodes']:
        n=len(node['weights']);node['weights']=values[k:k+n].tolist();node['bias']=float(values[k+n]);k+=n+1
    if k!=len(values):raise ValueError('Coefficient layout mismatch')
    return spec


class JointLayout:
    def __init__(self,templates,motor_size=0):
        self.templates=copy.deepcopy(templates);self.motor_size=motor_size
        self.slices={'motor':slice(0,motor_size)};end=motor_size
        for name,spec in templates.items():
            count=len(flatten(spec));self.slices[name]=slice(end,end+count);end+=count
        self.size=end
        self.scales=np.ones(end,np.float32);self.scales[:motor_size]=.2

    @classmethod
    def reference(cls):
        modules={s['name']:s for s in load_library(ROOT/'soveris'/'agents')}
        from .colony_motor import motor_spec
        modules['colony_motor']=motor_spec()
        from .colony_navigation import navigation_spec
        modules['colony_navigation']=navigation_spec()
        from .colony_path_choice import path_choice_spec
        modules['colony_path_choice']=path_choice_spec()
        modules.update(stereo_interpretation=sensory_spec(),motor_intent=intent_spec(),reception=reception_spec())
        from .lidar import specs
        modules.update(specs())
        layout=cls(modules)
        theta=np.concatenate([flatten(spec) for spec in modules.values()]).astype(np.float32)
        return layout,theta

    def apply(self,session,theta,preserve_state=False):
        if np.asarray(theta).shape!=(self.size,) or not np.isfinite(theta).all():raise ValueError('Invalid joint parameter vector')
        if self.motor_size:
            session.weights=np.array(theta[:self.motor_size],np.float32,copy=True);session.weights.flags.writeable=False
            session.world.timing_source=None
        for name,template in self.templates.items():
            spec=assign_coefficients(template,theta[self.slices[name]])
            spec['provenance']='joint trainable snapshot, initialized from analytical capabilities'
            spec['tests_scope']='independent analytical-reference fixtures; not a claim that learned weights retain the exact reference equation'
            network=Network(spec)
            if name in session.colony.agents:
                agent=session.colony.agents[name]
                if agent.net.nin!=network.nin or agent.net.nstate!=network.nstate or len(agent.last_output)!=len(spec['outputs']):
                    if len(agent.last_output)!=len(spec['outputs']):
                        session.colony.agents.pop(name);session.colony.signals.pop(name,None)
                        session.colony.add(spec)
                    else:session.colony.add(spec,replace=True)
                    agent=session.colony.agents[name]
                else:
                    if preserve_state:network.state[:]=agent.net.state
                    agent.net=network
                if not preserve_state:agent.enabled=True
            elif name=='stereo_interpretation':session.sensory=network
            elif name=='motor_intent':session.intent_network=network
            elif name=='reception':session.colony.reception=network
            elif name=='motor_handoff':session.motor_handoff=network
            elif name=='goal_alignment':session.goal_alignment=network
            elif name=='route_decision':session.route_decision=network;session.hybrid.last_tick=-1000
            else:raise ValueError('Unknown joint component')
        session.joint_training=True

    def changes(self,before,after):
        return {name:{'parameters':s.stop-s.start,'changed':int(np.count_nonzero(before[s]!=after[s])),
                      'max_delta':float(np.max(abs(before[s]-after[s]),initial=0))} for name,s in self.slices.items()}


@dataclass(frozen=True)
class Config:
    seed:int=4127
    level:int=1
    pairs:int=2
    steps:int=400
    validation_seeds:int=2
    sigma:float=.015
    learning_rate:float=.001
    max_step:float=.003
    world_profile:str='nursery'
    reflexes:bool=False
    goal_curriculum:bool=True
    continuous:bool=True
    biological:bool=False
    biology_weight:float=.5
    biology_start:int=0

    def __post_init__(self):
        if not (1<=self.pairs<=8 and 8<=self.steps<=2000 and 1<=self.validation_seeds<=8):raise ValueError('Training workload outside budget')
        if not (0<self.sigma<=.1 and 0<self.learning_rate<=.02 and 0<self.max_step<=.05):raise ValueError('Invalid training rates')
        if self.world_profile not in ('nursery','practice','routes','wild'):raise ValueError('Unknown training world')
        if not 0<=self.biology_weight<=2:raise ValueError('Invalid biological weight')


def replace_retry(temp,path):
    # Windows readers can briefly deny rename even when the directory is writable.
    for attempt in range(8):
        try:temp.replace(path);return
        except PermissionError:
            if attempt==7:raise
            time.sleep(.015*(attempt+1))


def atomic_json(path,data):
    path=Path(path);temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        replace_retry(temp,path)
    finally:
        try:temp.unlink(missing_ok=True)
        except OSError:pass


def checkpoint(path,layout,theta,anchor,m,v,iteration,accepted,rng,config):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    meta=dict(version=1,algorithm='joint_antithetic_es_v1',templates=layout.templates,motor_size=layout.motor_size,
              iteration=iteration,accepted=accepted,rng=rng.bit_generator.state,config=asdict(config),reference_sha256=digest(HARDWARE))
    with temp.open('wb') as stream:
        np.savez_compressed(stream,theta=theta,anchor=anchor,adam_m=m,adam_v=v,metadata=json.dumps(meta))
    replace_retry(temp,path)


def load_checkpoint(path):
    with np.load(path,allow_pickle=False) as f:
        meta=json.loads(str(f['metadata']));arrays={k:f[k].astype(np.float32,copy=True) for k in ('theta','anchor','adam_m','adam_v')}
    if meta['version']!=1 or meta['algorithm']!='joint_antithetic_es_v1':raise ValueError('Unknown training checkpoint')
    reference=meta['reference_sha256']
    if reference!=digest(HARDWARE) and not ((ARCHIVE/'latest.npz').exists() and reference==digest(ARCHIVE/'latest.npz')):
        raise ValueError('Hardware reference changed')
    layout=JointLayout(meta['templates'],meta['motor_size'])
    for a in arrays.values():
        if a.shape!=(layout.size,) or not np.isfinite(a).all():raise ValueError('Invalid optimizer state')
    return layout,arrays,meta


class InterruptedRollout(Exception):pass


def physical_rollout(layout,theta,seed,config,cancel=lambda:False,*,start_state=None,end_state=None,observer=None,runtime_controls=None):
    session=HexapodSession.restore(start_state) if start_state is not None else HexapodSession(seed=seed,level=config.level,variant='full',world_profile=config.world_profile,reflexes=config.reflexes)
    layout.apply(session,theta,preserve_state=start_state is not None)
    session.world.motors.reflexes=config.reflexes
    if runtime_controls:
        session.navigator.enabled=bool(runtime_controls.get('autonomous_navigation',True))
        session.colony.adaptation=bool(runtime_controls.get('adaptation',session.colony.adaptation))
        session.colony.blocked={tuple(edge) for edge in runtime_controls.get('blocked',[])}
        for name,enabled in runtime_controls.get('enabled',{}).items():
            if name in session.colony.agents:session.colony.set_enabled(name,enabled)
    if config.continuous:session.enable_continuous()
    initial=session.metrics();initial_footwork=session.world.footwork.total.copy();initial_visited=len(session.world.visited)
    scenario='routes' if config.world_profile=='routes' else 'walking'
    if start_state is None and config.goal_curriculum and config.world_profile!='routes' and seed%2==0:
        rng=np.random.default_rng(seed+6201);side=-1 if (seed//2)%2 else 1
        angle=side*rng.uniform(.65,1.65);distance=rng.uniform(.5,.85)
        w=session.world;rotation=w.d.xmat[0].reshape(3,3)
        offset=rotation@np.array([distance*np.cos(angle),distance*np.sin(angle),0.])
        xy=w.d.qpos[:2]+offset[:2];height=float(w.height_at(xy[None,:])[0])
        w.set_goal([*xy,height+.24]);scenario='near_left' if side>0 else 'near_right'
    planted_time=np.zeros(6);air_time=np.zeros(6);planted_cost=np.zeros(6);contact_ticks=np.zeros(6)
    try:
        for _ in range(config.steps):
            if cancel():raise InterruptedRollout()
            alive=session.advance() if config.continuous else session.tick();w=session.world
            if observer is not None:observer(session)
            loaded=w.foot_load>1e-6
            contact_ticks+=loaded
            walking=(w.walking_step and not (w.recovering or w.jump_stage or w.roll_stage or w.edge_active)
                     and w.imu.up[2]>.7 and np.linalg.norm(w.target-w.d.qpos[:3])>=.38
                     and np.max(np.abs(w.motion))>.1)
            air_time=np.where(~loaded,air_time+session.h.DT,0.)
            # Brief contact-switch chatter is not a swing; require 120 ms unloaded.
            planted_time=np.where(walking & (air_time<.12),planted_time+session.h.DT,0.)
            # Allow ordinary support phases; a permanently trailing support leg
            # must eventually lift and take another step. No joint pose is forced.
            planted_cost+=((planted_time>1.3) & loaded)*.35*session.h.DT
            if not alive:break
        metrics=session.metrics()
        metrics['total_steps']=metrics['steps'];metrics['continuous_simulated_seconds']=metrics['simulated_seconds']
        for key in ('steps','simulated_seconds','elapsed_seconds','goals','falls','recoveries','progress_m','energy_j_proxy','posture_cost','automatic_resets','route_progress_m'):
            metrics[key]-=initial[key]
        # Common measured outcome, never a hidden route supplied to the controller.
        score=5*metrics['progress_m']+2*metrics['goals']-4*metrics['falls']
        # Credit a safe detour selected by the colony's route scorer before the
        # Euclidean goal distance starts shrinking.
        if session.navigator.enabled:
            score+=2.5*(metrics['route_progress_m']-metrics['progress_m'])
        score-=.005*metrics['energy_j_proxy']/max(1,metrics['steps'])
        score-=2*bool(metrics['stop_reason'])+.5*(1-float(np.clip(session.world.imu.up[2],0,1)))
        score-=.1*len(metrics['colony']['faults'])
        score-=4*metrics['automatic_resets']
        # Footwork already measures useful settled steps, loaded-foot slip and
        # prolonged hovering. The previous joint objective accidentally omitted it.
        footwork=session.world.footwork.total-initial_footwork
        gait_score=.5*float(footwork.sum())-float(planted_cost.sum())
        score+=gait_score
        score-=metrics['posture_cost']
        route_exploration=.2*min(10,max(0,len(session.world.visited)-initial_visited)) if scenario=='routes' else 0.
        if scenario=='routes':score+=route_exploration+6*metrics['goals']
        metrics.update(reward_version='colony_map_routes_v2',scenario=scenario,gait_score=gait_score,
                       route_exploration=route_exploration,
                       footwork_by_leg=footwork.tolist(),prolonged_support_cost=planted_cost.tolist(),
                       contact_fraction=(contact_ticks/max(1,metrics['steps'])).tolist())
        if end_state is not None:session.save(end_state)
        return float(score),metrics
    finally:session.close()


class JointTrainer:
    def __init__(self,directory=RUN,config=Config(),evaluator=physical_rollout):
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        self.path=self.directory/'latest.npz';self.evaluator=evaluator;self.stop_event=threading.Event()
        self.rolling=None
        self.runtime_controls={}
        if self.path.exists():
            self.layout,arrays,meta=load_checkpoint(self.path)
            self.theta=arrays['theta'];self.anchor=arrays['anchor'];self.m=arrays['adam_m'];self.v=arrays['adam_v']
            self.iteration=meta['iteration'];self.accepted=meta['accepted'];self.config=Config(**meta['config'])
            self.rng=np.random.default_rng();self.rng.bit_generator.state=meta['rng']
            self.upgrade_sensors()
        else:
            self.layout,self.theta=JointLayout.reference();self.anchor=self.theta.copy()
            self.m=np.zeros_like(self.theta);self.v=np.zeros_like(self.theta)
            self.iteration=0;self.accepted=0;self.config=config;self.rng=np.random.default_rng(config.seed)
            self.save()
        self.status={'state':'ready','iteration':self.iteration,'accepted_updates':self.accepted,'trainable_parameters':self.layout.size,
                     'world_profile':self.config.world_profile,'lidar':True,'reward_version':'colony_map_routes_v2',
                     'validation_window_seconds':self.config.steps*.02,'continuous':self.config.continuous,'reflexes':self.config.reflexes,'goal_curriculum':self.config.goal_curriculum,
                     'motion_controller':'colony_motor','navigation_controller':'colony_navigation+colony_path_choice'}
        self.status.update(biological=self.config.biological,biology_weight=self.config.biology_weight)
        if not self.config.reflexes:
            self.status['trainable_parameters']-=sum(sl.stop-sl.start for name,sl in self.layout.slices.items() if name.startswith('reflex_'))
        self.status_update()

    def save(self):checkpoint(self.path,self.layout,self.theta,self.anchor,self.m,self.v,self.iteration,self.accepted,self.rng,self.config)

    def upgrade_sensors(self):
        """Append new blocks, preserving every old learned coefficient, Adam slot and RNG state."""
        from .lidar import specs
        from .colony_motor import motor_spec
        from .colony_navigation import navigation_spec
        from .colony_path_choice import path_choice_spec
        components={**specs(),'colony_motor':motor_spec(),'colony_navigation':navigation_spec(),
                    'colony_path_choice':path_choice_spec()}
        missing={name:spec for name,spec in components.items() if name not in self.layout.templates}
        replacements={name:spec for name,spec in components.items() if name in self.layout.templates and
                      len(flatten(spec))!=len(flatten(self.layout.templates[name]))}
        if 'colony_path_choice' in missing:
            for name in ('colony_navigation','colony_motor'):
                if name in self.layout.templates:replacements[name]=components[name]
        retired={'motor_handoff','goal_alignment','route_decision'} & self.layout.templates.keys()
        if not missing and not replacements and not retired and not self.layout.motor_size:return
        lock_path=self.directory/'training.lock'
        with lock_path.open('a+b') as lock:
            if os.name=='nt':
                import msvcrt
                if lock_path.stat().st_size==0:lock.write(b'0');lock.flush()
                lock.seek(0)
                try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
                except OSError:raise RuntimeError('Stop the active trainer before upgrading its sensor layout')
            else:
                import fcntl
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            _,latest,meta=load_checkpoint(self.path)
            if meta['iteration']!=self.iteration or not np.array_equal(latest['theta'],self.theta):
                raise RuntimeError('Checkpoint changed during sensor upgrade; reload it')
            self._append_sensor_modules(missing,replacements,retired)

    def _append_sensor_modules(self,missing,replacements,retired):
        import shutil
        label='path_choice' if 'colony_path_choice' in missing else 'route_agent' if 'colony_navigation' in replacements else 'neural_agents'
        backup=self.directory/f'before_{label}_iteration_{self.iteration:06d}.npz'
        if not backup.exists():shutil.copy2(self.path,backup)
        old=self.layout
        templates={name:replacements.get(name,spec) for name,spec in old.templates.items() if name not in retired}
        templates.update(missing)
        for name in ('colony_motor','colony_navigation','colony_path_choice'):
            source=self.directory/f'{name}_bootstrap.json'
            if name in templates and source.exists():templates[name]=json.loads(source.read_text(encoding='utf-8'))
        layout=JointLayout(templates)
        vectors=[]
        for old_vector,initial in ((self.theta,True),(self.anchor,True),(self.m,False),(self.v,False)):
            pieces=[]
            for name,spec in templates.items():
                if name in old.slices and name not in replacements:
                    pieces.append(old_vector[old.slices[name]])
                else:pieces.append(flatten(spec) if initial else np.zeros(len(flatten(spec)),np.float32))
            vectors.append(np.concatenate(pieces).astype(np.float32))
        self.layout=layout;self.theta,self.anchor,self.m,self.v=vectors
        self.save()

    def status_update(self,**values):
        self.status.update(values);self.status['updated_unix']=time.time()
        try:atomic_json(self.directory/'status.json',self.status)
        except OSError as exc:
            # Status is display telemetry, never a reason to discard a training round.
            if time.monotonic()-getattr(self,'_status_warning_at',-1000)>60:
                print(f'Status write deferred; training continues: {exc}',flush=True)
                self._status_warning_at=time.monotonic()

    def cancel(self):return self.stop_event.is_set() or (self.directory/'stop.request').exists()

    def candidate_allowed(self,old_metrics,new_metrics):
        """Optional experiment-specific retention gate; live training is unchanged."""
        if not self.config.biological:return True
        return np.mean([m.get('task_score',0) for m in new_metrics])>=np.mean([m.get('task_score',0) for m in old_metrics])-1e-7

    def rollout(self,theta,seed,stage,*,start_state=None,end_state=None):
        observer=None;weight=0.
        if self.config.biological:
            from biological.live import ObservationObjective
            observer=ObservationObjective('validation' if stage.startswith('validate ') else 'train',seed)
            weight=self.config.biology_weight/(1+max(0,self.iteration-self.config.biology_start)/100)
        score,metrics=physical_rollout(self.layout,theta,seed,self.config,self.cancel,start_state=start_state,end_state=end_state,
                                       observer=observer,runtime_controls=self.runtime_controls)
        if observer is not None:
            # Do not impose a specific stance or require every leg to swing.
            score+=metrics['posture_cost']+sum(metrics.get('prolonged_support_cost',[]))
            metrics.update(observer.result());metrics['task_score']=score
            metrics['biology_weight']=weight;score+=weight*metrics['biology_similarity']
            self.status_update(biological=True,biology_weight_effective=weight,biology_similarity=metrics['biology_similarity'],
                               biology_windows=metrics['biology_windows'],biology_records=metrics['biology_records'])
        return score,metrics

    def evaluate(self,theta,seed,stage):
        if self.cancel():raise InterruptedRollout()
        self.status_update(state='running',stage=stage,seed=int(seed),iteration=self.iteration,accepted_updates=self.accepted)
        if self.config.continuous and self.evaluator is physical_rollout:
            if self.rolling is None:
                from .continuity import RollingValidation
                self.rolling=RollingValidation(self)
            return self.rolling.evaluate(self,theta,seed,stage)
        if self.evaluator is physical_rollout:return self.rollout(theta,seed,stage)
        return self.evaluator(self.layout,theta,int(seed),self.config,self.cancel)

    def round(self):
        cfg=self.config;started=time.perf_counter();before=self.theta.copy();gradient=np.zeros_like(before);scores=[]
        controls=self.directory/'live_controls.json'
        if controls.exists():self.runtime_controls=json.loads(controls.read_text(encoding='utf-8'))
        active=np.ones(self.layout.size,dtype=bool)
        active[self.layout.slices['motor']]=False
        if not cfg.reflexes:
            for name,sl in self.layout.slices.items():
                if name.startswith('reflex_'):active[sl]=False
        for name,enabled in self.runtime_controls.get('enabled',{}).items():
            if not enabled and name in self.layout.slices:active[self.layout.slices[name]]=False
        seeds=self.rng.integers(1,1000000,cfg.pairs)
        for pair,seed in enumerate(seeds):
            noise=self.rng.choice(np.array([-1.,1.],np.float32),self.layout.size)
            noise[~active]=0
            delta=cfg.sigma*self.layout.scales*noise
            plus,_=self.evaluate(before+delta,seed,f'explore {pair+1}/{cfg.pairs} +')
            minus,_=self.evaluate(before-delta,seed,f'explore {pair+1}/{cfg.pairs} -')
            gradient+=(plus-minus)*noise/(2*cfg.sigma*cfg.pairs)
            scores.extend([plus,minus])
        # Adam in normalized parameter coordinates, followed by a strict per-round trust region.
        gradient=np.clip(gradient,-100,100)
        self.m[active]=.9*self.m[active]+.1*gradient[active];self.v[active]=.999*self.v[active]+.001*gradient[active]*gradient[active]
        t=self.iteration+1
        step=cfg.learning_rate*(self.m/(1-.9**t))/(np.sqrt(self.v/(1-.999**t))+1e-8)
        step=np.clip(step,-cfg.max_step,cfg.max_step)*self.layout.scales
        candidate=(before+step).astype(np.float32)
        # Bound drift from established abilities while retaining joint plasticity.
        candidate=np.clip(candidate,self.anchor-2*self.layout.scales,self.anchor+2*self.layout.scales)
        candidate[~active]=before[~active]
        validation=self.rng.integers(1000001,2000000,1 if self.rolling is not None else cfg.validation_seeds)
        old_scores=[];new_scores=[];old_metrics=[];new_metrics=[]
        for i,seed in enumerate(validation):
            old,om=self.evaluate(before,seed,f'validate {i+1}/{cfg.validation_seeds} reference')
            new,nm=self.evaluate(candidate,seed,f'validate {i+1}/{cfg.validation_seeds} candidate')
            old_scores.append(old);new_scores.append(new);old_metrics.append(om);new_metrics.append(nm)
        improvement=float(np.mean(new_scores)-np.mean(old_scores))
        regression=sum(m.get('falls',0) for m in new_metrics)>sum(m.get('falls',0) for m in old_metrics)
        regression|=sum(m.get('automatic_resets',0) for m in new_metrics)>sum(m.get('automatic_resets',0) for m in old_metrics)
        unsafe=any(m.get('stop_reason') or m.get('colony',{}).get('faults') for m in new_metrics)
        accepted=bool(improvement>1e-7 and not regression and not unsafe and np.any(candidate!=before)
                      and self.candidate_allowed(old_metrics,new_metrics))
        if accepted:self.theta=candidate;self.accepted+=1
        self.iteration+=1
        changes=self.layout.changes(before,self.theta)
        row={'iteration':self.iteration,'accepted':accepted,'improvement':improvement,'exploration_scores':scores,
             'validation_seeds':validation.tolist(),'before':old_scores,'candidate':new_scores,'changes':changes,
             'seconds':time.perf_counter()-started,'trainable_parameters':int(active.sum()),'reflexes':cfg.reflexes,
             'before_metrics':old_metrics,'candidate_metrics':new_metrics}
        with (self.directory/'history.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(row,allow_nan=False)+'\n')
        self.save()
        if self.rolling is not None:self.rolling.commit(self,accepted)
        if accepted and self.accepted%10==0:
            checkpoint(self.directory/f'accepted_{self.accepted:06d}.npz',self.layout,self.theta,self.anchor,self.m,self.v,self.iteration,self.accepted,self.rng,self.config)
        self.status_update(stage='round complete',iteration=self.iteration,accepted_updates=self.accepted,last_accepted=accepted,
                           improvement=improvement,changed_motor=changes['motor']['changed'],
                           changed_neural=sum(v['changed'] for k,v in changes.items() if k!='motor'),round_seconds=row['seconds'])
        return row

    def run(self,rounds=0):
        lock_path=self.directory/'training.lock'
        with lock_path.open('a+b') as lock:
            if os.name=='nt':
                import msvcrt
                if lock_path.stat().st_size==0:lock.write(b'0');lock.flush()
                lock.seek(0)
                try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
                except OSError:raise RuntimeError('Joint training is already running in this directory')
            else:
                import fcntl
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:
                done=0;pending=None
                while not self.cancel() and (rounds==0 or done<rounds):
                    pending=(self.theta.copy(),self.m.copy(),self.v.copy(),self.iteration,self.accepted,copy.deepcopy(self.rng.bit_generator.state))
                    row=self.round();done+=1
                    pending=None
                    print(f"Joint round {self.iteration}: accepted={row['accepted']}, delta={row['improvement']:.6f}, accepted_total={self.accepted}",flush=True)
            except (InterruptedRollout,KeyboardInterrupt):
                if pending is not None:
                    self.theta,self.m,self.v,self.iteration,self.accepted,rng_state=pending
                    self.rng.bit_generator.state=rng_state
            except Exception as exc:
                if pending is not None:
                    self.theta,self.m,self.v,self.iteration,self.accepted,rng_state=pending
                    self.rng.bit_generator.state=rng_state
                self.status_update(state='error',error=str(exc));raise
            finally:
                self.save()
                if self.status.get('state')!='error':self.status_update(state='stopped',stage='checkpoint saved',iteration=self.iteration,accepted_updates=self.accepted)


class TrainingProcess:
    """One owned CPU child process, stopped cooperatively at physics-step boundaries."""
    def __init__(self,directory=RUN):
        self.directory=Path(directory);self.process=None;self.log=None;self.desired=False;self.retry_at=0.
    def start(self):
        self.desired=True
        if self.process is not None and self.process.poll() is None:return
        self.directory.mkdir(parents=True,exist_ok=True)
        stop=self.directory/'stop.request'
        if stop.exists():stop.unlink()
        if self.log:self.log.close()
        self.log=(self.directory/'training.log').open('a',encoding='utf-8')
        self.retry_at=time.monotonic()+5
        self.process=subprocess.Popen([sys.executable,'-m','soveris','train','--rounds','0','--owned-training','--training-dir',str(self.directory)],cwd=ROOT,
            stdout=self.log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    def maintain(self):
        if self.desired and not self.running() and time.monotonic()>=self.retry_at:self.start()
    def stop(self):
        self.desired=False
        if self.process is not None and self.process.poll() is None:
            (self.directory/'stop.request').write_text('stop',encoding='ascii')
    def running(self):return self.process is not None and self.process.poll() is None
    def status(self):
        try:return json.loads((self.directory/'status.json').read_text(encoding='utf-8'))
        except (OSError,ValueError):return {'state':'not started','iteration':0,'accepted_updates':0}
    def close(self):
        self.stop()
        if self.process is not None:
            try:self.process.wait(timeout=8)
            except subprocess.TimeoutExpired:self.process.terminate();self.process.wait(timeout=5)
        if self.log:self.log.close()
