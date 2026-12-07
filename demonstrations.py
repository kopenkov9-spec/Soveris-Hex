"""Outcome-checked human commands for the navigation policy's existing six knees."""
import math
import os
import time
import uuid
from zipfile import BadZipFile
import numpy as np

KNEES=slice(2,18,3)
PATTERNS={
    'jump':np.full(6,.9,np.float32),
    'left':np.array([.9,.9,.9,-.9,-.9,-.9],np.float32),
    'right':np.array([-.9,-.9,-.9,.9,.9,.9],np.float32),
}
NAMES={'jump':'скок','left':'претъркулване наляво','right':'претъркулване надясно'}
FORMAT='manual_knee_votes_v1'


def support_height(w):
    loaded=w.foot_load>1e-6
    if loaded.any():return float(np.median(w.feet[loaded,2]))
    return float(w.height_at(w.d.qpos[None,:2])[0])


class Demonstration:
    """Record the operator's decision frames, then watch the physical outcome."""
    def __init__(self,action,course,generation):
        self.action=action
        self.generation=generation
        w=course.world
        self.origin=w.d.qpos[:3].copy()
        self.goal=w.target.copy()
        self.start_distance=float(np.linalg.norm(self.goal-self.origin))
        self.start_surface=support_height(w)
        self.trapped=w.edge_active or w.recovering or course.idle_ticks*w.h.DT>=3.
        self.start_goals=w.goals_reached
        self.goal_serial=w.goal_serial
        self.start_jumps=w.jump_count
        self.last_angle=math.atan2(w.d.xmat[0,7],w.d.xmat[0,8])
        self.rotation=0.
        self.peak_roll=0.
        self.observations=[]
        self.ticks=0
        self.started=False
        self.settled=0

    def command(self,w,weights):
        if self.started:return None
        obs=w.policy_observation()
        command=w.h.policy(obs,weights,full=True,navigation=True).copy()
        # Release any previous vote first, including the jump arming latch.
        if self.ticks==0:command[KNEES]=0.
        else:
            command[KNEES]=PATTERNS[self.action]
            self.observations.append(obs.copy())
        return command

    def outcome(self,w,rollback):
        """None while pending, True for confirmed benefit, False to discard."""
        self.ticks+=1
        if rollback or (self.goal_serial!=w.goal_serial and self.start_goals==w.goals_reached):return False
        angle=math.atan2(w.d.xmat[0,7],w.d.xmat[0,8])
        self.rotation+=math.remainder(angle-self.last_angle,2*math.pi)
        self.last_angle=angle
        direction=-1 if self.action=='left' else 1
        self.peak_roll=max(self.peak_roll,direction*self.rotation)
        if self.action=='jump':
            self.started|=bool(w.jump_stage)
            performed=w.jump_count>self.start_jumps
        else:
            side=1 if self.action=='left' else -1
            self.started|=bool(w.roll_stage and w.roll_side==side)
            performed=self.peak_roll>=math.radians(45.)
        if not self.started and self.ticks>=6:return False
        stable=(self.started and not (w.jump_stage or w.roll_stage or w.recovering or w.edge_active)
                and w.d.xmat[0,8]>.80 and w.d.qpos[2]>w.terrain_base+.5 and np.count_nonzero(w.foot_load>1e-6)>=3)
        self.settled=self.settled+1 if stable else 0
        if self.settled>=6 and performed:
            moved=float(np.linalg.norm(w.d.qpos[:2]-self.origin[:2]))
            progress=self.start_distance-float(np.linalg.norm(self.goal-w.d.qpos[:3]))
            if (w.goals_reached>self.start_goals or progress>=.20 or
                (moved>=.12 and support_height(w)-self.start_surface>=.10) or (self.trapped and moved>=.30)):
                return True
        if self.settled>=25 or self.ticks*w.h.DT>=8.:return False
        return None

    def save(self,folder):
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/f'{uuid.uuid4().hex}.npz'
        tmp=path.with_suffix('.tmp')
        try:
            with tmp.open('xb') as f:
                np.savez_compressed(f,format=FORMAT,action=self.action,generation=self.generation,
                                    observations=np.asarray(self.observations,np.float32))
            os.replace(tmp,path)
        finally:tmp.unlink(missing_ok=True)


class DemoReplay:
    def __init__(self,folder):
        self.folder=folder
        self.refresh_at=0.
        self.paths=[]
        self.used=set()

    def batch(self,rng):
        now=time.monotonic()
        if now>=self.refresh_at:
            self.paths=list(self.folder.glob('*.npz'))
            self.refresh_at=now+2.
        if not self.paths:return None
        observations=[]; targets=[]
        # A bounded minibatch regardless of how many examples have been saved.
        for index in rng.choice(len(self.paths),min(4,len(self.paths)),replace=False):
            try:
                with np.load(self.paths[index],allow_pickle=False) as d:
                    if str(d['format'])!=FORMAT:continue
                    obs=d['observations']; pattern=PATTERNS[str(d['action'])]
                    if obs.ndim!=2 or obs.shape[1]!=65 or not 1<=len(obs)<=5 or not np.isfinite(obs).all():continue
                    observations.append(obs)
                    targets.append(np.broadcast_to(pattern,(len(obs),6)))
                    self.used.add(self.paths[index].name)
            except (KeyError,OSError,ValueError,EOFError,BadZipFile):continue
        if observations:return np.concatenate(observations),np.concatenate(targets)
