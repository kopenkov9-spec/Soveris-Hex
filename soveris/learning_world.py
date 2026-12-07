"""Continuous walking nursery: flat spawn, gentle outer practice, no pits."""
from functools import lru_cache
import math
import numpy as np
import open_terrain as legacy
from navigation import NavigationWorld

PROFILES=('nursery','practice','routes','wild')
FLAT_RADIUS=5.


def elevation(x,y,seed,level,profile='nursery'):
    x,y=np.asarray(x),np.asarray(y)
    radius=FLAT_RADIUS if profile=='nursery' else 1.6 if profile=='routes' else 3.
    t=np.clip((np.hypot(x,y)-radius)/3.,0,1)
    fade=t*t*(3-2*t)
    phase=(seed%997)*.017
    amplitude=(.035+.01*min(level,3)) if profile=='nursery' else (.08+.015*min(level,3)) if profile=='routes' else (.10+.025*min(level,3))
    return fade*amplitude*(.65*np.sin(.65*x+phase)*np.sin(.55*y-phase)+.35*np.sin(1.7*x+.8*y))


@lru_cache(maxsize=60)
def tile(seed,level,ix,iy,profile):
    if profile=='wild':return legacy.tile(seed,level,ix,iy)
    step=legacy.SIZE/legacy.CELLS
    x,y=np.meshgrid(ix*legacy.SIZE+np.arange(legacy.CELLS)*step,iy*legacy.SIZE+np.arange(legacy.CELLS)*step,indexing='ij')
    xx=np.stack((x,x+step,x+step,x),axis=-1);yy=np.stack((y,y,y+step,y+step),axis=-1)
    vertices=np.stack((xx,yy,elevation(xx,yy,seed,level,profile)),axis=-1).reshape(-1,4,3)
    triangles=np.concatenate((vertices[:,[0,1,2]],vertices[:,[0,2,3]]))
    rng=np.random.default_rng(np.random.SeedSequence([seed&0xffffffff,ix&0xffffffff,iy&0xffffffff,level,717]))
    rocks=[]
    if profile=='routes':
        # A visible broad blocker with open space at BOTH ends exercises a real detour.
        # Random outer tiles offer low ridges, tall boulders and elongated barriers.
        if (ix,iy)==(0,0):
            half=np.array([.32,1.05,.34]);xy=np.array([2.7,0.])
            rocks.append((np.r_[xy,elevation(*xy,seed,level,profile)+half[2]],half,0.,False))
        if (ix,iy)==(1,0):
            # Four walkable rises and scattered small bricks beyond the broad blocker.
            for index,height in enumerate((.04,.08,.12,.16)):
                xy=np.array([4.55+.4*index,.0]);half=np.array([.20,.55,height/2])
                rocks.append((np.r_[xy,elevation(*xy,seed,level,profile)+half[2]],half,0.,False))
            for _ in range(8):
                xy=np.array([rng.uniform(6.35,7.8),rng.uniform(-1.25,1.25)])
                half=np.array([rng.uniform(.07,.14),rng.uniform(.06,.12),rng.uniform(.025,.065)])
                rocks.append((np.r_[xy,elevation(*xy,seed,level,profile)+half[2]],half,0.,False))
        for k in range(3):
            xy=(np.array([ix,iy])+rng.uniform(.22,.78,2))*legacy.SIZE
            if np.linalg.norm(xy)<2.1 or (0<xy[0]<4.5 and abs(xy[1])<2.):continue
            half=(rng.uniform([.32,.30,.23],[.62,.55,.44]) if k==0 else
                  rng.uniform([.18,.65,.22],[.30,1.0,.38]) if k==1 else
                  rng.uniform([.55,.14,.07],[.85,.22,.12]))
            if any(np.linalg.norm(xy-p[:2])<np.linalg.norm(half[:2])+np.linalg.norm(h[:2])+.9 for p,h,_,_ in rocks):continue
            rocks.append((np.r_[xy,elevation(*xy,seed,level,profile)+half[2]],half,0.,False))
        for pos,half,_,_ in rocks:pos.flags.writeable=False;half.flags.writeable=False
        triangles.flags.writeable=False
        return triangles,tuple(rocks)
    for _ in range(1 if profile=='nursery' else 2):
        xy=(np.array([ix,iy])+rng.uniform(.2,.8,2))*legacy.SIZE
        if np.linalg.norm(xy)<(8. if profile=='nursery' else 4.5):continue
        half=rng.uniform([.12,.12,.02],[.3,.28,.05 if profile=='nursery' else .08])
        pos=np.r_[xy,elevation(*xy,seed,level,profile)+half[2]]
        pos.flags.writeable=False;half.flags.writeable=False
        rocks.append((pos,half,0.,False))
    triangles.flags.writeable=False
    return triangles,tuple(rocks)


class LearningWorld(NavigationWorld):
    def __init__(self,seed,level,profile='nursery'):
        if profile not in PROFILES:raise ValueError('Unknown terrain profile')
        self.terrain_profile=profile
        super().__init__(seed,level)

    def terrain_tile(self,level,ix,iy):return tile(self.seed,level,ix,iy,self.terrain_profile)

    def select_goal(self,bearing=None):
        if self.terrain_profile=='wild':return super().select_goal(bearing)
        if self.terrain_profile=='routes':
            for attempt in range(150):
                heading=(self.goal_rng.uniform(-.12,.12) if self.goals_reached==0 and attempt<20
                         else self.goal_rng.uniform(-np.pi,np.pi)) if bearing is None else bearing
                distance=self.goal_rng.uniform(5.,7.5)
                xy=self.d.qpos[:2]+distance*np.array([math.cos(heading),math.sin(heading)])
                # Goal placement only: keep the marker clear of physical obstacles.
                rocks=[rock for _,_,items in self.tiles.values() for rock in items]
                if any(np.linalg.norm((xy-p[:2])/(h[:2]+.65))<1 for p,h,_,_ in rocks):continue
                height=float(self.height_at(xy[None,:])[0])
                if height<legacy.FLOOR+.5:continue
                self.set_goal([*xy,height+.24]);return
            raise RuntimeError('No clear distant goal found in loaded terrain')
        mastery=min(1.,self.goals_reached/12.)
        forward=math.atan2(self.d.xmat[0,3],self.d.xmat[0,0])
        spread=math.radians(20+130*mastery)
        heading=forward+self.goal_rng.uniform(-spread,spread) if bearing is None else bearing
        distance=self.goal_rng.uniform(.65+.4*mastery,1.05+1.1*mastery)
        xy=self.d.qpos[:2]+distance*np.array([math.cos(heading),math.sin(heading)])
        radius=4.5+5*mastery
        if np.linalg.norm(xy)>radius:xy*=radius/np.linalg.norm(xy)
        # Destination placement only; no route or terrain oracle reaches the controller.
        height=float(self.height_at(xy[None,:])[0])
        self.set_goal([*xy,height+.24])
