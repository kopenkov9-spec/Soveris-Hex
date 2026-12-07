"""Deterministic 2-D world tiles: continuous mountains, craters and real holes."""
import math
from functools import lru_cache
import numpy as np

SIZE = 4.0
CELLS = 12
FLOOR = -3.0


@lru_cache(maxsize=1)
def rock_mesh():
    rings=[]
    for z,radius,offset in ((-1,0,0),(-.45,.95,0),(.42,.84,.22),(1,0,0)):
        rings.append(np.array([[radius*math.cos(i*math.pi/4+offset),radius*math.sin(i*math.pi/4+offset),z] for i in range(8)]))
    triangles=np.array([tri for j in range(3) for i in range(8) for tri in
        (np.array([rings[j][i],rings[j][(i+1)%8],rings[j+1][i]]),
         np.array([rings[j][(i+1)%8],rings[j+1][(i+1)%8],rings[j+1][i]])) if np.linalg.norm(np.cross(tri[1]-tri[0],tri[2]-tri[0]))>1e-8])
    triangles.setflags(write=False)
    return triangles


def elevation(x,y,seed,level):
    x,y=np.asarray(x),np.asarray(y)
    p=(seed%1009)*.071
    mountains=(.28+.18*level)*(np.sin(x*.43+p)*np.cos(y*.38-p)+1)
    ridge=(.05+.045*level)*np.sin(x*1.3+y*.7+p)
    # Smooth crater bowl with raised rim, repeated without chunk-edge seams.
    cx=(x+5)%10-5; cy=(y+5)%10-5
    radius=np.hypot(cx-1.6,cy+1.8)
    crater=(.10+.08*level)*(np.exp(-((radius-1.1)/.26)**2)-np.exp(-(radius/.8)**4))
    rough=(.006+.006*level)*np.sin(x*9+p)*np.sin(y*8-p)
    fade=np.clip((np.hypot(x,y)-.8)/1.4,0,1)
    return (mountains+ridge+crater+rough)*fade


def is_hole(x,y,seed,level):
    if x*x+y*y < 2.2**2:return False
    p=(seed%97)*.13
    # Winding fissures with intermittent land bridges: no privileged corridor.
    fissure=abs(math.sin(.68*x+.31*y+p)) < (.035+.012*level)
    bridge=math.sin(.41*y-.3*x+p) > .48
    pit=((x+1.3)%7-3.5)**2+((y-1.7)%9-4.5)**2 < (.18+.045*level)**2
    return (fissure and not bridge) or pit


@lru_cache(maxsize=50)
def tile(seed,level,ix,iy):
    triangles=[]
    step=SIZE/CELLS
    xgrid,ygrid=np.meshgrid(ix*SIZE+np.arange(CELLS)*step,iy*SIZE+np.arange(CELLS)*step,indexing='ij')
    xx=np.stack((xgrid,xgrid+step,xgrid+step,xgrid),axis=-1)
    yy=np.stack((ygrid,ygrid,ygrid+step,ygrid+step),axis=-1)
    vertices=np.stack((xx,yy,elevation(xx,yy,seed,level)),axis=-1)
    for i in range(CELLS):
        for j in range(CELLS):
            x=ix*SIZE+i*step; y=iy*SIZE+j*step
            if is_hole(x+step/2,y+step/2,seed,level):continue
            points=vertices[i,j]
            triangles.extend((points[[0,1,2]],points[[0,2,3]]))
            # Exposed fissure walls extend to the physical catch floor.
            for a,b,dx,dy in ((0,1,0,-1),(1,2,1,0),(2,3,0,1),(3,0,-1,0)):
                if is_hole(x+step/2+dx*step,y+step/2+dy*step,seed,level):
                    pa,pb=points[a],points[b]; qa=pa.copy(); qb=pb.copy(); qa[2]=qb[2]=FLOOR
                    triangles.extend((np.array([pa,qa,qb]),np.array([pa,qb,pb])))
    rng=np.random.default_rng(np.random.SeedSequence([seed&0xffffffff,ix&0xffffffff,iy&0xffffffff,level]))
    rocks=[]
    for k in range(1+level):
        x,y=(np.array([ix,iy])+rng.uniform(.12,.88,2))*SIZE
        if x*x+y*y<2 or is_hole(x,y,seed,level):continue
        half=rng.uniform([.08,.08,.035],[.25,.22,.09+.025*level])
        z=float(elevation(x,y,seed,level))+half[2]+.01
        position=np.array([x,y,z])
        position.setflags(write=False); half.setflags(write=False)
        rocks.append((position,half,float(rng.uniform(-.4,.4)),k%3==0))
    triangles=np.asarray(triangles)
    triangles.setflags(write=False)
    return triangles,tuple(rocks)
