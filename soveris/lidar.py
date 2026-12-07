"""Finite 360-degree ray sensor and analytical neural range/height interpretation."""
from dataclasses import dataclass
import numpy as np
from panda3d.core import Point3,BitMask32
from .neural import Circuit

RANGE=6.
AZIMUTHS=72
PERIOD=5  # 10 Hz at the existing 50 Hz control clock
ORIGIN=np.array([.12,0,.12])
ANGLES=np.linspace(-np.pi,np.pi,AZIMUTHS,endpoint=False)
PITCH=np.repeat(np.deg2rad([0.,-18.]),AZIMUTHS)
YAW=np.tile(ANGLES,2)
DIRECTIONS=np.column_stack((np.cos(PITCH)*np.cos(YAW),np.cos(PITCH)*np.sin(YAW),np.sin(PITCH)))
SECTORS=(np.floor((YAW+np.pi/8)/(np.pi/4)).astype(int)%8)
BEAMS=len(DIRECTIONS)


@dataclass
class LidarFrame:
    time:float
    origin:np.ndarray
    endpoints:np.ndarray
    ranges:np.ndarray
    hits:np.ndarray
    raw:np.ndarray
    valid:bool


def scan(world,time,clearance,enabled=True):
    rotation=world.d.xmat[0].reshape(3,3)
    origin=world.d.qpos[:3]+rotation@ORIGIN
    directions=DIRECTIONS@rotation.T
    ranges=np.full(BEAMS,RANGE,np.float32);hits=np.zeros(BEAMS,np.float32)
    endpoints=origin+directions*RANGE
    valid=bool(enabled and np.isfinite(clearance) and np.isfinite(rotation).all())
    if valid:
        # The environment mask filters calibrated self returns; only first visible surfaces are measured.
        for i,direction in enumerate(directions):
            hit=world.world.rayTestClosest(Point3(*map(float,origin)),Point3(*map(float,endpoints[i])),BitMask32.bit(1))
            if hit.hasHit():
                # Below minimum range is a censored near obstacle, never a clear/no-return ray.
                distance=max(.08,RANGE*float(hit.getHitFraction()))
                ranges[i]=distance;hits[i]=1;endpoints[i]=origin+direction*distance
    body_points=(endpoints-world.d.qpos[:3])@rotation
    # Ground reference is the existing measured downward range + IMU, not terrain ground truth.
    heights=body_points@world.imu.up+clearance
    raw=np.r_[ranges/RANGE,np.clip(heights,-1,1),hits,float(valid)].astype(np.float32)
    return LidarFrame(time,origin.copy(),endpoints,ranges,hits,raw,valid)


def perception_spec():
    c=Circuit(3*BEAMS+1);valid=3*BEAMS
    clear=[];support=[]
    for sector in range(8):
        frees=[];ground=[]
        for i in np.flatnonzero(SECTORS==sector):
            i=int(i)
            obstacle=c.mul(c.step(BEAMS+i,.06),2*BEAMS+i)
            # 1.5 m local clearance; max-range no-return is an open range, not a fabricated hit.
            free=c.maximum(c.unit(i,4),c.affine((obstacle,-1),bias=1))
            frees.append(free)
            if i>=AZIMUTHS:
                level=c.step(c.affine((c.abs(BEAMS+i),-1),bias=.12))
                ground.append(c.mul(level,2*BEAMS+i))
        minimum=frees[0]
        for v in frees[1:]:minimum=c.minimum(minimum,v)
        ground_return=ground[0]
        for v in ground[1:]:ground_return=c.maximum(ground_return,v)
        clear.append(c.mul(minimum,valid));support.append(c.mul(ground_return,valid))
    spec=c.pack('lidar_perception',clear+support+[valid],formula='eight sector clearances from first returns above measured ground plane; eight observed ground-support flags; validity',
                domain=[[0,1]]*BEAMS+[[-1,1]]*BEAMS+[[0,1]]*(BEAMS+1))
    spec.update(ports=[['lidar_raw',i] for i in range(c.inputs)],period=PERIOD,ttl=.35,group='sensor',external_clock=True)
    return spec


def fusion_spec():
    c=Circuit(34)
    # Inputs: stereo-derived generic sensors (17), then 8 lidar clearances, 8 support flags, validity.
    lvalid=c.unit(33);stereo_valid=c.step(11,.1)
    result=list(range(17))
    for channel,sectors in [(4,(0,)),(5,(1,2)),(6,(6,7))]:
        distance=17+sectors[0];support=25+sectors[0]
        for sector in sectors[1:]:
            distance=c.minimum(distance,17+sector);support=c.minimum(support,25+sector)
        measured=c.mul(distance,support)
        jointly=c.minimum(channel,distance)  # Existing stereo drop evidence cannot be erased by an open horizontal scan.
        chosen=c.add(c.mul(stereo_valid,jointly),c.mul(c.affine((stereo_valid,-1),bias=1),measured))
        result[channel]=c.add(c.mul(lvalid,chosen),c.mul(c.affine((lvalid,-1),bias=1),channel))
    ground_conf=c.affine(*[(25+i,1/8) for i in range(8)])
    result[11]=c.maximum(11,c.mul(ground_conf,lvalid))
    spec=c.pack('sensor_fusion',result,formula='conservative stereo/lidar clearance fusion; missing lidar falls back exactly to stereo; no-return is not proof of floor support',domain=[[-1,1]]*34)
    spec.update(ports=[['stereo_sensor',i] for i in range(17)]+[['lidar_perception',i] for i in range(17)],period=1,ttl=.35,group='sensor',external_clock=True)
    return spec


def specs():return {'lidar_perception':perception_spec(),'sensor_fusion':fusion_spec()}
