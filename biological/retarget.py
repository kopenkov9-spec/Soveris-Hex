"""Observation-space retargeting with rejection, finite servo envelopes and physics."""
from dataclasses import asdict
import numpy as np
import hexapod as h
from actuators import MotorConfig


def forward(q):
    q=np.asarray(q).reshape(-1,6,3)
    yaw=q[:,:,0]+h.ANGLES; a=q[:,:,1];b=q[:,:,2]
    radial=h.COXA+h.L1*np.cos(a)+h.L2*np.cos(a+b)
    return np.stack((radial*np.cos(yaw),radial*np.sin(yaw),-h.L1*np.sin(a)-h.L2*np.sin(a+b)),axis=-1)


def inverse(toes):
    x,y,z=np.moveaxis(np.asarray(toes),-1,0)
    yaw=np.arctan2(y,x)-h.ANGLES; yaw=(yaw+np.pi)%(2*np.pi)-np.pi
    r=np.hypot(x,y)-h.COXA
    cosine=(r*r+z*z-h.L1**2-h.L2**2)/(2*h.L1*h.L2)
    knee=np.arccos(np.clip(cosine,-1,1))
    hip=np.arctan2(-z,r)-np.arctan2(h.L2*np.sin(knee),h.L1+h.L2*np.cos(knee))
    q=np.stack((yaw,hip,knee),axis=-1)
    valid=(r>0)&(np.abs(cosine)<=1)&np.all((q>=h.NAV_JOINT_MIN)&(q<=h.NAV_JOINT_MAX),axis=-1)
    valid&=np.linalg.norm(forward(q)-toes,axis=-1)<1e-5
    return q,valid


def adapt(record,motor=MotorConfig()):
    from soveris.posture_reference import neutral_joints
    base=forward(neutral_joints(h))[0]
    toes=record['toes']; centered=toes-np.median(toes,axis=0)
    # Transfer observed displacement and timing, not incompatible anatomical angles.
    # Spatial gain is a declared morphology transform, not an observed distance.
    gain=.06
    target=base[None]+gain*centered
    q,valid=inverse(target)
    source_dt=float(np.median(np.diff(record['time'])))
    peak=float(np.max(np.abs(np.diff(q,axis=0)))/source_dt)
    time_scale=max(1.,peak/(motor.speed_rad_s*.6))
    if time_scale>12: valid[:]=False
    t=(record['time']-record['time'][0])*time_scale
    robot_t=np.arange(0,float(t[-1]),h.DT)
    if len(robot_t)<4:raise ValueError('Trajectory too short')
    robot_q=np.stack([np.interp(robot_t,t,q[:,leg,j]) for leg in range(6) for j in range(3)],axis=1).reshape(-1,6,3)
    nearest=np.minimum(np.searchsorted(t,robot_t),len(t)-1)
    usable=valid[nearest]&valid[np.maximum(0,nearest-1)]&(record['confidence'][nearest]>.15)
    return dict(time=robot_t,q=robot_q,toes=forward(robot_q),valid=usable,
                confidence=record['confidence'][nearest]*usable,source_frame=nearest,
                contact=record['contact'][nearest],time_scale=time_scale,gain=gain,
                morphology=dict(coxa_m=h.COXA,femur_m=h.L1,tibia_m=h.L2,
                                joint_min=h.NAV_JOINT_MIN.tolist(),joint_max=h.NAV_JOINT_MAX.tolist(),
                                actuator=asdict(motor)))


class TargetProbe:
    """Simulation-only feasibility experiment; targets are NOT labeled expert actions."""
    def __init__(self,base):self.base=base;self.target=None;self.saturation=0.;self.samples=0
    def __getattr__(self,key):return getattr(self.base,key)
    def envelope(self,target,q,omega):
        v,t=self.base.envelope(self.target if self.target is not None else target,q,omega)
        self.samples+=1;self.saturation+=float(np.mean(np.abs(v)>=self.base.speed_rad_s*.98))
        return v,t


def validate(adapted,layout,theta,steps=80):
    from soveris.hexapod_adapter import HexapodSession
    if not adapted['valid'].all():return {'accepted':False,'reason':'unreachable / joint limit / uncertain frame'}
    s=HexapodSession(seed=8123,world_profile='nursery',reflexes=False);layout.apply(s,theta)
    probe=TargetProbe(s.world.motors);s.world.motors=probe;errors=[];up=[]
    try:
        # Smooth approach is a synthetic validation setup, never stored as biology.
        start=s.world.d.qpos[7:].reshape(6,3).copy()
        for k in range(20):
            probe.target=((1-(k+1)/20)*start+(k+1)/20*adapted['q'][0]).ravel()
            if not s.tick():return {'accepted':False,'reason':s.safety.reason or 'physics stopped'}
        for k in range(min(steps,len(adapted['q']))):
            probe.target=adapted['q'][k].ravel()
            if not s.tick():break
            actual=s.world.d.qpos[7:].reshape(6,3)
            errors.append(float(np.sqrt(np.mean((actual-adapted['q'][k])**2))));up.append(float(s.world.imu.up[2]))
        rms=float(np.mean(errors)) if errors else 99.
        good=bool(errors and rms<.45 and min(up)>.65 and not s.world.falls and not s.safety.reason)
        return dict(accepted=good,tracking_rms_rad=rms,min_up=min(up) if up else 0.,
                    falls=int(s.world.falls),tested_frames=len(errors),total_frames=len(adapted['q']),
                    complete=len(errors)==len(adapted['q']),speed_saturation=probe.saturation/max(1,probe.samples),
                    reason='finite physics feasibility probe, not proof for all terrains',
                    mass_kg=float(s.world.body.node().getMass()+sum(n.node().getMass() for leg in s.world.legs for n in leg)),
                    friction=float(s.world.foot_friction),actuator=asdict(s.world.motors.base.base))
    finally:s.close()


def valid_window(adapted,maximum=80):
    """Return one whole, reachable continuous window; never fill invalid poses."""
    valid=adapted['valid'].all(axis=1); best=(0,0);start=0
    for i,ok in enumerate(np.r_[valid,False]):
        if not ok:
            if i-start>best[1]-best[0]:best=(start,i)
            start=i+1
    lo,hi=best;hi=min(hi,lo+maximum)
    if hi-lo<8:raise ValueError('No valid contiguous motion window')
    out={k:(v[lo:hi].copy() if isinstance(v,np.ndarray) and len(v)==len(valid) else v) for k,v in adapted.items()}
    out['time']-=out['time'][0];out['window_start']=lo
    return out
