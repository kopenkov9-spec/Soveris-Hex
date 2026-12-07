"""Explicit, reversible motor-readout calibration requested by the operator.

No pose clamp: the neural action contract and joint limits remain unchanged.
Only the 18 joint readouts change; hidden features, navigation and colony survive.
"""
import json
import shutil
from pathlib import Path
import numpy as np
from .hexapod_adapter import HexapodSession
from .joint_training import JointTrainer,RUN
from .posture_reference import neutral_joints


def calibrate(weights,observation,h,gain=.05):
    obs=[]
    for phase in np.linspace(0,1,12,endpoint=False):
        for heading in np.linspace(-np.pi,np.pi,8,endpoint=False):
            x=observation.copy();x[:3]=[0,0,1];x[3:9]=0;x[9]=.26*3
            x[10:12]=[np.sin(2*np.pi*phase),np.cos(2*np.pi*phase)]
            x[12:30]=neutral_joints(h).ravel();x[30:48]=0
            x[48:54]=.63514895;x[61:64]=[.12*np.cos(heading),.12*np.sin(heading),0]
            obs.append(x)
    obs=np.asarray(obs)
    z=np.tanh(obs@weights[:h.B1].reshape(h.OBS,h.HIDDEN)+weights[h.B1:h.SKIP])
    deep=np.tanh(z@weights[h.W2:h.B2].reshape(h.HIDDEN,h.DEEP)+weights[h.B2:h.HEAD])
    new=weights.copy()
    skip=new[h.SKIP:h.W2].reshape(h.HIDDEN,h.OUT)
    head=new[h.HEAD:h.BIAS].reshape(h.DEEP,h.OUT)
    skip[:,:h.ACT]*=gain;head[:,:h.ACT]*=gain
    # Zero residual is the existing bent-knee IK stance / gait, not zero joint angles.
    new[h.BIAS:h.BIAS+h.ACT]=-(z@skip[:,:h.ACT]+deep@head[:,:h.ACT]).mean(axis=0)
    mask=np.zeros(len(weights),bool)
    mask[h.SKIP:h.W2].reshape(h.HIDDEN,h.OUT)[:,:h.ACT]=True
    mask[h.HEAD:h.BIAS].reshape(h.DEEP,h.OUT)[:,:h.ACT]=True
    mask[h.BIAS:h.BIAS+h.ACT]=True
    assert np.array_equal(weights[~mask],new[~mask])
    before=np.array([h.policy(x,weights,full=True,navigation=True) for x in obs])
    after=np.array([h.policy(x,new,full=True,navigation=True) for x in obs])
    np.testing.assert_array_equal(before[:,18:],after[:,18:])
    return new,mask,dict(gain=gain,calibration_samples=len(obs),
                        neutral_action_mean_abs_before=float(np.abs(before[:,:18]).mean()),
                        neutral_action_mean_abs_after=float(np.abs(after[:,:18]).mean()))


def observe(layout,theta,profile,steps=240):
    s=HexapodSession(seed=3001,level=1,world_profile=profile);layout.apply(s,theta)
    tilts=[];upright=[];contacts=[];angles=[]
    try:
        for i in range(steps):
            alive=s.tick()
            if i>=40:
                tilts.append(s.posture['tilt_deg']);upright.append(s.posture['upright'])
                contacts.append(s.world.foot_load>1e-6);angles.append(s.world.d.qpos[7:].reshape(6,3).copy())
            if not alive:break
        m=s.metrics()
        return dict(steps=s.steps,falls=m['falls'],stop_reason=m['stop_reason'],progress_m=m['progress_m'],
                    mean_tilt_deg=float(np.mean(tilts)),upright_fraction=float(np.mean(upright)),
                    contact_fraction=np.mean(contacts,axis=0).tolist(),joint_mean_deg=np.rad2deg(np.mean(angles,axis=0)).tolist(),
                    posture_cost=m['posture_cost'])
    finally:s.close()


def main():
    # Hold the same OS lock as the trainer while evaluating and publishing the edit.
    directory=Path(RUN);lock_path=directory/'training.lock'
    with lock_path.open('a+b') as lock:
        if __import__('os').name=='nt':
            import msvcrt
            if lock_path.stat().st_size==0:lock.write(b'0');lock.flush()
            lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        t=JointTrainer(directory);backup=directory/f'before_stance_calibration_{t.iteration:06d}.npz'
        if backup.exists():raise RuntimeError('Calibration already attempted at this iteration; keep its original backup')
        shutil.copy2(t.path,backup)
        s=HexapodSession(seed=3001,level=1,world_profile=t.config.world_profile)
        try:weights,mask,info=calibrate(t.theta[:t.layout.motor_size],s.world.observation(),s.h)
        finally:s.close()
        candidate=t.theta.copy();candidate[:t.layout.motor_size]=weights
        print('Checking saved motor and calibrated motor in physics...',flush=True)
        before=observe(t.layout,t.theta,t.config.world_profile)
        after=observe(t.layout,candidate,t.config.world_profile)
        report=dict(iteration=t.iteration,backup=str(backup),calibration=info,before=before,after=after,
                    joint_readout_parameters=int(mask.sum()),navigation_and_colony_unchanged=True)
        passed=(after['steps']==240 and not after['stop_reason'] and after['falls']<=before['falls']
                and after['posture_cost']<before['posture_cost'] and info['neutral_action_mean_abs_after']<.1)
        report['applied']=passed
        output=Path('soveris_results/stance_weight_calibration.json')
        output.write_text(json.dumps(report,indent=2),encoding='utf-8')
        if not passed:raise RuntimeError('Pose check failed; original checkpoint remains active: '+json.dumps(after))
        changed=np.flatnonzero(mask)
        t.theta=candidate
        # A deliberate new prior must not be clipped back towards the old tail pose.
        t.anchor[changed]=candidate[changed];t.m[changed]=0;t.v[changed]=0
        t.save();t.status_update(state='stopped',stage='stance readout calibrated; ready to resume')
        print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
