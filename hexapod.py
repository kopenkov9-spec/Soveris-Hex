"""SKYRUN Motion: six-legged physical robot and compact neural controller."""
import os, sys
if __name__=='__main__':sys.modules.setdefault('hexapod',sys.modules[__name__])
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import argparse, math, time, json, csv, shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import decision_head
_cuda_runtime=None
BACKEND=os.environ.get('SKYRUN_BACKEND','bullet').lower()
if BACKEND=='mujoco':
    import mujoco
elif BACKEND!='bullet': raise ValueError('SKYRUN_BACKEND must be bullet or mujoco')

ROOT = Path(__file__).resolve().parent
RUN = ROOT / ('runs_bullet' if BACKEND=='bullet' else 'runs')
STARTER=ROOT/('bullet_starter_policy.npz' if BACKEND=='bullet' else 'starter_policy.npz')
STARTER_HISTORY=ROOT/('bullet_training_history.csv' if BACKEND=='bullet' else 'training_history.csv')
DT = .02
GAIT_HZ = 1.55
SUBSTEPS = 8
L1, L2, COXA = .16, .22, .065
NAV_JOINT_MIN = np.array([-1.35, -1.8, .12])
NAV_JOINT_MAX = np.array([1.35, 1.1, math.radians(160.)])
ANGLES = np.deg2rad([45, 90, 135, -45, -90, -135])
LEG_DIRECTIONS = np.column_stack((np.cos(ANGLES),np.sin(ANGLES)))
from leg_control import HIP_OFFSETS as HIP
GROUP = np.array([0,1,0,1,0,1])
OBS, HIDDEN, DEEP, ACT = 65, 512, 384, 18
# 18 joint corrections plus forward, strafe and body-yaw commands.
OUT=ACT+3
# Flat checkpoint layout: first layer, direct head, deep residual branch, bias.
B1=OBS*HIDDEN
SKIP=B1+HIDDEN
W2=SKIP+HIDDEN*OUT
B2=W2+HIDDEN*DEEP
HEAD=B2+DEEP
BIAS=HEAD+DEEP*OUT
PARAMS=BIAS+OUT
ARCH_VERSION=4
NAV_ARCH_VERSION=5  # same storage, different computation in the three navigation columns
POSTURE_MODES=('navigation','recovery')
STEREO_CONTRACT='stereo_motion_goal_v2'
def reward_version(mode):
    return {'navigation':13,'recovery':2,'adventure':3}.get(mode,1)

def history_filename(mode):
    return {'navigation':'history_navigation_actions_v4.csv','recovery':'history_recovery_v2.csv',
            'adventure':'history_reward_v3.csv'}.get(mode,'history.csv')
RECOVERY_STARTER=ROOT/'recovery_starter.npz'
SAMPLE = np.array([[.25,0],[.45,0],[.45,.25],[.45,-.25],[.7,0],[.7,.25],[.7,-.25]])

def terrain(seed, level):
    rng = np.random.default_rng(seed)
    blocks = []  # x, y, half width x/y, height, pitch
    if level:
        for i in range(18):
            x = .68 + .34*i
            for y in (-.45,0,.45):
                h = rng.uniform(.005, .025 + .018*level)
                if level >= 2 and i % 4 == 2: h += .015*level
                if level >= 3 and i % 5 == 3: h += .02*level
                blocks.append((x+rng.uniform(-.022,.022),y,.169,.219,h,0))
        if level >= 2:
            for _ in range(20):
                blocks.append((rng.uniform(.8,6),rng.uniform(-.58,.58),rng.uniform(.035,.09),rng.uniform(.045,.1),rng.uniform(.035,.026*level+.04),0))
        if level >= 3:
            blocks.append((3.5,0,.37,.68,.11,.15))
    return np.array(blocks, dtype=float).reshape(-1,6)

def xml(blocks):
    ground = ['<geom name="ground" type="plane" size="0 0 .1" rgba=".18 .23 .24 1"/>']
    for i,(x,y,sx,sy,h,ang) in enumerate(blocks):
        ground.append(f'<geom name="rock{i}" type="box" pos="{x} {y} {h/2}" size="{sx} {sy} {h/2}" euler="0 {ang} 0" rgba="{.24 + h} {.34+h} .31 1"/>')
    legs=[]; motors=[]; sensors=[]
    for i, ((x,y),angle) in enumerate(zip(HIP,ANGLES)):
        color='.16 .66 .83 1' if GROUP[i]==0 else '.95 .56 .19 1'
        legs.append(f'''<body name="coxa{i}" pos="{x} {y} 0" euler="0 0 {angle}">
          <joint name="yaw{i}" axis="0 0 1" range="-.85 .85"/>
          <geom type="capsule" fromto="0 0 0 {COXA} 0 0" size=".026" rgba="{color}" density="650"/>
          <body name="femur{i}" pos="{COXA} 0 0">
            <joint name="hip{i}" axis="0 1 0" range="-1.5 1.1"/>
            <geom type="capsule" fromto="0 0 0 {L1} 0 0" size=".023" rgba="{color}" density="650"/>
            <body name="tibia{i}" pos="{L1} 0 0">
              <joint name="knee{i}" axis="0 1 0" range=".15 2.35"/>
              <geom type="capsule" fromto="0 0 0 {L2} 0 0" size=".018" rgba="{color}" density="650"/>
              <geom name="foot{i}" type="sphere" pos="{L2} 0 0" size=".027" rgba=".9 .9 .94 1" density="650" friction="1.4 .02 .002"/>
              <site name="touch{i}" type="sphere" pos="{L2} 0 0" size=".033" rgba="0 0 0 0"/>
            </body></body></body>''')
        for joint in ('yaw','hip','knee'):
            motors.append(f'<position name="{joint}{i}" joint="{joint}{i}" kp="32" kv="1.6" forcerange="-5 5"/>')
        sensors.append(f'<touch name="contact{i}" site="touch{i}"/>')
    return f'''<mujoco model="Skyrun Hexapod"><compiler angle="radian" autolimits="true"/>
      <option timestep="{DT/SUBSTEPS}" integrator="implicitfast" gravity="0 0 -9.81"/>
      <visual><global azimuth="135" elevation="-25"/><quality shadowsize="2048"/></visual>
      <default><joint damping=".25" armature=".013"/><geom friction="1 .01 .001" condim="3" solref=".015 1"/></default>
      <worldbody><light pos="0 -2 5" dir="0 0 -1" diffuse=".85 .85 .85"/>{''.join(ground)}
        <body name="body" pos="0 0 .27"><freejoint/><geom name="shell" type="box" size=".18 .115 .055" density="540" rgba=".12 .19 .23 1"/>
        <geom type="sphere" pos=".17 0 .035" size=".04" rgba=".3 .9 .8 1" density="200" contype="0" conaffinity="0"/>{''.join(legs)}</body>
      </worldbody><actuator>{''.join(motors)}</actuator><sensor>{''.join(sensors)}</sensor></mujoco>'''

def gait(phase, residual=None, travel=(1.,0.), turn=0., *, leg_phases=None, mobility=None,activity=1.):
    p = (phase + GROUP*.5) % 1 if leg_phases is None else leg_phases
    swing = p >= .58
    a = np.where(swing, (p-.58)/.42, p/.58)
    lift = activity*np.where(swing, np.sin(np.pi*a), 0.)
    extra = 0. if mobility is None else mobility
    stroke = np.where(swing, -1+2*a, 1-2*a)*(.075+.015*extra)
    dz = (.095+.040*extra)*lift
    # Feet are moved in body coordinates, then transformed into each leg frame.
    # Each planted foot moves opposite to the desired body translation and
    # tangentially to rotation. Normalizing keeps combined strides reachable.
    vx=travel[0]-turn*np.sin(ANGLES)
    vy=travel[1]+turn*np.cos(ANGLES)
    magnitude=max(1.,float(np.max(np.hypot(vx,vy))))
    radius = .29-.025*extra*lift**2
    x = radius*np.cos(ANGLES) + stroke*vx/magnitude
    y = radius*np.sin(ANGLES) + stroke*vy/magnitude
    z = -.235 + dz
    if residual is not None:
        r = residual.reshape(6,3)
        x += .065*r[:,0]; y += .065*r[:,1]; z += .075*r[:,2]
    return inverse_kinematics(x,y,z,navigation=mobility is not None)

def stance(z,dx=0.,dy=0.):
    return inverse_kinematics(.26*np.cos(ANGLES)+dx,.26*np.sin(ANGLES)+dy,np.full(6,z))

def inverse_kinematics(x,y,z,*,navigation=False):
    lx = x*np.cos(ANGLES)+y*np.sin(ANGLES)
    ly = -x*np.sin(ANGLES)+y*np.cos(ANGLES)
    yaw = np.arctan2(ly,lx)
    r = np.maximum(.025,np.hypot(lx,ly)-COXA)
    knee = np.arccos(np.clip((r*r+z*z-L1*L1-L2*L2)/(2*L1*L2),-.99,.99))
    hip = np.arctan2(-z,r)-np.arctan2(L2*np.sin(knee),L1+L2*np.cos(knee))
    q = np.column_stack([yaw,hip,knee])
    if navigation:return np.clip(q,NAV_JOINT_MIN,NAV_JOINT_MAX).ravel()
    return np.clip(q,[-.85,-1.5,.15],[.85,1.1,2.35]).ravel()

def init_policy(seed=7,mode=None):
    rng=np.random.default_rng(seed)
    w=np.zeros(PARAMS,dtype=np.float32)
    w[:B1]=rng.normal(0,.15,B1)
    w[W2:B2]=rng.normal(0,1/math.sqrt(HIDDEN),HIDDEN*DEEP)
    # The two output heads start at zero. The gait scaffold is unchanged.
    return with_navigation_decisions(w) if mode=='navigation' else w

def with_navigation_decisions(w):
    w=w.copy()
    decision_head.initialise(w[SKIP:W2].reshape(HIDDEN,OUT)[:,ACT:],
                             w[HEAD:BIAS].reshape(DEEP,OUT)[:,ACT:],w[BIAS+ACT:])
    return w

def policy(obs,w,full=False,*,navigation=False):
    if _cuda_runtime is not None:return _cuda_runtime.policy(obs,w,full,navigation=navigation)
    z=np.tanh(obs@w[:B1].reshape(OBS,HIDDEN)+w[B1:SKIP])
    deep=np.tanh(z@w[W2:B2].reshape(HIDDEN,DEEP)+w[B2:HEAD])
    skip=w[SKIP:W2].reshape(HIDDEN,OUT); head=w[HEAD:BIAS].reshape(DEEP,OUT)
    if navigation and full:
        return decision_head.commands(np,z,deep,skip,head,w[BIAS:],decision_head.features(obs))
    out=np.tanh(z@skip+deep@head+w[BIAS:])
    return out if full else out[:ACT]

def mutation_scale(mode=None):
    """Normalize mutation by input fan-in to avoid saturating the wider heads."""
    scale=np.ones(PARAMS,dtype=np.float32)
    scale[SKIP:W2]=math.sqrt(64/HIDDEN)
    scale[W2:B2]=math.sqrt(64/HIDDEN)
    scale[HEAD:BIAS]=math.sqrt(64/DEEP)
    if mode=='navigation':
        # Keep hundreds of simultaneous context mutations from drowning the local branch.
        nav=scale[SKIP:W2].reshape(HIDDEN,OUT)[:,ACT:]
        nav[:decision_head.ROWS]=1.
        nav[decision_head.ROWS:]=1/math.sqrt(HIDDEN-decision_head.ROWS)
        nav[decision_head.TIMING_ROWS]=.20
        scale[HEAD:BIAS].reshape(DEEP,OUT)[:,ACT:]=1/math.sqrt(DEEP)
    return scale

class World:
    def __init__(self,seed,level,mode='residual'):
        self.blocks=terrain(seed,level); self.mode=mode
        self.model=mujoco.MjModel.from_xml_string(xml(self.blocks)); self.d=mujoco.MjData(self.model)
        self.bodyid=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,'body')
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model,self.d)
        self.d.qpos[:3]=[0,0,.27]; self.d.qpos[3:7]=[1,0,0,0]
        self.d.qpos[7:]=gait(0); self.d.ctrl[:]=self.d.qpos[7:]
        for _ in range(120): mujoco.mj_step(self.model,self.d)
        self.phase=0.; self.prev=np.zeros(ACT); self.n=0; self.reward=0.; self.start=self.d.qpos[0]

    def heights(self):
        rot=self.d.xmat[self.bodyid].reshape(3,3)
        pos=SAMPLE @ rot[:2,:2].T+self.d.qpos[:2]
        if not len(self.blocks): return np.zeros(7)
        b=self.blocks
        mask=(np.abs(pos[:,None,0]-b[:,0])<=b[:,2]) & (np.abs(pos[:,None,1]-b[:,1])<=b[:,3])
        return np.max(np.where(mask,b[:,4],0),axis=1)*6

    def observation(self):
        d=self.d; mat=d.xmat[self.bodyid].reshape(3,3)
        return np.clip(np.concatenate([mat[2,:],mat.T@d.qvel[:3],d.qvel[3:6]*.3,
          [d.qpos[2]*3,math.sin(2*math.pi*self.phase),math.cos(2*math.pi*self.phase)],
          d.qpos[7:],d.qvel[6:]*.12,np.tanh(d.sensordata*.05),self.heights(),[mat[0,0],mat[1,0],d.qpos[1],1.]]),-4,4).astype(np.float32)

    def step(self,w):
        d=self.d; x0=d.qpos[0]
        a=policy(self.observation(),w)
        if self.mode=='residual': target=gait(self.phase,a)
        else: target=gait(0)*0 + np.tile([0,-.15,1.25],6) + a*np.tile([.8,1,1.05],6)
        limits=np.tile([[-.85,.85],[-1.5,1.1],[.15,2.35]],(6,1))
        d.ctrl[:]=np.clip(target,limits[:,0],limits[:,1]); self.phase=(self.phase+DT*1.55)%1
        for _ in range(SUBSTEPS): mujoco.mj_step(self.model,d)
        up=d.xmat[self.bodyid].reshape(3,3)[2,2]
        progress=d.qpos[0]-x0
        energy=np.mean(np.abs(d.qfrc_actuator[6:]*d.qvel[6:]))
        r=progress*12 + .018*up - .022*abs(d.qpos[1]) - .002*energy - .012*np.mean((a-self.prev)**2)
        self.prev=a; self.n+=1
        done=(not np.isfinite(d.qpos).all() or up<.35 or d.qpos[2]<.105 or abs(d.qpos[1])>1.25 or d.qpos[0]>6.5)
        if done and d.qpos[0]<=6.5: r-=3
        self.reward+=r
        return done

    def episode(self,w,steps):
        self.reset()
        for _ in range(steps):
            if self.step(w): break
        return self.reward, float(self.d.qpos[0]-self.start), self.n

if BACKEND=='bullet':
    from bullet_backend import BulletHexapod
    from navigation import NavigationWorld
    def World(seed,level,mode='residual',*,defer_reset=False):
        return (NavigationWorld if mode=='navigation' else BulletHexapod)(seed,level,mode,defer_reset=defer_reset)
_cache={}

def clear_world_cache():
    for world in _cache.values():
        if hasattr(world,'close'):world.close()
    _cache.clear()

def stop_requested():
    value=os.environ.get('SKYRUN_STOP_FILE')
    return bool(value and Path(value).exists())
def evaluate(job,initial_bearing=None):
    w,seed,level,steps,mode=job
    if stop_requested():return (0.,0.,0,0,0) if mode in ('navigation','adventure') else (0.,0.,0)
    key=(seed,level,mode)
    if key not in _cache:
        clear_world_cache() # One physical world per process, with explicit native cleanup.
        # episode() resets the complete Bullet world, including its initial goal.
        _cache[key]=World(seed,level,mode,defer_reset=True) if BACKEND=='bullet' else World(seed,level,mode)
    if initial_bearing is not None:return _cache[key].episode(w,steps,initial_bearing=initial_bearing)
    return _cache[key].episode(w,steps)

def evaluation_counts(mode):
    """Number of terrain episodes per candidate and per validation."""
    if mode=='recovery':return 2,8
    if mode in ('adventure','navigation'):return 2,4
    return 1,2

def evaluate_candidate(job):
    w,seed,level,steps,mode=job
    if evaluation_counts(mode)[0]==1: return evaluate(job)
    if mode=='navigation':
        # All candidates face the same pair; a constant heading cannot solve both.
        bearing=np.random.default_rng(seed+17011).uniform(-math.pi,math.pi)
        scores=[evaluate(job,bearing),evaluate((w,seed+1,level,steps,mode),bearing+math.pi)]
        return tuple(np.mean(scores,axis=0))
    # Both sides, not only the easiest direction of roll.
    return tuple(np.mean([evaluate(job),evaluate((w,seed+1,level,steps,mode))],axis=0))

def save(path,w,round_no,level,mode,score,history_row=None,training_state=None):
    if _cuda_runtime is not None:w=_cuda_runtime.xp.asnumpy(w)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp.npz')
    from actuators import MotorConfig
    record={} if history_row is None else {'history_row':json.dumps(history_row)}
    if training_state:record.update(training_state)
    if mode=='navigation':record.update(navigation_head=decision_head.VERSION,gait_contract=decision_head.GAIT_VERSION)
    arch=NAV_ARCH_VERSION if mode=='navigation' else ARCH_VERSION
    np.savez_compressed(tmp,weights=w,round=round_no,level=level,mode=mode,score=score,obs=OBS,hidden=HIDDEN,deep=DEEP,architecture=arch,actions=ACT,outputs=OUT,backend=BACKEND,reward_version=reward_version(mode),observation_contract=STEREO_CONTRACT if mode=='navigation' else 'legacy_v1',motor_config=MotorConfig.parse(os.environ.get('SKYRUN_MOTORS')).json(),**record)
    replace_file(tmp,path)

def replace_file(tmp,path):
    # Windows may briefly lock the file while the live viewer reads it.
    for attempt in range(20):
        try:
            os.replace(tmp,path); break
        except PermissionError:
            if attempt==19: raise
            time.sleep(.05)

def ensure_history(path,mode):
    if path.exists() and path.stat().st_size:return
    header=['round','level','mean_reward','selected_reward','distance_m','survival_steps','validation_reward','validation_distance_m']
    if mode=='navigation':header+=['goals','escapes','validation_goals','validation_escapes']
    if mode=='adventure':header+=['jumps','gaps','validation_jumps','validation_gaps']
    if mode in ('ppo','ppo_actions'):
        header=['round','level','mean_reward','distance_m','survival_steps','validation_reward','validation_distance_m',
                'goals','escapes','validation_goals','validation_escapes','samples','adam_steps']
        if mode=='ppo_actions':header+=['actions','validation_actions','rollbacks','validation_rollbacks']
    tmp=path.with_suffix('.tmp.csv')
    with tmp.open('w',newline='',encoding='utf8') as log:csv.writer(log).writerow(header)
    replace_file(tmp,path)

def publish_round(latest,history,row,prefix='round'):
    """Publish the numbered weights and CSV row from the committed checkpoint."""
    archive=latest.with_name(f'{prefix}_{row[0]:05d}.npz')
    if not archive.exists():
        tmp=archive.with_suffix('.tmp.npz')
        shutil.copyfile(latest,tmp)
        replace_file(tmp,archive)
    # Keep previous CSV bytes intact, including while Studio is polling or
    # if the process is killed. On resume the row can be replayed from latest.
    tmp=history.with_suffix('.tmp.csv')
    shutil.copyfile(history,tmp)
    with tmp.open('a',newline='',encoding='utf8') as log:
        csv.writer(log).writerow(row)
    replace_file(tmp,history)

def load(path):
    with np.load(path,allow_pickle=False) as f:
        w=f['weights']; mode=str(f['mode']); rnd=int(f['round']); level=int(f['level'])
        nav_head=str(f.get('navigation_head',''))
        if mode=='navigation' and nav_head not in ('','local_intent_v1','local_intent_v2',decision_head.VERSION):
            raise ValueError('Unsupported navigation decision head')
        if mode=='navigation' and str(f.get('gait_contract','')) not in ('','independent_phase_v1','independent_phase_v2','independent_phase_v3','coupled_phase_v4',decision_head.GAIT_VERSION):
            raise ValueError('Unsupported navigation gait contract')
        if mode=='navigation' and str(f.get('observation_contract','')) not in ('sensor_goal_v1','stereo_goal_v1',STEREO_CONTRACT):
            raise ValueError('Navigation checkpoint has an incompatible sensor contract')
        source=str(f['backend']) if 'backend' in f else 'mujoco'
        if source!=BACKEND: raise ValueError(f'Checkpoint belongs to {source}, current backend is {BACKEND}')
        width=int(f['hidden']) if 'hidden' in f else 32
        depth=int(f['deep']) if 'deep' in f else 0
        if 'obs' in f and int(f['obs'])!=OBS:raise ValueError('Incompatible observation size')
        if 'actions' in f and int(f['actions'])!=ACT:raise ValueError('Incompatible action size')
        if depth==0:
            if width not in (32,64,128) or w.shape!=(OBS*width+width+width*ACT+ACT,): raise ValueError('Unsupported old architecture')
            # Exact migration: the legacy network is embedded in the direct
            # head. All extra output weights are zero, but extra features
            # and the second layer are nonzero and can be learned immediately.
            expanded=init_policy(2468); k=OBS*width; j=k+width; t=j+width*ACT
            expanded[:B1].reshape(OBS,HIDDEN)[:,:width]=w[:k].reshape(OBS,width)
            expanded[B1:SKIP][:width]=w[k:j]
            expanded[SKIP:W2].reshape(HIDDEN,OUT)[:width,:ACT]=w[j:t].reshape(width,ACT)
            expanded[BIAS:BIAS+ACT]=w[t:]; w=expanded
        elif width==HIDDEN and depth==DEEP and 'architecture' in f and int(f['architecture'])==3:
            old_w2=SKIP+HIDDEN*ACT; old_b2=old_w2+HIDDEN*DEEP
            old_head=old_b2+DEEP; old_bias=old_head+DEEP*ACT
            if w.shape!=(old_bias+ACT,):raise ValueError('Invalid v3 checkpoint')
            expanded=np.zeros(PARAMS,dtype=np.float32)
            expanded[:SKIP]=w[:SKIP]
            expanded[SKIP:W2].reshape(HIDDEN,OUT)[:,:ACT]=w[SKIP:old_w2].reshape(HIDDEN,ACT)
            expanded[W2:HEAD]=w[old_w2:old_head]
            expanded[HEAD:BIAS].reshape(DEEP,OUT)[:,:ACT]=w[old_head:old_bias].reshape(DEEP,ACT)
            expanded[BIAS:BIAS+ACT]=w[old_bias:]; w=expanded
        elif width!=HIDDEN or depth!=DEEP or int(f.get('architecture',0))!=(NAV_ARCH_VERSION if mode=='navigation' and nav_head else ARCH_VERSION) or int(f.get('outputs',0))!=OUT:
            raise ValueError('Unsupported deep architecture')
    if w.shape!=(PARAMS,) or not np.all(np.isfinite(w)): raise ValueError('Incompatible policy weights')
    if mode=='navigation' and not nav_head:w=with_navigation_decisions(w)
    return w,mode,rnd,level

def train(args):
    global _cuda_runtime
    RUN.mkdir(exist_ok=True); out=RUN/args.name; out.mkdir(exist_ok=True)
    # OS releases the lock even if Studio has to kill the training process.
    with (out/'.train.lock').open('a+b') as lock:
        try:
            if os.name=='nt':
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f'Cannot lock training run {out}: {exc}') from exc
        try:
            train_locked(args,out)
        finally:
            clear_world_cache()
            if _cuda_runtime is not None:
                _cuda_runtime.source=None; _cuda_runtime.weights=None
                sys.modules['hexapod']._cuda_runtime=None
                _cuda_runtime=None
    print('Training stopped. All training workers have exited.',flush=True)

def train_locked(args,out):
    global _cuda_runtime
    requested_mode=args.mode
    if args.resume:
        with np.load(args.resume,allow_pickle=False) as saved:requested_mode=str(saved['mode'])
    if args.mode=='navigation' or requested_mode=='navigation':
        import ppo
        return ppo.train(args,out)
    mode=args.mode; w=init_policy(args.seed,mode); rnd=0
    if (out/'latest.npz').exists() and not args.resume: raise ValueError('Run already exists. Use --resume or a different --name.')
    if args.resume: w,mode,rnd,_=load(args.resume)
    if args.resume and (out/'latest.npz').exists() and Path(args.resume).resolve()!=(out/'latest.npz').resolve():
        with np.load(out/'latest.npz',allow_pickle=False) as current:
            if rnd<int(current['round']):
                raise ValueError('Resume this run from latest.npz or use a new --name to branch from another checkpoint.')
    if args.warm_start:
        if args.resume:raise ValueError('Use either resume or warm-start')
        w,source_mode,_,_=load(args.warm_start)
        if mode=='navigation' and source_mode!='navigation':w=with_navigation_decisions(w)
    if mode in ('adventure','navigation') and BACKEND!='bullet':raise ValueError('This mode requires Bullet')
    configure_motors(args.motors,args.resume)
    if args.stop_file:os.environ['SKYRUN_STOP_FILE']=str(args.stop_file.resolve())
    else:os.environ.pop('SKYRUN_STOP_FILE',None)
    rng=np.random.default_rng(args.seed+rnd); steps=int(args.seconds/DT); scales=mutation_scale(mode)
    if args.population<4 or args.population%2: raise ValueError('population must be even and >=4')
    if args.workers<1: raise ValueError('workers must be >=1')
    if args.rounds<1 or steps<1 or args.stage<1: raise ValueError('rounds, seconds and stage must be positive')
    from cuda_training import CudaRuntime,CudaPhysicsPool,SerialPool
    xp=np
    if args.device=='cuda':
        _cuda_runtime=CudaRuntime(); xp=_cuda_runtime.xp
        # bullet_backend imports hexapod by name even when this file is __main__.
        import hexapod as policy_module
        policy_module._cuda_runtime=_cuda_runtime
        w=xp.asarray(w); scales=xp.asarray(scales)
        rng=xp.random.RandomState(args.seed+rnd)
        print(f'CUDA: {_cuda_runtime.name} | one GPU context | {args.workers} physics workers | CuPy pool cap 512 MiB',flush=True)
    if args.workers==1:executor=SerialPool()
    elif args.device=='cuda':executor=CudaPhysicsPool(_cuda_runtime,args.workers)
    else:executor=ProcessPoolExecutor(max_workers=args.workers,max_tasks_per_child=32)
    initial_level=min(args.level,rnd//args.stage) if args.curriculum else args.level
    if not (out/'latest.npz').exists(): save(out/'latest.npz',w,rnd,initial_level,mode,float('nan'))
    history=out/history_filename(mode)
    config_path=out/'session_config.json'
    config_path.write_text(json.dumps({'mode':mode,'device':args.device,'observation_contract':STEREO_CONTRACT if mode=='navigation' else 'legacy_v1','navigation_head':decision_head.VERSION if mode=='navigation' else None,'gait_contract':decision_head.GAIT_VERSION if mode=='navigation' else None,'reward_version':reward_version(mode),'motor_config':os.environ.get('SKYRUN_MOTORS'),'seed':args.seed,'seconds':args.seconds,'population':args.population,'workers':args.workers,'warm_start':str(args.warm_start) if args.warm_start else None},indent=2),encoding='utf8')
    print(f'SKYRUN MOTION | {PARAMS:,} parameters | {BACKEND} | {mode} | {args.workers} workers',flush=True)
    if mode=='navigation':print(f'Stereo RGB {STEREO_CONTRACT} | {decision_head.VERSION} | {decision_head.GAIT_VERSION} | reward {reward_version(mode)}',flush=True)
    latest=out/'latest.npz'
    ensure_history(history,mode)
    if args.resume and Path(args.resume).resolve()==latest.resolve():
        with np.load(latest,allow_pickle=False) as saved:
            saved_version=int(saved.get('reward_version',0))
            previous_history=history if saved_version==reward_version(mode) else None
            if mode=='navigation' and saved_version==7 and 'gait_contract' not in saved:
                previous_history=out/'history_navigation_decision_v1.csv'
            if mode=='navigation' and saved_version==5:
                previous_history=out/'history_navigation_v2.csv'
            if mode=='navigation' and saved_version==6 and str(saved['observation_contract'])=='sensor_goal_v1':
                previous_history=out/'history_navigation_v3.csv'
            if mode=='navigation' and saved_version==6 and str(saved['observation_contract'])=='stereo_goal_v1':
                previous_history=out/'history_navigation_stereo_v1.csv'
            if 'history_row' in saved and previous_history is not None:
                row=json.loads(str(saved['history_row']))
                ensure_history(previous_history,mode)
                with previous_history.open(newline='',encoding='utf8') as log:
                    recorded=any(r.get('round')==str(rnd) for r in csv.DictReader(log))
                if not recorded:publish_round(latest,previous_history,row)
    with executor as pool:
        best=-float('inf'); best_level=-1
        try:
            for g in range(rnd+1,rnd+args.rounds+1):
                round_start=time.perf_counter()
                if args.stop_file and args.stop_file.exists():
                    print('Stop requested. Checkpoint saved; shutting down worker processes.',flush=True); break
                level=min(args.level, (g-1)//args.stage) if args.curriculum else args.level
                if level!=best_level:
                    best=-float('inf'); best_level=level
                    filename=f'best_posture_v2_level{level}.npz' if mode in POSTURE_MODES else f'best_level{level}.npz'
                    if mode=='navigation':filename=f'best_phase_v1_reward{reward_version(mode)}_level{level}.npz'
                    best_path=out/filename
                    if best_path.exists():
                        with np.load(best_path,allow_pickle=False) as saved:
                            compatible=int(saved.get('reward_version',1))==reward_version(mode)
                            if mode=='navigation':compatible=compatible and str(saved.get('motor_config',''))==os.environ.get('SKYRUN_MOTORS','')
                            if compatible:best=float(saved['score'])
                seed=args.seed+4*(g%237) if mode in ('recovery','adventure','navigation') else args.seed+g%17
                eps=rng.standard_normal((args.population//2,PARAMS),dtype=np.float32)
                eps=xp.concatenate([eps,-eps]); eps*=scales[None,:]
                trials=xp.vstack([w[None,:],w[None,:]+args.sigma*eps])
                # The proposed update is also a candidate, evaluated after ranking.
                candidate_count=len(trials)+1
                print(f'TRAIN_PROGRESS {g} candidates 0 {candidate_count}',flush=True)
                scores=[]
                jobs=((p,seed,level,steps,mode) for p in trials)
                for score in pool.map(evaluate_candidate,jobs,chunksize=1):
                    if stop_requested():break
                    scores.append(score)
                    print(f'TRAIN_PROGRESS {g} candidates {len(scores)} {candidate_count}',flush=True)
                if stop_requested():break # Discard incomplete generation; latest stays intact.
                results=np.array(scores)
                # Rank-based antithetic evolution strategy, plus compare against best sampled candidate.
                rank=np.argsort(np.argsort(results[1:,0])); utilities=(rank/(len(rank)-1)-.5).astype(np.float32)
                proposed=(w+args.lr*(xp.asarray(utilities)@eps)/len(utilities)).astype(np.float32)
                pr,=pool.map(evaluate_candidate,[(proposed,seed,level,steps,mode)])
                k=int(np.argmax(results[:,0])); selected=results[k]
                if stop_requested():break
                print(f'TRAIN_PROGRESS {g} candidates {candidate_count} {candidate_count}',flush=True)
                if pr[0]>selected[0]: w=proposed; selected=np.array(pr)
                else: w=trials[k].copy()
                # Fixed held-out terrains, different from the training seed range.
                _,validation_count=evaluation_counts(mode)
                print(f'TRAIN_PROGRESS {g} validation 0 {validation_count}',flush=True)
                validation_scores=[]
                jobs=((w,args.seed+1001+i,level,steps,mode) for i in range(validation_count))
                for score in pool.map(evaluate,jobs,chunksize=1):
                    if stop_requested():break
                    validation_scores.append(score)
                    print(f'TRAIN_PROGRESS {g} validation {len(validation_scores)} {validation_count}',flush=True)
                if stop_requested():break
                val=np.mean(validation_scores,axis=0)
                row=[g,level,float(results[1:,0].mean()),*selected[:3].tolist(),*val[:2].tolist()]
                if mode in ('adventure','navigation'):row.extend([*selected[3:].tolist(),*val[3:].tolist()])
                save(latest,w,g,level,mode,float(val[0]),history_row=row)
                publish_round(latest,history,row)
                if val[0]>best:
                    best=val[0]; save(best_path,w,g,level,mode,best)
                metric=f'recovery {selected[1]:.0%} | validation {val[0]:.2f} / {val[1]:.0%}' if mode=='recovery' else f'walked {selected[1]:5.2f} m | validation {val[0]:7.2f} / {val[1]:5.2f} m'
                if mode=='adventure':metric+=f' | val jumps {val[3]:.2f} | val gaps {val[4]:.2f}'
                if mode=='navigation':metric=f'goal progress {selected[1]:+.2f} m | validation {val[0]:.2f} / {val[1]:+.2f} m | val goals {val[3]:.2f} | val escapes {val[4]:.2f}'
                print(f'Round {g:04d} | terrain {level} | score {selected[0]:7.2f} | {metric} | {time.perf_counter()-round_start:.1f} s/round',flush=True)
                if args.stop_file and args.stop_file.exists():
                    print('Stop requested. Checkpoint saved; shutting down worker processes.',flush=True); break
        except KeyboardInterrupt: print('\nStopped. Last completed round is saved.',flush=True)

def demo(args):
    mode=args.mode; w=init_policy(args.seed,mode)
    if args.model and args.model.exists(): w,mode,_,_=load(args.model)
    elif args.model and not args.watch: raise FileNotFoundError(args.model)
    configure_motors(args.motors,args.model)
    if mode=='adventure' and BACKEND!='bullet':raise ValueError('adventure requires Bullet')
    world=World(args.seed,args.level,mode)
    if args.headless:
        print('reward, distance_m, steps, jumps, gaps:' if mode=='adventure' else 'reward, distance_m, steps:',world.episode(w,int(args.seconds/DT))); return
    if BACKEND=='bullet':
        import motion_studio
        motion_studio.main(model_override=args.model,mode=mode,level=args.level,seed=args.seed,seconds=args.seconds); return
    import mujoco.viewer
    with mujoco.viewer.launch_passive(world.model,world.d) as viewer:
        viewer.cam.type=mujoco.mjtCamera.mjCAMERA_TRACKING; viewer.cam.trackbodyid=world.bodyid; viewer.cam.distance=1.8
        viewer.cam.elevation=-26; viewer.cam.azimuth=135
        while viewer.is_running():
            t=time.perf_counter()
            if world.step(w) or world.n>=int(args.seconds/DT):
                print(f'Run: {world.d.qpos[0]-world.start:.2f} m / score {world.reward:.2f}',flush=True)
                if args.watch and args.model and args.model.exists():
                    try:
                        w,world.mode,rnd,_=load(args.model); print(f'Watching checkpoint {rnd}',flush=True)
                    except (OSError,ValueError) as e: print(f'Checkpoint not ready: {e}',flush=True)
                world.reset()
            viewer.sync(); time.sleep(max(0,DT-(time.perf_counter()-t)))

def export(args):
    w,mode,rnd,level=load(args.model); maximum=float(np.max(np.abs(w))); scale=max(maximum/127,1e-9)
    q=np.rint(w/scale).clip(-127,127).astype(np.int8)
    path=Path(args.output); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text('#pragma once\n#include <stdint.h>\n'+f'#define SKYRUN_ARCHITECTURE {NAV_ARCH_VERSION if mode=="navigation" else ARCH_VERSION}\n#define SKYRUN_INDEPENDENT_LEG_PHASES {int(mode=="navigation")}\n#define SKYRUN_OBS {OBS}\n#define SKYRUN_HIDDEN {HIDDEN}\n#define SKYRUN_DEEP {DEEP}\n#define SKYRUN_ACTIONS {ACT}\n#define SKYRUN_OUTPUTS {OUT}\n#define SKYRUN_OFFSET_B1 {B1}\n#define SKYRUN_OFFSET_SKIP {SKIP}\n#define SKYRUN_OFFSET_W2 {W2}\n#define SKYRUN_OFFSET_B2 {B2}\n#define SKYRUN_OFFSET_HEAD {HEAD}\n#define SKYRUN_OFFSET_BIAS {BIAS}\n#define SKYRUN_MODE_{mode.upper()} 1\n#define SKYRUN_ROUND {rnd}\n#define SKYRUN_WEIGHT_SCALE {scale:.10e}f\n'+f'static const int8_t SKYRUN_WEIGHTS[{PARAMS}] = {{\n'+',\n'.join(','.join(map(str,q[i:i+24])) for i in range(0,len(q),24))+'\n};\n',encoding='utf8')
    mse=float(np.mean((w-q*scale)**2)); print(f'Exported {len(q)} int8 weights to {path}; weight MSE {mse:.8f}. Hardware control and quantized policy validation are still required.')

def configure_motors(value=None,checkpoint=None):
    from actuators import MotorConfig
    if value is None and checkpoint and checkpoint.exists():
        with np.load(checkpoint,allow_pickle=False) as saved:
            if 'motor_config' in saved:value=str(saved['motor_config'])
    os.environ['SKYRUN_MOTORS']=MotorConfig.parse(value).json()


def main():
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest='cmd',required=True)
    def common(p):
        p.add_argument('--seed',type=int,default=7); p.add_argument('--level',type=int,choices=range(5),default=2)
        p.add_argument('--mode',choices=['residual','scratch','recovery','adventure','navigation'],default='residual'); p.add_argument('--seconds',type=float,default=6)
        p.add_argument('--motors',help='JSON motor configuration in SI units')
    p=sub.add_parser('train'); common(p); p.add_argument('--rounds',type=int,default=150); p.add_argument('--population',type=int,default=16)
    p.add_argument('--actions',type=int,default=4,help='Navigation successes before deterministic validation')
    p.add_argument('--workers',type=int,default=1); p.add_argument('--device',choices=['cuda','cpu'],default='cuda'); p.add_argument('--sigma',type=float,default=.055); p.add_argument('--lr',type=float,default=.08)
    p.add_argument('--name',default='hexapod'); p.add_argument('--resume',type=Path); p.add_argument('--warm-start',type=Path); p.add_argument('--curriculum',action='store_true'); p.add_argument('--stage',type=int,default=35); p.add_argument('--stop-file',type=Path); p.set_defaults(fn=train)
    p=sub.add_parser('demo'); common(p); p.add_argument('--model',type=Path); p.add_argument('--headless',action='store_true'); p.add_argument('--watch',action='store_true'); p.set_defaults(fn=demo)
    p=sub.add_parser('export'); p.add_argument('--model',type=Path,required=True); p.add_argument('--output',default='skyrun_weights.h'); p.set_defaults(fn=export)
    args=parser.parse_args(); args.fn(args)

if __name__=='__main__': main()
