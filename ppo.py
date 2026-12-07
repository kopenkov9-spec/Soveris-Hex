"""On-policy clipped PPO for the navigation actor. NumPy/CuPy, FP32, no extra runtime."""
import csv
import json
import os
import shutil
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import decision_head as head
from body_balance import payload_key
from demonstrations import DemoReplay,KNEES,FORMAT as DEMO_FORMAT
import hexapod as h


ALGORITHM = 'ppo_v1'
PHYSICS_VERSION = 2
BLOCK_STEPS = 128
DEFAULT_ACTIONS = 4
EPOCHS, BATCH = 4, 128
GAMMA, LAMBDA, CLIP = .998, .985, .20
SIGMA = np.array([.32]*18 + [.38,.40,.48] + [.18]*6, dtype=np.float32)
VALUE_WIDTH = 64
VALUE_SIZE = (h.OBS+1)*VALUE_WIDTH + VALUE_WIDTH + 1
FOOT_DISCOUNT = .85
FOOT_LOSS_WEIGHT = .30


class Rollout(NamedTuple):
    obs: np.ndarray
    local: np.ndarray
    feet: np.ndarray
    latent: np.ndarray
    masks: np.ndarray
    old: np.ndarray
    rewards: np.ndarray
    foot_logp: np.ndarray
    foot_rewards: np.ndarray
    last: np.ndarray
    done: bool
    metrics: tuple
    choices: np.ndarray | None=None
    maneuver_bias: np.ndarray | None=None


def leg_logp(terms):
    """Joint log likelihood of the three motors and clock for each foot."""
    return terms[..., :18].reshape(terms.shape[:-1]+(6,3)).sum(axis=-1)+terms[..., 21:]


def foot_advantages(rewards, enabled):
    # Short local return, in points. Fixed scaling keeps an idle episode neutral.
    result=np.empty_like(rewards)
    following=np.zeros(6,np.float32)
    for i in reversed(range(len(rewards))):
        following=enabled[i]*(rewards[i]+FOOT_DISCOUNT*following)
        result[i]=following
    return np.clip(result/.08,-1.,1.)


def first_nonfinite(value, path='$'):
    """Identify a bad physical state instead of hiding it in serialized JSON."""
    if isinstance(value, dict):
        for key, child in value.items():
            bad = first_nonfinite(child, f'{path}.{key}')
            if bad is not None:
                return bad
    elif isinstance(value, (list, tuple)):
        for i, child in enumerate(value):
            bad = first_nonfinite(child, f'{path}[{i}]')
            if bad is not None:
                return bad
    elif isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return path
    return None


def encode_course_state(courses):
    """Require finite snapshots, providing a useful location on failure."""
    path = first_nonfinite(courses)
    if path is not None:
        raise FloatingPointError(
            f'Non-finite value in navigation snapshot at {path}; '
            'check contact anchors / physics. Training state was NOT saved.')
    return json.dumps(courses, separators=(',', ':'), allow_nan=False).encode('utf8')


def host(array):
    return array.get() if hasattr(array,'get') else np.asarray(array)


def actor_views(w):
    return (w[:h.B1].reshape(h.OBS,h.HIDDEN), w[h.B1:h.SKIP],
            w[h.SKIP:h.W2].reshape(h.HIDDEN,h.OUT), w[h.W2:h.B2].reshape(h.HIDDEN,h.DEEP),
            w[h.B2:h.HEAD], w[h.HEAD:h.BIAS].reshape(h.DEEP,h.OUT), w[h.BIAS:])


def walking_probe(weights,seed,offset):
    """Two seconds of actual gait: approach and number of legs that unloaded and replanted."""
    world=h.World(seed,0,'navigation')
    try:
        world.set_goal(world.d.qpos[:3]+np.array(offset))
        goal=world.target[:2].copy()
        starting_distance=np.linalg.norm(goal-world.d.qpos[:2])
        air=np.zeros(6,int); stance=np.zeros(6,int)
        swung=np.zeros(6,bool); replanted=np.zeros(6,bool)
        for _ in range(100):
            if h.stop_requested():return None
            if world.step(weights):break
            loaded=world.foot_load>1e-6
            air=np.where(loaded,0,air+1); stance=np.where(loaded,stance+1,0)
            swung|=air>=3
            replanted|=swung & (stance>=2) & (world.foot_slip<.10)
        return starting_distance-np.linalg.norm(goal-world.d.qpos[:2]),int(replanted.sum()),world.falls
    finally:world.close()


def bootstrap_walking(weights):
    # Restore a useful starting stride only if physical trials verify the change.
    # The adjustment is made once to the readouts. Subsequent PPO updates retain full authority.
    cases=((3001,(1.,0.,0.)),(3002,(.9,.35,0.)))
    before=[walking_probe(weights,*case) for case in cases]
    if any(v is None for v in before) or all(d>.06 and legs>=4 and not falls for d,legs,falls in before):
        return weights
    candidate=weights.copy()
    _,_,skip,_,_,deep,bias=actor_views(candidate)
    skip[:,:h.ACT]*=.005; deep[:,:h.ACT]*=.005; bias[:h.ACT]*=.005
    skip[head.TIMING_ROWS,h.ACT:]*=.025
    after=[walking_probe(candidate,*case) for case in cases]
    if any(v is None for v in after):return weights
    use=all(d>max(.015,old[0]) and legs>=max(4,old[1]) and not falls
            for old,(d,legs,falls) in zip(before,after))
    print(f'Проверка на походката (метри, крака с нова опора, падания): {before} -> {after}; корекция={use}',flush=True)
    return candidate if use else weights


def critic_views(w):
    return (w[:h.OBS*VALUE_WIDTH].reshape(h.OBS,VALUE_WIDTH),
            w[h.OBS*VALUE_WIDTH:-VALUE_WIDTH-1], w[-VALUE_WIDTH-1:-1], w[-1:])


def actor_forward(xp,w,obs,local_inputs,foot_inputs):
    first,b1,skip,second,b2,deep,b3=actor_views(w)
    z=xp.tanh(obs@first+b1)
    hidden=xp.tanh(z@second+b2)
    raw,local,context_slope=head.activations(xp,z,hidden,skip,deep,b3,local_inputs)
    commands=raw.copy()
    timing=skip[head.TIMING_ROWS,h.ACT:].reshape(6,9)
    clocks=4.*xp.sum(foot_inputs*timing,axis=2)
    return xp.concatenate((commands,clocks),axis=1),(z,hidden,raw,local,context_slope)


def actor_gradient(xp,w,obs,local_inputs,foot_inputs,cache,dmean):
    z,hidden,raw,local,context_slope=cache
    first,b1,skip,second,b2,deep,b3=actor_views(w)
    params=skip[:head.ROWS,-3:]
    grad=xp.empty_like(w)
    gfirst,gb1,gskip,gsecond,gb2,gdeep,gb3=actor_views(grad)
    delta=dmean[:,:h.OUT]*(1.-raw*raw)
    delta[:,:h.ACT]=dmean[:,:h.ACT]*(1.-xp.abs(raw[:,:h.ACT]))**2/head.JOINT_SCALE
    gb3[:]=delta.sum(axis=0)
    nav=delta[:,-3:].copy()
    delta[:,-3:]*=context_slope
    gskip[:]=z.T@delta
    local_delta=(nav@params[18:].T)*(1.-local*local)
    gskip[:16,-3:]=(local_inputs.T@local_delta).reshape(16,3)
    gskip[16:18,-3:]=local_delta.sum(axis=0).reshape(2,3)
    gskip[18:head.ROWS,-3:]=local.T@nav
    gskip[head.TIMING_ROWS,-3:]+=4.*xp.sum(dmean[:,h.OUT:,None]*foot_inputs,axis=0).reshape(18,3)
    gdeep[:]=hidden.T@delta
    dh=(delta@deep.T)*(1.-hidden*hidden)
    gb2[:]=dh.sum(axis=0)
    gsecond[:]=z.T@dh
    dz=delta@skip.T+dh@second.T
    dz[:,:head.ROWS]-=delta[:,-3:]@params.T
    dz*=1.-z*z
    gb1[:]=dz.sum(axis=0)
    gfirst[:]=obs.T@dz
    return grad


def values(xp,w,obs):
    first,bias,out,offset=critic_views(w)
    hidden=xp.tanh(obs@first+bias)
    return hidden@out+offset,hidden


def gae(rewards,v,bootstrap):
    advantage=np.empty_like(rewards)
    following=bootstrap
    running=0.
    for i in reversed(range(len(rewards))):
        running=rewards[i]+GAMMA*following-v[i]+GAMMA*LAMBDA*running
        advantage[i]=running
        following=v[i]
    return advantage


class CourseWorker:
    def __init__(self):
        self.course=None

    def close(self):
        if self.course is not None:self.course.world.close()
        self.course=None

    def __call__(self,job):
        from navigation_course import NavigationCourse
        w,seed,level,phase,saved=job
        if self.course is None:
            self.course=NavigationCourse(h.World(seed,level,'navigation'),saved)
        course=self.course
        world=course.world
        if seed!=world.seed:raise ValueError('Navigation stream changed worker')
        world.level=level
        if phase=='snapshot':return course.snapshot()
        def metrics():
            return np.array([world.reward,world.net_goal_progress,world.n,world.goals_reached,
                             world.edge_escapes,course.successes,course.rollbacks])
        before=metrics()
        segment=None
        if phase=='actions':
            segment=collect_segment(course,w,BLOCK_STEPS)
            if segment is None:return None
        else:
            for _ in range(BLOCK_STEPS):
                if h.stop_requested():return None
                course.step(w)
                if course.last_event:break
        return segment,metrics()-before


def collect_segment(course,w,steps):
    world=course.world
    rng=course.rng
    observations=np.empty((steps,h.OBS),np.float32)
    local=np.empty((steps,8),np.float32)
    feet=np.empty((steps,6,9),np.float32)
    latent=np.empty((steps,27),np.float32)
    masks=np.ones_like(latent)
    old=np.empty(steps,np.float32); rewards=np.empty_like(old)
    foot_rewards=np.empty((steps,6),np.float32)
    foot_logp=np.empty_like(foot_rewards)
    choices=np.full(steps,-1,dtype=np.int8)
    maneuver_bias=np.zeros((steps,4),dtype=np.float32)
    timing=host(actor_views(w)[2][head.TIMING_ROWS,-3:]).reshape(6,9)
    done=False; count=0
    for i in range(steps):
        if h.stop_requested():return None
        obs=world.policy_observation()
        observations[i]=obs; local[i]=head.features(obs)
        mean=h.policy(obs,w,full=True,navigation=True)
        noise=rng.standard_normal(27).astype(np.float32)
        latent[i,:21]=mean+SIGMA[:21]*noise[:21]
        action=np.clip(latent[i,:21],-1.,1.)
        choice,bias=world.choose_maneuver(mean,rng)
        maneuver_logp=0.
        if choice>=0:
            choices[i]=choice; maneuver_bias[i]=bias
            maneuver_logp=np.log(head.maneuver_probabilities(np,mean[KNEES],bias)[choice])
        if world.maneuver_votes(action):masks[i,KNEES]=0.
        feet[i]=head.timing_features(world.leg_phases,(world.d.sensordata>0).astype(float),
                                     h.LEG_DIRECTIONS@world.imu.up[:2],action[:18])
        latent[i,21:]=4.*(feet[i]*timing).sum(axis=1)+SIGMA[21:]*noise[21:]
        if world.recovering:masks[i,18:]=0.
        if world.stride_ticks:masks[i,18:21]=0.
        was_jumping=world.jump_stage
        was_rolling=world.roll_stage
        previous=world.reward
        done=course.step(w,command=action,phase_rates=np.clip(1.+latent[i,21:],0.,2.))
        if was_jumping or world.jump_stage:masks[i,21:]=0.
        if was_rolling or world.roll_stage:masks[i,18:]=0.
        terms=-.5*masks[i]*noise*noise  # fixed Gaussian normalization cancels in the ratio
        old[i]=terms.sum()+maneuver_logp
        foot_logp[i]=leg_logp(terms)
        foot_rewards[i]=world.footwork.last
        rewards[i]=world.reward-previous
        count=i+1
        if done or course.last_event:break
    last=np.zeros(h.OBS,np.float32) if done else world.policy_observation()
    buffers=(observations,local,feet,latent,masks,old,rewards,foot_logp,foot_rewards)
    return Rollout(*(a[:count] for a in buffers),last,done,(),choices[:count],maneuver_bias[:count])


class Learner:
    def __init__(self,xp,seed,checkpoint=None):
        self.xp=xp
        self.seed=seed
        rng=np.random.default_rng(seed)
        self.w=xp.asarray(h.init_policy(seed,'navigation'))
        self.v=xp.zeros(VALUE_SIZE,dtype=xp.float32)
        critic_views(self.v)[0][:]=xp.asarray(rng.normal(0,.12,(h.OBS,VALUE_WIDTH)).astype(np.float32))
        self.m=xp.zeros(h.PARAMS+VALUE_SIZE,dtype=xp.float32)
        self.s=xp.zeros_like(self.m)
        self.t=0
        if checkpoint:
            with np.load(checkpoint,allow_pickle=False) as data:
                if str(data.get('algorithm',''))!=ALGORITHM:
                    raise ValueError('Navigation PPO requires a PPO checkpoint or a new empty run.')
                for arr,key in ((self.w,'weights'),(self.v,'ppo_critic'),(self.m,'ppo_adam_m'),(self.s,'ppo_adam_v')):
                    stored=data[key]
                    if stored.shape!=arr.shape or not np.isfinite(stored).all():raise ValueError(f'Invalid {key}')
                    arr[:]=xp.asarray(stored)
                self.t=int(data['ppo_updates'])
                self.seed=int(data['ppo_seed'])

    def save(self,path,round_no,level,score,row=None,courses=None,partial=None):
        state=dict(algorithm=ALGORITHM,ppo_critic=host(self.v),ppo_adam_m=host(self.m),
                   ppo_adam_v=host(self.s),ppo_updates=self.t,ppo_seed=self.seed,
                   physics_version=PHYSICS_VERSION,payload_mode=payload_key(os.environ.get('SKYRUN_PAYLOAD','mixed')))
        if courses is not None:
            state['navigation_courses']=np.frombuffer(encode_course_state(courses),dtype=np.uint8)
        if partial is not None:state['partial_round']=json.dumps(partial,allow_nan=False)
        h.save(path,self.w,round_no,level,'navigation',score,history_row=row,training_state=state)

    def imitation_gradient(self,x,local,feet,targets):
        xp=self.xp
        means,cache=actor_forward(xp,self.w,x,local,feet)
        delta=xp.zeros_like(means)
        # Supervise only the six knee decisions the operator overrode.
        delta[:,KNEES]=.30*(means[:,KNEES]-targets)/targets.size
        return actor_gradient(xp,self.w,x,local,feet,cache,delta)

    def update(self,episodes,seed,demos=None):
        xp=self.xp
        arrays=[xp.asarray(np.concatenate(group)) for group in zip(*(ep[:6] for ep in episodes))]
        obs,local,feet,latent,masks,old=arrays
        baseline=host(values(xp,self.v,obs)[0])
        final=host(values(xp,self.v,xp.asarray(np.stack([ep.last for ep in episodes])))[0])
        foot_logp=xp.asarray(np.concatenate([ep.foot_logp for ep in episodes]))
        foot_adv=xp.asarray(np.concatenate([foot_advantages(ep.foot_rewards,ep.masks[:,21:]) for ep in episodes]))
        advantages=[]; pos=0
        for ep,bootstrap in zip(episodes,final):
            rewards=ep.rewards; end=pos+len(rewards)
            advantages.append(gae(rewards,baseline[pos:end],0. if ep.done else bootstrap))
            pos=end
        advantages=xp.asarray(np.concatenate(advantages))
        returns=advantages+xp.asarray(baseline)
        advantages=(advantages-advantages.mean())/(advantages.std()+1e-8)
        choices=np.concatenate([ep.choices if ep.choices is not None else np.full(len(ep.obs),-1) for ep in episodes])
        if np.any(choices>=0):
            option_bias=xp.asarray(np.concatenate([ep.maneuver_bias if ep.maneuver_bias is not None else np.zeros((len(ep.obs),4),np.float32) for ep in episodes]))
        sigma=xp.asarray(SIGMA)
        rng=np.random.default_rng(seed)
        example=demos.batch(rng) if demos is not None else None
        if example is not None:
            ex,targets=example
            demo_inputs=(xp.asarray(ex),xp.asarray(np.stack([head.features(o) for o in ex])),
                         xp.zeros((len(ex),6,9),dtype=xp.float32),xp.asarray(targets))
        for epoch in range(EPOCHS):
            order=rng.permutation(len(obs))
            for start in range(0,len(obs),BATCH):
                if h.stop_requested():return
                idx=order[start:start+BATCH]
                x,f,p=obs[idx],local[idx],feet[idx]
                means,cache=actor_forward(xp,self.w,x,f,p)
                diff=latent[idx]-means
                terms=-.5*masks[idx]*(diff/sigma)**2
                logp=terms.sum(axis=1)
                decisions=np.flatnonzero(choices[idx]>=0)
                if len(decisions):
                    selected=choices[idx[decisions]]
                    probs=head.maneuver_probabilities(xp,means[decisions,KNEES],option_bias[idx[decisions]])
                    row=xp.arange(len(decisions))
                    logp[decisions]+=xp.log(xp.maximum(probs[row,selected],1.e-30))
                logratio=logp-old[idx]
                ratio=xp.exp(xp.clip(logratio,-20.,20.))
                if epoch and float(xp.mean(ratio-1.-logratio))>.035:return
                adv=advantages[idx]
                active=xp.where(adv>=0,ratio<1.+CLIP,ratio>1.-CLIP)
                # Keep whole-body PPO and add a small clipped credit term to the
                # three joints and clock that controlled the corresponding foot.
                foot_ratio=xp.exp(xp.clip(leg_logp(terms)-foot_logp[idx],-20.,20.))
                local_adv=foot_adv[idx]
                foot_active=xp.where(local_adv>=0,foot_ratio<1.+CLIP,foot_ratio>1.-CLIP)
                local_grad=(-FOOT_LOSS_WEIGHT/6)*local_adv*foot_ratio*foot_active
                likelihood_grad=masks[idx]*diff/(sigma*sigma)/len(idx)
                loss_grad=(-adv*ratio*active)[:,None]*likelihood_grad
                if len(decisions):
                    score=-probs
                    score[row,selected]+=1.
                    loss_grad[decisions,KNEES]+=((-adv*ratio*active)[decisions,None]/len(idx))*(score@xp.asarray(head.MANEUVER_READOUT))
                loss_grad[:,:18]+=(local_grad[:,:,None]*likelihood_grad[:,:18].reshape(-1,6,3)).reshape(-1,18)
                loss_grad[:,21:]+=local_grad*likelihood_grad[:,21:]
                gw=actor_gradient(xp,self.w,x,f,p,cache,loss_grad)
                if example is not None:gw+=self.imitation_gradient(*demo_inputs)
                pred,hidden=values(xp,self.v,x)
                dv=xp.clip(pred-returns[idx],-1.,1.)/len(idx)  # Huber critic loss
                gv=xp.empty_like(self.v)
                g1,gb,g2,go=critic_views(gv)
                dh=dv[:,None]*critic_views(self.v)[2]*(1.-hidden*hidden)
                g1[:]=x.T@dh; gb[:]=dh.sum(axis=0); g2[:]=hidden.T@dv; go[:]=dv.sum()
                self.t+=1
                for params,grad,region,lr in ((self.w,gw,slice(0,h.PARAMS),.00025),
                                               (self.v,gv,slice(h.PARAMS,None),.001)):
                    grad*=xp.minimum(1.,.5/(xp.linalg.norm(grad)+1e-8))
                    m,s=self.m[region],self.s[region]
                    m*=.9; m+=.1*grad
                    s*=.999; s+=.001*grad*grad
                    params-=lr*(m/(1.-.9**self.t))/(xp.sqrt(s/(1.-.999**self.t))+1e-8)
        if not bool(xp.isfinite(self.w).all()):raise FloatingPointError('Non-finite PPO actor')


def write_config(out,device,workers,actions,seed):
    from navigation_course import ACTION_METRES,STALL_SECONDS
    from navigation import STRIDE_TICKS
    config=dict(algorithm=ALGORITHM,mode='navigation',device=device,workers=workers,
                actions=actions,seed=seed,validation='continuous_actions_v1',block_steps=BLOCK_STEPS,
                action_metres=ACTION_METRES,stall_seconds=STALL_SECONDS,
                clip=CLIP,gamma=GAMMA,gae_lambda=LAMBDA,epochs=EPOCHS,minibatch=BATCH,
                foot_discount=FOOT_DISCOUNT,foot_loss_weight=FOOT_LOSS_WEIGHT,
                stride_ticks=STRIDE_TICKS,partial_interval_seconds=20,
                control_contract=head.GAIT_VERSION,physics_version=PHYSICS_VERSION,
                balance_contract='world_level_body_cargo_v1',
                payload_mode=os.environ.get('SKYRUN_PAYLOAD','mixed'),
                manual_examples=DEMO_FORMAT,
                motor_config=os.environ['SKYRUN_MOTORS'],observation_contract=h.STEREO_CONTRACT,
                navigation_head=head.VERSION,gait_contract=head.GAIT_VERSION,reward_version=h.reward_version('navigation'))
    path=out/'session_config.json'
    tmp=path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(config,indent=2),encoding='utf8')
    h.replace_file(tmp,path)


def train(args,out):
    from cuda_training import CudaPhysicsPool,CudaRuntime,SerialPool
    if h.BACKEND!='bullet':raise ValueError('Navigation requires Bullet')
    if args.warm_start and args.resume:raise ValueError('Choose --resume or --warm-start, not both.')
    actions=getattr(args,'actions',DEFAULT_ACTIONS)
    if min(args.workers,args.rounds,args.stage,actions)<1:raise ValueError('Invalid PPO navigation settings')
    latest=out/'latest.npz'; history=out/h.history_filename('navigation')
    if latest.exists() and (not args.resume or Path(args.resume).resolve()!=latest.resolve()):
        raise ValueError('Resume this run from its latest.npz or choose a new empty run.')
    payload=payload_key(os.environ.get('SKYRUN_PAYLOAD','mixed'))
    h.configure_motors(args.motors,args.resume or args.warm_start)
    if args.stop_file:os.environ['SKYRUN_STOP_FILE']=str(args.stop_file.resolve())
    else:os.environ.pop('SKYRUN_STOP_FILE',None)
    runtime=CudaRuntime() if args.device=='cuda' else None
    h._cuda_runtime=runtime
    pool=SerialPool() if args.workers==1 else CudaPhysicsPool(runtime,args.workers)
    h.ensure_history(history,'ppo_actions')
    rnd=0
    saved_courses=[]
    if args.resume:
        with np.load(args.resume,allow_pickle=False) as data:
            rnd=int(data['round'])
            if 'history_row' in data and latest.exists():
                saved_version=int(data['reward_version'])
                action_history='navigation_courses' in data
                if action_history:
                    if saved_version>=13:saved_history=history
                    elif saved_version==12:saved_history=out/'history_navigation_actions_v3.csv'
                    else:saved_history=out/('history_navigation_actions_v2.csv' if saved_version>=9 else 'history_navigation_actions_v1.csv')
                else:saved_history=out/('history_navigation_ppo_v1.csv' if saved_version==7 else 'history_navigation_ppo_v2.csv')
                h.ensure_history(saved_history,'ppo_actions' if action_history else 'ppo')
                with saved_history.open(newline='',encoding='utf8') as log:
                    recorded=any(int(r['round'])==rnd for r in csv.DictReader(log))
                if not recorded:h.publish_round(latest,saved_history,json.loads(str(data['history_row'])),prefix='ppo_round')
    partial_path=out/'in_progress.npz'
    contract=[args.workers,actions,args.level,args.curriculum,args.stage,os.environ['SKYRUN_MOTORS'],head.VERSION,head.GAIT_VERSION,h.reward_version('navigation'),payload]
    restored=None
    source=args.resume
    if source and partial_path.exists():
        with np.load(partial_path,allow_pickle=False) as data:
            state=json.loads(str(data['partial_round']))
            current_parent=int(data['round'])==rnd and state['parent']==latest.stat().st_mtime_ns
            if current_parent:
                previous=list(state['contract'])
                if len(previous)==len(contract):previous[-1]=payload_key(previous[-1])
                if previous==contract and int(data.get('physics_version',0))==PHYSICS_VERSION:
                    restored=state
                else:
                    # Keep real optimizer progress when settings or the compatible
                    # joint readout changes. Never count old validation actions in the new trial.
                    archive=out/f'partial_round_{rnd:05d}_adam_{int(data["ppo_updates"]):08d}.npz'
                    if not archive.exists():
                        tmp=archive.with_suffix('.tmp.npz')
                        shutil.copyfile(partial_path,tmp); h.replace_file(tmp,archive)
                    print(f'Архивиран междинен запис с {int(data["ppo_updates"])} обновявания на Adam.',flush=True)
                source=partial_path
    actor_only=args.warm_start
    if source:
        with np.load(source,allow_pickle=False) as data:
            compatible_ppo=(str(data.get('algorithm',''))==ALGORITHM and
                            str(data.get('gait_contract',''))==head.GAIT_VERSION and
                            int(data.get('reward_version',-1))==h.reward_version('navigation'))
            compatible_world=(int(data.get('physics_version',0))==PHYSICS_VERSION and
                              str(data.get('payload_mode',''))==payload and
                              str(data.get('motor_config',''))==os.environ['SKYRUN_MOTORS'])
            if not compatible_ppo:
                actor_only=source; restored=None
            elif compatible_world and 'navigation_courses' in data:
                saved_courses=json.loads(data['navigation_courses'].tobytes())
            else:
                restored=None
                print('Нова физическа сцена за избраните настройки. Продължавам със записаните тегла и Adam.',flush=True)
        if actor_only:source=None
    learner=Learner(runtime.xp if runtime else np,args.seed,source)
    if actor_only:
        pretrained,source_mode,_,_=h.load(actor_only)
        if source_mode!='navigation':
            raise ValueError('Warm-start requires a navigation actor checkpoint')
        if pretrained.shape!=learner.w.shape:
            raise ValueError('Warm-start actor dimensions do not match')
        with np.load(actor_only,allow_pickle=False) as previous:
            if int(previous.get('reward_version',0))<13:
                pretrained=bootstrap_walking(pretrained)
        learner.w[:]=learner.xp.asarray(pretrained)
        # Do NOT import the old optimizer or physical course snapshots: action
        # semantics and reward function have changed. Fresh critic/Adam.
        print('Зареден е навигационният актьор. За новото управление започват нов критик и Adam.',flush=True)
    if not latest.exists():learner.save(latest,rnd,args.level,float('nan'))
    write_config(out,args.device,args.workers,actions,learner.seed)
    print(f'PPO | {args.device} | {args.workers} continuous worlds | {actions} actions before validation',flush=True)
    runner=CourseWorker()
    demos=DemoReplay(out/'manual_examples')
    seeds=[int(s) for s in np.random.SeedSequence(learner.seed).generate_state(args.workers)]
    for i,course in enumerate(saved_courses[:args.workers]):seeds[i]=course['seed']
    initial=(saved_courses+[None]*args.workers)[:args.workers]
    def wave(phase,level):
        jobs=[(None if phase=='snapshot' else learner.w,s,level,phase,state) for s,state in zip(seeds,initial)]
        results=list(pool.map(runner,jobs))
        initial[:]=[None]*args.workers
        return results
    from contextlib import closing
    with closing(runner),pool:
        for g in range(rnd+1,rnd+args.rounds+1):
            if h.stop_requested():break
            started=time.perf_counter()
            level=min(args.level,(g-1)//args.stage) if args.curriculum else args.level
            training=np.zeros(7); validation=np.zeros(7)
            need=actions; validating=False
            if restored:
                training=np.array(restored['training']); validation=np.array(restored['validation'])
                need=restored['need']; validating=restored['validating']; restored=None
            last_save=0.
            parent_stamp=latest.stat().st_mtime_ns
            print(f'TRAIN_PROGRESS {g} actions {int(training[5])} {need}',flush=True)
            while not h.stop_requested():
                phase='check' if validating else 'actions'
                results=wave(phase,level)
                if any(r is None for r in results) or h.stop_requested():return
                change=np.sum([r[1] for r in results],axis=0)
                if change[6]:print(f'Връщания до успешна точка: {int(change[6])}',flush=True)
                if validating:
                    validation+=change
                    if change[5]:
                        print(f'TRAIN_PROGRESS {g} check 1 1',flush=True)
                        break
                    if change[6]:
                        # Resume learning from the rollback. Frozen deterministic
                        # actions would otherwise replay the same failed approach.
                        validating=False; need=int(training[5])+actions
                        print(f'TRAIN_PROGRESS {g} actions {int(training[5])} {need}',flush=True)
                else:
                    training+=change
                    used=len(demos.used)
                    learner.update([r[0] for r in results],learner.seed+learner.t,demos)
                    if h.stop_requested():return
                    if len(demos.used)>used:print(f'Ръчни примери, използвани в тази тренировка: {len(demos.used)}',flush=True)
                    print(f'TRAIN_PROGRESS {g} actions {int(training[5])} {need}',flush=True)
                    if training[5]>=need:
                        validating=True
                        print(f'TRAIN_PROGRESS {g} check 0 1',flush=True)
                if time.monotonic()-last_save>=20:
                    courses=wave('snapshot',level)+saved_courses[args.workers:]
                    state=dict(contract=contract,parent=parent_stamp,training=training.tolist(),
                               validation=validation.tolist(),need=need,validating=validating)
                    learner.save(partial_path,g-1,level,float('nan'),courses=courses,partial=state)
                    print(f'TRAIN_POLICY {g} {learner.t}',flush=True)
                    last_save=time.monotonic()
            if h.stop_requested():break
            if not all(bool(learner.xp.isfinite(a).all()) for a in (learner.w,learner.v,learner.m,learner.s)):
                raise FloatingPointError('Non-finite PPO update')
            courses=wave('snapshot',level)+saved_courses[args.workers:]
            v=validation/args.workers
            reward,distance,survival,goals,escapes=(training[:5]/args.workers).tolist()
            row=[g,level,reward,distance,survival,*v[:2].tolist(),goals,escapes,*v[3:5].tolist(),
                 int(training[2]),learner.t,int(training[5]),int(validation[5]),int(training[6]),int(validation[6])]
            learner.save(latest,g,level,float(v[0]),row,courses)
            h.publish_round(latest,history,row,prefix='ppo_round')
            best=out/f'best_ppo_actions{actions}_reward{h.reward_version("navigation")}_level{level}.npz'
            best_score=-np.inf
            if best.exists():
                with np.load(best,allow_pickle=False) as data:
                    if str(data['motor_config'])==os.environ['SKYRUN_MOTORS']:best_score=float(data['score'])
            if v[0]>best_score:learner.save(best,g,level,float(v[0]),courses=courses)
            print(f'Round {g:04d} | PPO | rollout {reward:.2f} | validation {v[0]:.2f} | {time.perf_counter()-started:.1f} s/round',flush=True)
