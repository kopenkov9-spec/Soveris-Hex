"""Reference or jointly learned motor integration; sensory-only colony inputs."""
import json
import os
import time
from collections import deque
from pathlib import Path
import numpy as np
from .audit import ROOT, ARCHIVE, digest
from .neural import Circuit, Network
from .runtime import Colony
from .library import load_library
from .safety import SafetyCore, GuardedMotors

INTENT_FIELDS=('forward','strafe','yaw','speed','body_height','roll','pitch','stop',
               'approach','avoid','climb','descend','jump','self_right','posture','payload_stabilize')
SUPPORTED_INTENT_MASK=[1,1,1,1,0,0,0,1,1,1,0,0,0,0,0,0]


def sensory_spec():
    c=Circuit(69)
    free=[]; valid=[]
    for i in range(54,57):
        present=c.step(i,-3.9); valid.append(present)
        deviation=c.abs(c.affine((i,1),(9,2)))
        free.append(c.mul(c.unit(deviation,-.5,1),present))
    rock=c.mul(c.step(60,.5),c.step(c.affine((60,-1),bias=1.5)))
    ahead=c.mul(c.step(57,.05),c.step(c.affine((57,-1),bias=1.25)))
    central=c.step(c.affine((c.abs(58),-1),bias=.45))
    risk=c.mul(c.mul(rock,ahead),c.mul(central,c.unit(57,-.8,1)))
    front=c.minimum(free[1],c.unit(risk,-1,1))
    support=c.affine(*[(i,1/(6*.635148952)) for i in range(48,54)])
    outputs=[c.signed(61,2),c.signed(62,2),c.signed(3),c.signed(4),front,free[0],free[2],
             c.unit(2),c.unit(support),c.unit(65),c.unit(66),c.affine(*[(v,1/3) for v in valid]),
             c.const(0),c.signed(67),c.unit(68),c.const(1),c.const(0)]
    return c.pack('stereo_interpretation',outputs,formula='neural validity gates and piecewise-linear relief/obstacle interpretation of calibrated image features; no world map',domain=[[-4,4]]*69)


def intent_spec():
    c=Circuit(4)
    x=c.mul(0,2);y=c.mul(1,2);yaw=c.signed(y,1.5)
    speed=c.maximum(c.abs(x),c.abs(y));stop=c.step(c.affine((speed,-1),bias=.02))
    z=c.const(0);one=c.const(1)
    return c.pack('motor_intent',[x,y,yaw,speed,z,z,z,stop,one,3,z,z,z,z,z,z],
                  formula='feasibility-gated motor directions and explicit unsupported-field zeros',domain=[[-1,1]]*2+[[0,1]]*2)


class HexapodSession:
    def __init__(self,seed=3001,level=1,variant='full',checkpoint=None,world_profile='nursery',lidar=True,reflexes=False):
        os.environ['SKYRUN_BACKEND']='bullet'
        import hexapod as h
        self.h=h; self.seed=seed; self.level=level; self.variant=variant
        path=Path(checkpoint) if checkpoint else (ARCHIVE/'latest.npz' if variant=='motor' else ROOT/'soveris'/'hardware_config.json')
        if not path.is_absolute():path=ROOT/path
        if path.suffix=='.npz':
            # The old motor policy is available only as an explicit baseline.
            with np.load(path,allow_pickle=False) as f:
                if (int(f['architecture']),int(f['hidden']),int(f['deep']),str(f['navigation_head']))!=(5,512,384,'local_intent_v3'):
                    raise ValueError('Requires exact legacy motor architecture')
                self.weights=np.array(f['weights'],np.float32,copy=True) if variant=='motor' else np.zeros(h.PARAMS,np.float32)
                motor_config=str(f['motor_config']);payload=str(f.get('payload_mode','0.0'))
        else:
            if variant=='motor':raise ValueError('Legacy motor baseline requires its separate checkpoint')
            hardware=json.loads(path.read_text(encoding='utf-8'))
            self.weights=np.zeros(h.PARAMS,np.float32)
            motor_config=json.dumps(hardware['motor_config'],sort_keys=True)
            payload=str(hardware['payload_mode'])
        if self.weights.shape!=(h.PARAMS,) or not np.isfinite(self.weights).all():raise ValueError('Invalid motor checkpoint')
        self.weights.flags.writeable=False  # Inference snapshot; JointTrainer learns a separate writable vector.
        self.motor_handoff=None;self.joint_training=False;self.model_iteration=0
        from .goal_alignment import alignment_spec
        self.goal_alignment=Network(alignment_spec())
        self.checkpoint=path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
        self.checkpoint_hash=digest(path)
        from .learning_world import LearningWorld
        self.world_profile='wild' if variant=='unknown' else world_profile
        old_motor=os.environ.get('SKYRUN_MOTORS'); old_payload=os.environ.get('SKYRUN_PAYLOAD')
        os.environ['SKYRUN_MOTORS']=motor_config
        os.environ['SKYRUN_PAYLOAD']='1.0' if variant=='changed_body' else payload
        try:self.world=LearningWorld(seed,level,self.world_profile)
        finally:
            for key,old in [('SKYRUN_MOTORS',old_motor),('SKYRUN_PAYLOAD',old_payload)]:
                if old is None:os.environ.pop(key,None)
                else:os.environ[key]=old
        self.colony=Colony(load_library(ROOT/'soveris'/'agents'))
        from .lidar import specs
        for spec in specs().values():self.colony.add(spec)
        from .colony_motor import motor_spec
        self.colony.add(motor_spec())
        from .colony_navigation import navigation_spec
        self.colony.add(navigation_spec())
        from .colony_path_choice import path_choice_spec
        self.colony.add(path_choice_spec())
        self.lidar_enabled=lidar;self.lidar_frame=None
        self.world.neural_gait=variant!='motor'
        self.colony.load_override=0.  # Physical comparisons fix the resource-input channel; timings are still measured.
        self.sensory=Network(sensory_spec());self.intent_network=Network(intent_spec()); self.safety=SafetyCore()
        self.world.motors=GuardedMotors(self.world.motors,self.safety,self.colony,h.NAV_JOINT_MIN,h.NAV_JOINT_MAX,
                                      reflexes=reflexes and variant in {'full','partial','unknown','sensor_loss','changed_body'})
        if variant=='motor':
            for name in self.colony.agents:
                if name.startswith(('leg_','reflex_')):self.colony.set_enabled(name,False)
        if variant=='partial':
            for name in ('prediction','associative','leg_2','reflex_2'):self.colony.set_enabled(name,False)
        self.intent=np.zeros(len(INTENT_FIELDS),np.float32); self.last_obs=None
        self.steps=0; self.elapsed=0.; self.done=False; self.prediction_errors=deque(maxlen=2048)
        self.last_goal=None; self.last_distance=None; self.log=deque(maxlen=2048)
        from .posture_reference import neutral_joints,measure
        self.reference_joints=neutral_joints(h);self.posture=measure(self.world,self.reference_joints);self.posture_cost=0.
        self.recovery=None
        from .route_map import RouteMap
        self.navigator=RouteMap()
        from .hybrid_navigation import decision_spec,HybridDecision
        self.route_decision=Network(decision_spec());self.hybrid=HybridDecision()
        self.navigation_report={'mode':'colony_agent','choice':'agent','command':[0.,0.,0.]}
        self.nav_choice=None;self.nav_choice_since=0;self.last_nav_command=np.zeros(3,np.float32)

    def enable_continuous(self):
        if self.recovery is None:
            from .continuity import MotionRecovery
            self.recovery=MotionRecovery(self)

    def advance(self):
        self.enable_continuous()
        return self.recovery.check(self,self.tick())

    def tick(self):
        if self.done or self.safety.stopped:return False
        started=time.perf_counter()
        obs=self.world.observation().copy()
        if self.variant=='sensor_loss' and self.steps>=25:obs[54:61]=[-4,-4,-4,0,0,0,0]
        if not np.isfinite(obs).all():self.safety.stop('invalid observation');return False
        self.last_obs=obs
        from .lidar import scan,PERIOD
        if self.lidar_frame is None or self.steps%PERIOD==0:
            self.lidar_frame=scan(self.world,self.steps*self.h.DT,float(obs[9]/3),enabled=self.lidar_enabled)
            self.colony.publish('lidar_raw',self.lidar_frame.raw,ttl=.35)
            self.colony.run_sensor('lidar_perception',self.lidar_frame.raw)
        distance=float(np.linalg.norm(obs[61:64])*8)
        progress=0. if self.last_goal!=self.world.goal_serial or self.last_distance is None else (self.last_distance-distance)/self.h.DT
        self.last_goal=self.world.goal_serial;self.last_distance=distance
        if self.variant!='motor' and self.navigator.enabled:
            w=self.world;rotation=w.d.xmat[0].reshape(3,3)
            self.navigator.observe(self.lidar_frame,w.stereo_frame,w.d.qpos[:3],rotation,float(obs[9]/3),self.steps)
            self.navigator.route_scorer=lambda features:float(self.colony.run_sensor('colony_path_choice',features)[0])
            self.navigator.update(w.d.qpos[:3],rotation,w.target,self.steps)
        else:self.world.route_lift=0.;self.world.route_spread=0.
        if self.variant!='motor':
            sensors=self.sensory([*obs,float(np.mean(self.world.foot_slip)),min(1.,getattr(self.world,'motor_power',0.)/500),np.clip(progress,-1,1),min(1.,self.world.payload_kg/2)])
            self.colony.publish('stereo_sensor',sensors)
            sensors=self.colony.run_sensor('sensor_fusion',[*sensors,*self.colony.read('lidar_perception',17)])
            self.colony.publish('sensor',sensors)
            for leg in range(6):
                joints=obs[12+3*leg:15+3*leg]
                span=self.h.NAV_JOINT_MAX-self.h.NAV_JOINT_MIN
                margin=float(np.min(np.minimum(joints-self.h.NAV_JOINT_MIN,self.h.NAV_JOINT_MAX-joints)/span)*2)
                tilt=float(self.h.LEG_DIRECTIONS[leg]@obs[:2])
                # Foot loads/slip are emulated force/tactile measurements, not future terrain queries.
                self.colony.publish(f'limb_{leg}',[float(obs[48+leg]>.3),np.clip(self.world.foot_load[leg]*40,0,1),
                    np.clip(self.world.foot_slip[leg],0,1),np.clip(margin,0,1),tilt,0.,0.])
            self.colony.step(self.h.DT)
        command=self.h.policy(obs,self.weights,full=True,navigation=True).copy() if self.variant=='motor' else np.zeros(21,np.float32)
        phase_rates=None
        if self.variant!='motor':
            u=self.colony.read('coordination',2)
            feasibility=self.colony.read('body_model',1)[0]
            self.intent[:]=self.intent_network([*u,feasibility,self.colony.read('risk',1)[0]])
            self.intent*=np.asarray(SUPPORTED_INTENT_MASK,np.float32)
            command[18:21]=self.intent[:3]
            if self.navigator.enabled:
                from .colony_navigation import navigation_input
                nav_input=navigation_input(self,obs)
                self.colony.publish('navigation_input',nav_input,ttl=.18)
                route=self.colony.run_sensor('colony_navigation',nav_input)
                from .colony_navigation import choose_action
                command[18:21],self.navigation_report=choose_action(self,route)
                self.world.route_lift=0.;self.world.route_spread=0.
            from .colony_motor import motor_input as make_motor_input
            from .colony_navigation import traversable_height
            motion=.65*self.world.motion+.35*command[18:21]
            blend=float(np.clip((self.world.handoff_tick+1-8)/20.,0,1))
            motor_sensors=self.colony.read('sensor',17)
            motor_sensors[12]=np.clip(traversable_height(self)/.25,0,1)
            drive=make_motor_input(obs,motor_sensors,
                                   [self.colony.read(f'leg_{leg}',9) for leg in range(6)],
                                   motion,self.world.leg_phases,(self.world.d.sensordata>0).astype(np.float32),blend)
            self.colony.publish('motor_input',drive,ttl=.12)
            motor_output=self.colony.run_sensor('colony_motor',drive)
            command[:18]=motor_output[:18]
            phase_rates=np.clip(1.+motor_output[18:24],0,2)
            self.intent[:3]=command[18:21]
        safe=self.safety.check(obs,command)
        if safe is None:return False
        # A supplied command bypasses the legacy procedural route/maneuver chooser.
        # Baseline keeps its original chooser for a faithful motor-only comparison.
        self.done=self.world.step(self.weights,command=None if self.variant=='motor' else safe,phase_rates=phase_rates)
        self.steps+=1; elapsed=time.perf_counter()-started; self.elapsed+=elapsed
        from .posture_reference import measure
        self.posture=measure(self.world,self.reference_joints)
        self.posture_cost+=self.h.DT*self.posture['cost_per_second']
        self.prediction_errors.append(float(self.colony.read('prediction_error',1)[0]))
        if elapsed*1000>self.safety.limits.max_tick_ms:self.safety.stop('compute watchdog')
        if self.steps%10==0:
            self.log.append({'step':self.steps,'position':self.world.d.qpos[:3].tolist(),'intent':self.intent.tolist(),
                             'progress':float(self.world.net_goal_progress),'energy_j_proxy':float(self.world.total_energy)})
        return not self.done and not self.safety.stopped

    def metrics(self):
        w=self.world
        return dict(variant=self.variant,seed=self.seed,level=self.level,steps=self.steps,simulated_seconds=self.steps*self.h.DT,
                    elapsed_seconds=self.elapsed,mean_step_ms=1000*self.elapsed/max(1,self.steps),goals=int(w.goals_reached),
                    falls=int(w.falls),recoveries=int(w.recoveries),progress_m=float(w.net_goal_progress),
                    energy_j_proxy=float(w.total_energy),prediction_error=float(np.mean(self.prediction_errors)) if self.prediction_errors else 0.,
                    temperature_proxy_c=float(np.max(self.safety.temperature)),stop_reason=self.safety.reason,
                    motor_sha256=self.checkpoint_hash,motion_controller='legacy_motor' if self.variant=='motor' else 'colony_motor',colony=self.colony.metrics(),reflex_calls=w.motors.reflex_calls,reflexes_enabled=w.motors.reflexes,
                    goal_distance_m=float(np.linalg.norm(w.target-w.d.qpos[:3])),goal_radius_m=.38,
                    supported_intent_mask=SUPPORTED_INTENT_MASK,joint_training=self.joint_training,model_iteration=self.model_iteration,
                    world_profile=self.world_profile,lidar_enabled=self.lidar_enabled,lidar_rays=0 if self.lidar_frame is None else len(self.lidar_frame.ranges),
                    lidar_hits=0 if self.lidar_frame is None else int(self.lidar_frame.hits.sum()),
                    posture=self.posture,posture_cost=self.posture_cost,automatic_resets=0 if self.recovery is None else self.recovery.resets,
                    navigation={**self.navigator.summary(),
                                'decision':self.navigation_report if self.navigator.enabled else {'mode':'local'}},route_progress_m=self.navigator.route_progress)

    def save(self,path):
        from navigation_course import NavigationCourse
        path=Path(path);path.mkdir(parents=True,exist_ok=True)
        self.colony.save(path/'colony.json')
        if self.variant=='motor':np.savez_compressed(path/'inference_weights.npz',motor=self.weights)
        existed=hasattr(self.world,'continuous');continuous=getattr(self.world,'continuous',False)
        try:state=(self.recovery.course if self.recovery is not None else NavigationCourse(self.world)).snapshot()
        finally:
            if existed:self.world.continuous=continuous
            else:del self.world.continuous
        data=dict(version=1,physics=state,variant=self.variant,checkpoint=self.checkpoint,hash=self.checkpoint_hash,steps=self.steps,
                  elapsed=self.elapsed,last_goal=self.last_goal,last_distance=self.last_distance,temperature=self.safety.temperature.tolist(),
                  continuous=continuous,done=bool(self.done),stopped=self.safety.stopped,stop_reason=self.safety.reason,
                  sensory=self.sensory.spec,intent_network=self.intent_network.spec,
                  route_decision=self.route_decision.spec,hybrid_state=self.hybrid.snapshot(),
                  motor_handoff=None if self.motor_handoff is None else self.motor_handoff.spec,
                  joint_training=self.joint_training,model_iteration=self.model_iteration,world_profile=self.world_profile,lidar_enabled=self.lidar_enabled,
                  posture_cost=self.posture_cost,reflexes_enabled=self.world.motors.reflexes,goal_alignment=self.goal_alignment.spec,
                  motion_watch=None if self.recovery is None else self.recovery.snapshot(),route_map=self.navigator.snapshot(),route_hop=bool(getattr(self.world,'route_hop',False)))
        data.update(nav_choice=self.nav_choice,nav_choice_since=self.nav_choice_since,last_nav_command=self.last_nav_command.tolist())
        (path/'session.json').write_text(json.dumps(data),encoding='utf-8')

    @classmethod
    def restore(cls,path):
        from navigation_course import NavigationCourse
        path=Path(path);data=json.loads((path/'session.json').read_text(encoding='utf-8'))
        model=Path(data['checkpoint'])
        if not model.is_absolute():model=ROOT/model
        if data['version']!=1 or digest(model)!=data['hash']:raise ValueError('Snapshot model mismatch')
        obj=cls(data['physics']['seed'],data['physics']['level'],data['variant'],data['checkpoint'],
                world_profile=data.get('world_profile','wild'),lidar=data.get('lidar_enabled',True),reflexes=data.get('reflexes_enabled',False))
        restored_course=NavigationCourse(obj.world,data['physics'])
        obj.world.continuous=data.get('continuous',False);obj.done=data.get('done',False)
        if data.get('stopped'):obj.safety.stop(data.get('stop_reason','saved stop'))
        obj.colony=Colony.restore(path/'colony.json');obj.world.motors.colony=obj.colony
        from .lidar import specs
        for name,spec in specs().items():
            if name not in obj.colony.agents:obj.colony.add(spec)
        from .colony_motor import motor_spec
        if 'colony_motor' not in obj.colony.agents:obj.colony.add(motor_spec())
        from .colony_navigation import navigation_spec
        if 'colony_navigation' not in obj.colony.agents:obj.colony.add(navigation_spec())
        from .colony_path_choice import path_choice_spec
        if 'colony_path_choice' not in obj.colony.agents:obj.colony.add(path_choice_spec())
        if obj.variant=='motor' and (path/'inference_weights.npz').exists():
            with np.load(path/'inference_weights.npz',allow_pickle=False) as f:motor=f['motor'].copy()
            if motor.shape!=obj.weights.shape or not np.isfinite(motor).all():raise ValueError('Invalid saved motor')
            obj.weights=motor;obj.weights.flags.writeable=False;obj.world.timing_source=None
        if 'sensory' in data:obj.sensory=Network(data['sensory']);obj.intent_network=Network(data['intent_network'])
        if data.get('motor_handoff') is not None:obj.motor_handoff=Network(data['motor_handoff'])
        if data.get('goal_alignment') is not None:obj.goal_alignment=Network(data['goal_alignment'])
        if data.get('route_decision') is not None:obj.route_decision=Network(data['route_decision'])
        if data.get('hybrid_state') is not None:
            from .hybrid_navigation import HybridDecision
            obj.hybrid=HybridDecision.restore(data['hybrid_state'])
        obj.joint_training=data.get('joint_training',False);obj.model_iteration=data.get('model_iteration',0)
        obj.steps=data['steps'];obj.elapsed=data['elapsed'];obj.last_goal=data['last_goal'];obj.last_distance=data['last_distance']
        obj.world.route_hop=bool(data.get('route_hop',False))
        if data.get('route_map') is not None:
            from .route_map import RouteMap
            obj.navigator=RouteMap.restore(data['route_map'])
        if obj.variant!='motor':
            obj.navigator.path=[];obj.navigator.waypoint=None;obj.navigator.locked=False
            obj.navigator.route_choice='agent';obj.navigator.route_options=[]
            obj.navigator.replans=0;obj.navigator.route_revision=0
            obj.world.neural_gait=True
            obj.nav_choice=data.get('nav_choice')
            obj.nav_choice_since=data.get('nav_choice_since',0)
            obj.last_nav_command=np.asarray(data.get('last_nav_command',[0,0,0]),np.float32)
        obj.safety.temperature[:]=data['temperature']
        from .posture_reference import measure
        obj.posture=measure(obj.world,obj.reference_joints);obj.posture_cost=data.get('posture_cost',0.)
        if data.get('motion_watch') is not None:
            from .continuity import MotionRecovery
            obj.recovery=MotionRecovery(obj,restored_course,data['motion_watch'])
        return obj

    def close(self):self.world.close()
