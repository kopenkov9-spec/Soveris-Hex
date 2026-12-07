"""Goal-conditioned physics. Policy sees only a finite sensor emulator."""
import math
import os
import numpy as np
from panda3d.core import Vec3, Point3, BitMask32
from panda3d.bullet import BulletTriangleMesh, BulletTriangleMeshShape, BulletConvexHullShape
from bullet_backend import BulletHexapod, rot
from actuators import MotorConfig
from imu import BodyIMU
from foot_geometry import STUDS
from footwork import Footwork
from leg_control import FootPlant
from body_balance import (choose_payload, stability_cost, tilt_deg, cargo_exceeded,
                          level_goal_eligible, OVERLIMIT_TICKS, SOFT_TILT_DEG)
import decision_head
import open_terrain as terrain
from stereo_camera import capture
from stereo_vision import CAPTURE_INTERVAL, RockMotion

SENSOR_MASK=BitMask32.bit(1)
PROGRESS_POINTS_PER_METRE=10.
APPROACH_POINTS_PER_METRE=3.
DETOUR_POINTS_PER_METRE=6.
TURN_POINTS_PER_RADIAN=1.5
GOAL_POINTS=60.
DETOUR_ALLOWANCE=.40  # metres from the closest supported approach to this goal
STRIDE_TICKS=4  # ~80ms: react quickly near edges; joint commands remain at 50 Hz.


class RouteMemory:
    """Short-term obstacle avoidance from goal ranging, IMU and stereo only."""
    def __init__(self):
        self.attempts=0
        self.first_side=1
        self.offset=0.
        self.deadline=-1
        self.reference=0.
        self.bearing=0.
        self.tried=np.zeros(4,dtype=int)
        self.offer=False
        self.choice=0
        self.vote_ticks=0

    def steer(self,obs,tick):
        goal=obs[61:64].copy()
        distance=float(np.linalg.norm(goal)*8.)
        bearing=abs(math.atan2(goal[1],goal[0]))
        if self.deadline<0:
            self.reference,self.bearing=distance,bearing
            self.deadline=tick+150
        elif tick>=self.deadline:
            closing=self.reference-distance>.09
            turning=self.bearing-bearing>.32
            if self.offset or closing or turning or obs[2]<.7 or distance<.38:
                self.offset=0.
                self.offer=False
                if closing:
                    self.attempts=0; self.tried.fill(0)
            else:
                if not self.attempts:
                    f=decision_head.features(obs)
                    # Side of an approaching object, or the most level visible flank.
                    expected=-2*obs[9]
                    self.first_side=(-1 if f[4]>0 else 1) if abs(f[4])>.08 else (
                        1 if abs(obs[54]-expected)<=abs(obs[56]-expected) else -1)
                side=self.first_side*(1 if self.attempts%2==0 else -1)
                self.offset=side*math.radians((60,95,130)[min(self.attempts//2,2)])
                self.attempts+=1
                self.offer=self.attempts>=2
            self.reference,self.bearing=distance,bearing
            self.deadline=tick+(180 if self.offset else 150)
        if not self.offset:return obs
        # Rotate about measured gravity, retaining true range and vertical component.
        up=obs[:3]/max(1e-6,np.linalg.norm(obs[:3]))
        cs,sn=math.cos(self.offset),math.sin(self.offset)
        result=obs.copy()
        result[61:64]=cs*goal+sn*np.cross(up,goal)+(1.-cs)*up*np.dot(up,goal)
        return result

def movement_cost(up,energy,command_change,dt):
    # Energy is the servo envelope's conservative estimate in joules.
    return (.05+.08*(1.-up))*dt+.001*energy+.002*command_change


class NavigationWorld(BulletHexapod):
    # The rubber pad and its traction studs share the lower leg's rigid body.
    foot_pad_span=.018
    foot_friction=2.0
    foot_studs=STUDS
    def __init__(self,seed,level,mode='navigation',*,defer_reset=False):
        self.motors=MotorConfig.parse(os.environ.get('SKYRUN_MOTORS'))
        self.total_energy=0.
        self.timing_source=None
        self.timing_weights=np.zeros((6,9),dtype=np.float32)
        super().__init__(seed,level,mode,defer_reset=defer_reset)

    def rigid(self,name,mass,shapes,pos,quat=None,friction=1.):
        # A real extra mass changes actuator effort and available stability.
        # This simple mass-only approximation does NOT model cargo COM shift.
        node=super().rigid(name,float(mass)+self.payload_kg if name=='shell' else mass,
                           shapes,pos,quat,friction)
        robot=name=='shell' or name.startswith(('coxa','femur','tibia'))
        node.node().setIntoCollideMask(BitMask32.bit(0) if robot else BitMask32.bit(0)|SENSOR_MASK)
        return node

    def reset(self,initial_bearing=None):
        self.payload_mode=os.environ.get('SKYRUN_PAYLOAD','mixed')
        self.payload_epoch=getattr(self,'payload_epoch',-1)+1
        self.payload_kg=choose_payload(self.payload_mode,self.seed+self.payload_epoch*733)
        self.posture_overlimit_ticks=0
        self.posture_cost_total=0.
        self.posture_limit_events=0
        self.posture_tilt_deg=0.
        self.imu=BodyIMU()
        self.stereo_frame=None
        self.stereo_tick=-CAPTURE_INTERVAL
        self.rock_motion=RockMotion()
        self.rock_risk=0.
        self.tiles={}; self.tile_levels={}; self.tile_revision=0; self.total_energy=0.; self.n=0
        self.terrain_base=terrain.FLOOR
        self.target=np.array([3.,0.,.24])
        self.foot_load=np.zeros(6)
        self.foot_slip=np.zeros(6)
        self.footwork=Footwork()
        self.walking_step=False
        super().reset()
        self.terrain_base=terrain.FLOOR
        # The inherited floor is only a terminal catch plane, never walkable land.
        for node in self.world.getRigidBodies():
            if node.getName()=='ground':
                from panda3d.core import NodePath
                NodePath(node).setZ(terrain.FLOOR)
        self.goal_rng=np.random.default_rng(self.seed+17011)
        self.goals_reached=0; self.goal_progress=0.; self.net_goal_progress=0.; self.goal_serial=0
        self.goal_hold=0; self.visited={tuple(np.floor(self.d.qpos[:2]/.5).astype(int))}; self.exploration_credit=0.
        self.reward_earned=0.
        self.novelty_credit=0.
        self.novel_states=set()
        self.last_progress_tick=0
        self.recovery_paid=set(); self.edge_paid=set(); self.select_goal(initial_bearing)
        self.reset_gait_handoff()

    def reset_gait_handoff(self):
        self.footwork.interrupt_step()
        self.handoff_tick=0
        self.leg_phases=(self.phase+self.h.GROUP*.5)%1.
        self.motion=np.zeros(3)
        self.stride_ticks=0
        self.stride_nav=np.zeros(3)
        self.jump_armed=False
        self.jump_vote_ticks=0
        self.jump_cooldown=25
        self.roll_stage=0
        self.roll_side=0
        self.roll_vote=0
        self.foot_plant=FootPlant()

    def can_roll(self):
        # No intentional chassis roll while carrying a payload. Unloaded mode
        # retains full acrobatic freedom; recovery in cargo mode uses rollback.
        if self.payload_kg>0:return False
        supported=np.any(self.d.sensordata) or (self.imu.up[2]<.65 and abs(self.d.qvel[2])<.35)
        return supported and not self.jump_stage and not self.roll_stage and (self.recovering or self.jump_cooldown==0)

    def roll_command(self,knees):
        # Opposite, sustained knee votes select the side to fold underneath.
        left,right=knees[:3],knees[3:]
        side=1 if min(left)>.55 and max(right)<-.55 else -1 if max(left)<-.55 and min(right)>.55 else 0
        if side==0:self.roll_vote=0
        elif side*self.roll_vote<=0:self.roll_vote=side
        else:self.roll_vote=side*min(5,abs(self.roll_vote)+1)
        if abs(self.roll_vote)==4 and self.can_roll():
            self.roll_side=side
            self.roll_stage=1
            self.recovering=False
            self.recovery_success=False
            self.edge_active=False
            self.jump_armed=False
            self.jump_vote_ticks=0

    def roll_target(self,a):
        t=self.roll_stage
        fold=self.h.HIP[:,1]*self.roll_side>0
        q=self.h.stance(-.21).reshape(6,3)
        # Replant the pushing feet under the chassis before extending them.
        # Lift the opposite legs clear so the shell can pivot on the terrain.
        if t<=15:q[~fold]=[0,1.08,2.45]
        else:
            q[fold]=[0,-1.75,.20]
            q[~fold]=[0,1.1,1.70 if t<29 else .40]
            yaw=np.where(self.h.HIP[:,0]>=0,-1,1)*np.sign(self.h.HIP[:,1])*.75
            q[~fold,0]=yaw[~fold]
        self.roll_stage+=1
        if t>=58 or (t>15 and self.imu.up[2]<-.30):
            self.reset_gait_handoff()
            self.jump_cooldown=45
        return (q+.055*a.reshape(6,3)).ravel()

    def stream_terrain(self,x,*,window=None,levels=None):
        y=float(self.body.getY()) if hasattr(self,'body') and not self.body.isEmpty() else 0.
        # During reset, old body paths may have been removed.
        if not hasattr(self,'d') or self.n==0:x,y=0.,0.
        ix,iy=math.floor(x/terrain.SIZE),math.floor(y/terrain.SIZE)
        # The spawn is exactly on a tile corner. Keep the loaded window while
        # the body rocks across a seam; its outer two rings still cover it.
        if window is not None:
            ix,iy=window
        elif self.chunk_index is not None:
            old_x,old_y=self.chunk_index
            margin=.25
            if old_x*terrain.SIZE-margin<=x<(old_x+1)*terrain.SIZE+margin:ix=old_x
            if old_y*terrain.SIZE-margin<=y<(old_y+1)*terrain.SIZE+margin:iy=old_y
        if (ix,iy)==self.chunk_index and levels is None:return
        self.chunk_index=(ix,iy)
        wanted={(i,j) for i in range(ix-2,ix+3) for j in range(iy-2,iy+3)}
        for key in list(self.tiles):
            if key not in wanted or (levels is not None and self.tile_levels[key]!=levels[key]):
                _,nodes,_=self.tiles.pop(key)
                del self.tile_levels[key]
                for node in nodes:self.world.removeRigidBody(node.node()); node.removeNode()
        for key in sorted(wanted-self.tiles.keys()):
            tile_level=self.level if levels is None else levels[key]
            self.tile_levels[key]=tile_level
            triangles,rocks=self.terrain_tile(tile_level,*key)
            mesh=BulletTriangleMesh()
            for tri in triangles:mesh.addTriangle(*(Point3(*map(float,p)) for p in tri))
            nodes=[self.rigid(f'land{key}',0,[(BulletTriangleMeshShape(mesh,dynamic=False),[0,0,0])],[0,0,0],friction=.95)]
            for k,(pos,half,angle,loose) in enumerate(rocks):
                hull=BulletConvexHullShape()
                for point in np.unique((terrain.rock_mesh()*half).reshape(-1,3),axis=0):hull.addPoint(Point3(*map(float,point)))
                nodes.append(self.rigid(f'loose{key}_{k}' if loose else f'rock{key}_{k}',
                    .6+float(np.prod(half))*1800 if loose else 0,
                    [(hull,[0,0,0])],pos,rot([0,1,0],angle),.65 if loose else 1.))
            self.tiles[key]=(triangles,nodes,rocks)
        self.tile_revision+=1
        self.blocks=np.empty((0,6)); self.gaps=[]

    def terrain_tile(self,level,ix,iy):
        return terrain.tile(self.seed,level,ix,iy)

    def ray(self,start,end):
        result=self.world.rayTestClosest(Point3(*map(float,start)),Point3(*map(float,end)),SENSOR_MASK)
        return np.array(result.getHitPos()) if result.hasHit() else None

    def height_at(self,pos):
        # Privileged vertical query for scoring/rendering, NEVER policy terrain input.
        return np.array([hit[2] if (hit:=self.ray([p[0],p[1],8],[p[0],p[1],terrain.FLOOR])) is not None else terrain.FLOOR for p in pos])

    def sync(self):
        super().sync()
        # Actual collision contacts emulate foot switches, including loose rocks.
        self.d.sensordata[:]=0
        self.foot_load.fill(0.)
        self.foot_slip.fill(0.)
        for manifold in self.world.getManifolds():
            nodes=(manifold.getNode0(),manifold.getNode1())
            names=[node.getName() for node in nodes]
            for side,name in enumerate(names):
                if name.startswith('tibia') and not names[1-side].startswith(('shell','coxa','femur','tibia')):
                    i=int(name[5:])
                    for p in manifold.getManifoldPoints():
                        impulse=p.getAppliedImpulse()
                        point=p.getPositionWorldOnA() if side==0 else p.getPositionWorldOnB()
                        if p.getDistance()<=.003 and np.linalg.norm(np.array(point)-self.feet[i])<.065:
                            self.d.sensordata[i]=15.
                            if impulse<=0.:continue
                            self.foot_load[i]+=impulse
                            shin,ground=nodes[side],nodes[1-side]
                            relative=shin.getLinearVelocity()+shin.getAngularVelocity().cross(point-shin.getTransform().getPos())
                            if ground.getMass()>0:
                                other=p.getPositionWorldOnB() if side==0 else p.getPositionWorldOnA()
                                relative-=ground.getLinearVelocity()+ground.getAngularVelocity().cross(other-ground.getTransform().getPos())
                            normal=p.getNormalWorldOnB()
                            self.foot_slip[i]+=impulse*(relative-normal*relative.dot(normal)).length()
        np.divide(self.foot_slip,self.foot_load,out=self.foot_slip,where=self.foot_load>0.)

    def motor(self,target):
        self.motor_target=np.asarray(target).copy()

    def flip(self,roll=math.pi,pitch=0.):
        self.roll_stage=0; self.roll_side=0; self.roll_vote=0
        super().flip(roll,pitch)
        # The manual test repositions the whole robot at rest before releasing it.
        self.imu.align_at_rest(9.81*self.d.xmat[0,6:9])
        self.stereo_tick=-CAPTURE_INTERVAL

    def advance(self):
        dt=self.h.DT/self.h.SUBSTEPS
        previous_velocity=self.d.qvel[:3].copy()
        angular_sum=Vec3(0)
        chassis=self.body.node()
        q=self.d.qpos[7:].copy(); omega=self.d.qvel[6:].copy(); energy=0.
        for _ in range(self.h.SUBSTEPS):
            velocity,torque=self.motors.envelope(self.motor_target,q,omega)
            self.motor_velocity=velocity; self.motor_torque_limit=torque
            self.motor_power=float(np.sum(torque*np.maximum(np.abs(velocity),np.abs(omega))))
            energy+=self.motor_power*dt
            for joint,v,t in zip(self.hinges,velocity,torque):joint.enableAngularMotor(True,float(v),float(t*dt))
            self.world.doPhysics(dt,0,dt)
            angular_sum+=chassis.getAngularVelocity()
            next_q=np.deg2rad([j.getHingeAngle() for j in self.hinges])
            omega=(next_q-q)/dt; q=next_q
            # Conservative energy upper estimate, not hinge constraint feedback
            # (feedback includes passive constraint impulses as well as the motor).
        self.sync(); self.energy=energy; self.total_energy+=energy
        rotation=self.d.xmat[0].reshape(3,3)
        specific_force=(self.d.qvel[:3]-previous_velocity)/self.h.DT
        specific_force[2]+=9.81
        self.imu.sample(rotation.T@np.asarray(angular_sum)/self.h.SUBSTEPS,
                        rotation.T@specific_force,self.h.DT)

    def observation(self):
        d=self.d; m=d.xmat[0].reshape(3,3); origin=d.qpos[:3].copy()
        if self.n-self.stereo_tick>=CAPTURE_INTERVAL:
            self.stereo_frame=capture(self)
            self.rock_risk=self.rock_motion.update(self.stereo_frame.objects,origin,m,
                                                  (self.n-self.stereo_tick)*self.h.DT)
            self.stereo_tick=self.n
        down=self.ray(origin,origin+np.array([0,0,-1.5]))
        clearance=1.5 if down is None else origin[2]-down[2]
        goal=m.T@(self.target-origin)
        values=np.concatenate([self.imu.up,m.T@d.qvel[:3],self.imu.gyro*.3,
            [clearance*3,math.sin(2*math.pi*self.phase),math.cos(2*math.pi*self.phase)],
            d.qpos[7:],d.qvel[6:]*.12,np.tanh(d.sensordata*.05),self.stereo_frame.features,goal/8,[1.+self.rock_risk]])
        return np.clip(values,-4,4).astype(np.float32)

    def policy_observation(self):
        # The learned policy sees the actual marker. No scripted rerouting or
        # covert rotation of the goal when a previous tactic has failed.
        return self.observation()

    def choose_maneuver(self,mean,rng=None):
        route=self.route
        if not route.offer or not self.can_roll():return -1,None
        bias=(-1.25*route.tried).astype(np.float32)
        if self.recovering or self.handoff_tick<28 or self.imu.up[2]<=.85 or np.count_nonzero(self.d.sensordata)<3:
            bias[1]=-10000.
        probs=decision_head.maneuver_probabilities(np,mean[decision_head.KNEES],bias)
        choice=int(np.argmax(probs) if rng is None else rng.choice(4,p=probs))
        route.tried[choice]+=1; route.offer=False; route.choice=choice
        route.vote_ticks=5 if choice else 0
        return choice,bias

    def maneuver_votes(self,command):
        route=self.route
        if not route.vote_ticks:return False
        pattern=decision_head.PATTERNS[decision_head.MANEUVERS[route.choice]]
        command[decision_head.KNEES]=0. if route.vote_ticks==5 else pattern
        route.vote_ticks-=1
        return True

    def adventure_target(self,a,nav=None,*,phase_rates=None):
        if self.roll_stage:
            self.foot_plant.reset()
            return self.roll_target(a)
        # Smooth the learned body-frame travel and turning commands at gait handoff.
        nav=np.zeros(3) if nav is None else nav
        self.motion+=.35*(np.asarray(nav)-self.motion); self.nav_active=True
        self.reverse=bool(self.motion[0]<-.15); self.phase_direction=1
        self.handoff_tick+=1
        blend=float(np.clip((self.handoff_tick-8)/20.,0,1))
        # Reuse the physical squat/push primitive, keeping all 18 corrections.
        knees=a.reshape(6,3)[:,2]
        knee_signal=float(np.mean(knees))
        if blend==1 and knee_signal<.08:self.jump_armed=True
        # A coordinated, sustained extension is distinct from a single
        # saturated knee (or rapid changes in the locomotion residual).
        vote=knee_signal>.45 and np.count_nonzero(knees>.25)>=5
        self.jump_vote_ticks=self.jump_vote_ticks+1 if vote else 0
        if self.jump_armed and self.jump_vote_ticks>=4:
            self.jump_armed=False
            if self.imu.up[2]>.85 and np.count_nonzero(self.d.sensordata)>=3:self.request_jump()
        if self.jump_stage:
            self.foot_plant.reset()
            t=self.jump_stage; self.jump_stage+=1; dx,dy=self.jump_direction
            route_hop=getattr(self,'route_hop',False)
            if route_hop:
                base=self.h.stance(-.14,.065*dx,.065*dy) if t<=15 else self.h.stance(-.365,-.13*dx,-.13*dy) if t<=26 else self.h.stance(-.20) if t<=36 else self.h.stance(-.24)
            else:base=self.h.stance(-.175,.055*dx,.055*dy) if t<=10 else self.h.stance(-.35,-.105*dx,-.105*dy) if t<=19 else self.h.stance(-.24)
            if t>=(42 if route_hop else 26):
                self.jump_stage=0; self.jump_cooldown=28
                self.route_hop=False
                self.leg_phases=(self.phase+self.h.DT*self.h.GAIT_HZ+self.h.GROUP*.5)%1.
            return base+a*np.tile([.10,.10,.10],6)
        self.jump_cooldown=max(0,self.jump_cooldown-1)
        self.walking_step=True  # joint control is active throughout the handoff
        # Free-joint contract: each neural output commands the FULL joint range.
        # The gait is a neutral starting pose, NOT a ceiling on joint authority.
        # Loaded feet are stabilized relative to their touchdown on the world,
        # using regular motor torques (not collision welding or position tricks).
        joints=np.clip(a.reshape(6,3),-1.,1.)
        activity=blend*min(1.,2.*float(np.max(np.abs(self.motion))))
        gait=(self.h.stance(-.235) if getattr(self,'neural_gait',False) else
              self.h.gait(self.phase,travel=self.motion[:2],turn=self.motion[2],
                          leg_phases=self.leg_phases,mobility=np.ones(6),activity=activity))
        if getattr(self,'route_lift',0.) or getattr(self,'route_spread',0.):
            # Adapt only the neutral foot clearance to measured terrain. Learned
            # joint corrections below retain the same full authority and limits.
            q=gait.reshape(6,3);yaw=q[:,0]+self.h.ANGLES
            radial=self.h.COXA+self.h.L1*np.cos(q[:,1])+self.h.L2*np.cos(q[:,1]+q[:,2])
            z=-self.h.L1*np.sin(q[:,1])-self.h.L2*np.sin(q[:,1]+q[:,2])
            swing=np.clip((self.leg_phases-.58)/.42,0,1)
            z+=getattr(self,'route_lift',0.)*np.sin(np.pi*swing)
            radial+=getattr(self,'route_spread',0.)
            gait=self.h.inverse_kinematics(radial*np.cos(yaw),radial*np.sin(yaw),z,navigation=True)
        loaded=self.foot_load>1e-6
        gait=self.foot_plant.targets(self.d.qpos[:3],self.d.xmat[0].reshape(3,3),
                  self.feet,loaded,self.leg_phases,joints,gait,
                  self.h.inverse_kinematics,self.h.NAV_JOINT_MIN,self.h.NAV_JOINT_MAX,standing=activity<.05)
        contacts=(self.d.sensordata>0).astype(float)
        radial_tilt=self.h.LEG_DIRECTIONS@self.imu.up[:2]
        rates=phase_rates if phase_rates is not None else decision_head.leg_phase_rates(self.timing_weights,self.leg_phases,contacts,radial_tilt,a)
        # Couple near-neutral clocks back to the alternating support pattern.
        # A deliberate hold (0) or double-speed swing (2) retains full authority.
        deviation=rates-1.
        error=(self.phase+self.h.GROUP*.5-self.leg_phases+.5)%1.-.5
        rates=np.clip(1.+deviation**3+2.*error*(1.-np.abs(deviation)),0.,2.)
        self.leg_phases=(self.leg_phases+self.h.DT*self.h.GAIT_HZ*rates)%1.
        # Every action is allowed its entire joint range, including during
        # the startup handoff; the motors remain torque/speed limited.
        slew=np.where(loaded,2.5,8.)[:,None]*self.h.DT
        previous=self.motor_target.reshape(6,3)
        return (previous+np.clip(gait.reshape(6,3)-previous,-slew,slew)).ravel()

    def select_goal(self,bearing=None):
        p=self.d.qpos[:3]
        mastery=min(1.,self.goals_reached/4.)
        near=.8+1.4*mastery
        far=1.2+(2.8+self.level*.5)*mastery
        # Sample destinations only; no path, reachability oracle or planner.
        for attempt in range(100):
            angle=self.goal_rng.uniform(-math.pi,math.pi) if bearing is None or attempt>=20 else bearing
            radius=self.goal_rng.uniform(near,far)
            xy=p[:2]+radius*np.array([math.cos(angle),math.sin(angle)])
            z=self.height_at(xy[None,:])[0]
            if z>terrain.FLOOR+.5:break
        else:
            raise RuntimeError('No supported goal in loaded terrain')
        self.set_goal([*xy,z+.24])

    def set_goal(self,coordinate):
        target=np.asarray(coordinate,dtype=float)
        if target.shape!=(3,) or not np.isfinite(target).all():raise ValueError('Goal requires three finite coordinates')
        self.target=target.copy(); self.goal_serial+=1
        self.route=RouteMemory()
        self.stride_ticks=0
        self.stride_relief=0.
        self.best_goal_distance=float(np.linalg.norm(self.target-self.d.qpos[:3])); self.goal_hold=0
        self.best_planar_distance=float(np.linalg.norm(self.target[:2]-self.d.qpos[:2]))
        self.last_goal_distance=self.best_goal_distance
        self.retreat_debit=0.
        self.exploration_credit=0.
        self.novelty_credit=0.
        self.novel_states=set()
        self.last_progress_tick=self.n
        # A new task gives fresh per-foot budgets; pose memory is not erased.
        if hasattr(self,'footwork'):
            self.footwork.next_goal()

    def account_displacement(self,distance):
        approach=self.last_goal_distance-distance
        self.net_goal_progress+=approach
        self.last_goal_distance=distance
        debit=DETOUR_POINTS_PER_METRE*max(0.,distance-self.best_goal_distance-DETOUR_ALLOWANCE)
        change=self.retreat_debit-debit
        self.retreat_debit=debit
        return change+APPROACH_POINTS_PER_METRE*approach

    def adventure_reward(self,x0,up,a):
        self.grounded=bool(np.any(self.d.sensordata)); d=self.d
        distance=float(np.linalg.norm(self.target-d.qpos[:3]))
        safe=(self.grounded and up>.65 and d.qpos[2]>terrain.FLOOR+.5
              and not cargo_exceeded(tilt_deg(d.xmat[0].reshape(3,3)[2,:]),self.payload_kg))
        bonus=0.; gain=0.
        if safe:
            gain=max(0.,self.best_goal_distance-distance)
            self.best_goal_distance=min(self.best_goal_distance,distance)
            if gain>.005:self.last_progress_tick=self.n
            self.goal_progress+=gain; bonus+=(PROGRESS_POINTS_PER_METRE-APPROACH_POINTS_PER_METRE)*gain
            cell=tuple(np.floor(d.qpos[:2]/.5).astype(int))
            # Exploration is bounded per target; travel time costs more than
            # endless visiting of novel cells once the tiny budget is exhausted.
            if cell not in self.visited and self.exploration_credit<.6 and len(self.visited)<10000:
                self.visited.add(cell); bonus+=.02; self.exploration_credit+=.02
            # Per-foot exploration and foothold rewards are awarded independently
            # below. Do not require progress or upright posture to explore.
            supported_goal=(not getattr(self,'continuous',False) or
                            (up>.80 and np.count_nonzero(self.foot_load>1e-6)>=3 and not self.edge_active and not self.jump_stage and not self.roll_stage))
            level_ok=level_goal_eligible(tilt_deg(self.d.xmat[0].reshape(3,3)[2,:]),self.payload_kg)
            self.goal_hold=self.goal_hold+1 if distance<.38 and supported_goal and level_ok else 0
        else:self.goal_hold=0
        # Settle the OLD goal before choosing a new one. Returning from a detour
        # releases only its outstanding debit, even over many identical loops.
        displacement=self.account_displacement(distance)
        loaded=self.foot_load>1e-6
        planar=float(np.linalg.norm(self.target[:2]-d.qpos[:2]))
        step_gain=0.
        walking=self.walking_step and not (self.edge_active or self.recovering or self.jump_stage or self.roll_stage)
        if safe and np.count_nonzero(loaded)>=2:
            step_gain=max(0.,self.best_planar_distance-planar)
            self.best_planar_distance=min(self.best_planar_distance,planar)
        relative_z=(self.feet-d.qpos[:3])@d.xmat[0].reshape(3,3)[:,2]
        leg_bonus,slip_cost=self.footwork.score(loaded,self.feet[:,:2],relative_z,self.foot_slip,
            step_gain,self.h.DT,walking and distance>=.38,joints=d.qpos[7:].reshape(6,3))
        bonus+=leg_bonus
        if self.goal_hold>=10:
            bonus+=GOAL_POINTS; self.goals_reached+=1; self.select_goal()
        contact=self.grounded
        if not contact:
            if self.was_grounded:self.takeoff_z=d.qpos[2]; self.peak_z=d.qpos[2]; self.takeoff_xy=d.qpos[:2].copy()
            self.air_ticks+=1; self.peak_z=max(self.peak_z,d.qpos[2]); self.airborne=self.air_ticks>=3
        else:
            if self.air_ticks>=3 and self.peak_z-self.takeoff_z>.035 and safe:self.jump_count+=1
            self.air_ticks=0; self.airborne=False
        self.was_grounded=contact
        # The target is the WORLD horizon, not the normal of the hillside.
        # The policy sees its IMU; this trainer cost uses physical orientation.
        cost,tilt=stability_cost(self.d.xmat[0].reshape(3,3)[2,:],
                                self.d.qvel[3:6],self.h.DT,self.payload_kg,
                                int(np.count_nonzero(loaded)))
        self.posture_tilt_deg=tilt
        self.posture_cost_total+=cost
        self.reward_earned+=bonus
        return bonus+displacement-slip_cost-cost-movement_cost(up,self.energy,np.mean((a-self.prev)**2),self.h.DT)

    def edge_escape(self,up,surface):
        # Keep learned navigation in charge during partial support for four seconds.
        supported=np.count_nonzero(self.d.sensordata)
        hanging=0<supported<3 and (up<.75 or surface<self.d.qpos[2]-.5)
        if hanging and not self.edge_active:self.edge_active=True; self.edge_ticks=0
        if not self.edge_active:return 0.,False
        self.edge_ticks+=1
        if supported>=3 and up>.8:
            self.edge_active=False; self.edge_escapes+=1
            # After the first escape, require a new half-metre of progress.
            credit=int(self.goal_progress/.5)
            if credit>max(self.edge_paid,default=-1):
                self.edge_paid={credit}; self.reward_earned+=.4
                return .4,False
        if self.edge_ticks>=200:self.edge_active=False; return 0.,True
        return 0.,False

    def step(self,w,*,command=None,phase_rates=None):
        self.walking_step=False
        self.footwork.last.fill(0.)
        if phase_rates is None and w is not self.timing_source:
            # On CUDA only these 54 coefficients cross to the motor adapter once per policy.
            skip=w[self.h.SKIP:self.h.W2].reshape(self.h.HIDDEN,self.h.OUT)
            block=skip[decision_head.TIMING_ROWS,self.h.ACT:]
            if not isinstance(block,np.ndarray):block=block.get()
            self.timing_weights=block.reshape(6,9)
            self.timing_source=w
        if command is None:
            command=self.h.policy(self.policy_observation(),w,full=True,navigation=True).copy()
            self.choose_maneuver(command)
            self.maneuver_votes(command)
        else:command=command.copy()
        if self.stride_ticks==0:
            self.stride_nav=command[18:21].copy()
            self.stride_relief=float(decision_head.features(self.observation())[3])
        command[18:21]=self.stride_nav
        self.stride_ticks=(self.stride_ticks+1)%STRIDE_TICKS
        # The network may still select a recovery roll with its own joint votes.
        self.roll_command(command[2:18:3])
        was_recovering=self.recovering
        previous_bearing=self.goal_bearing_error()
        previous_goal=self.goal_serial
        # Same goal-conditioned policy learns corrections during recovery too.
        # Legacy recovery checkpoints remain available in the legacy modes.
        if was_recovering:self.recovery_weights=w
        done=super().step(w,command=command,phase_rates=phase_rates)
        if self.payload_kg>0:
            # Simulation-only safety envelope: no cargo trajectory with a
            # sustained >30-degree attitude is treated as a valid success.
            # Do NOT teleport the chassis or overwrite joint actions.
            if cargo_exceeded(tilt_deg(self.d.xmat[0].reshape(3,3)[2,:]),self.payload_kg):
                self.posture_overlimit_ticks+=1
            else:
                self.posture_overlimit_ticks=0
            if self.posture_overlimit_ticks>=OVERLIMIT_TICKS:
                self.posture_limit_events+=1
                self.reward-=12.
                done=True
        if not done and self.goal_serial==previous_goal:
            self.reward+=TURN_POINTS_PER_RADIAN*(previous_bearing-self.goal_bearing_error())
        if (was_recovering or done) and np.isfinite(self.d.qpos[:3]).all():
            self.reward+=self.account_displacement(float(np.linalg.norm(self.target-self.d.qpos[:3])))
        if was_recovering and not self.recovering:
            credit=int(self.goal_progress/.5)
            if credit>max(self.recovery_paid,default=-1):
                self.recovery_paid={credit}; self.reward_earned+=1.; self.reward+=1. # Below the fall penalty.
        return done

    def goal_bearing_error(self):
        # Project the chassis forward vector and estimated marker into the horizontal plane.
        delta=self.target[:2]-self.d.qpos[:2]
        forward=self.d.xmat[0].reshape(3,3)[:2,0]
        return abs(math.atan2(forward[0]*delta[1]-forward[1]*delta[0],float(forward@delta)))

    def episode(self,w,steps,initial_bearing=None):
        self.reset(initial_bearing)
        for tick in range(steps):
            if self.h.stop_requested():break
            if self.step(w):
                # Compare candidates on the same time horizon. A failure must
                # not profit by skipping the remaining time and motor costs.
                self.charge_failure(steps-tick-1)
                break
        return self.reward,self.net_goal_progress,self.n,self.goals_reached,self.edge_escapes

    def charge_failure(self,remaining):
        max_slip_cost=6*Footwork.slip_cost*Footwork.max_slip_speed*self.h.DT
        max_step_cost=max(self.recovery_step_cost,movement_cost(-1.,self.motors.bus_w*self.h.DT,4.,self.h.DT)+max_slip_cost)
        self.reward-=remaining*max_step_cost
