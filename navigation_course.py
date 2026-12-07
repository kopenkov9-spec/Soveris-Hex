"""Continuous navigation and bounded, goal-local physical recovery points."""
import numpy as np
from panda3d.core import Point3, Quat, Vec3
from footwork import Footwork
from stereo_vision import CAPTURE_INTERVAL, RockMotion

ACTION_METRES = .25
STALL_SECONDS = 60
MAX_ANCHORS = 32

# Motion state travels with the rigid bodies. Reward and task records live
# separately so returning to a foothold cannot refund costs or replay gains.
MOTION = ('phase leg_phases prev motion handoff_tick jump_stage jump_cooldown jump_armed '
          'jump_vote_ticks jump_direction phase_direction reverse airborne air_ticks was_grounded '
          'grounded takeoff_z peak_z takeoff_xy recovering recovery_ticks recovery_side '
          'righting_phase stable_ticks recovery_success edge_active edge_ticks motor_target').split()
ROLL_STATE = ('roll_stage','roll_side','roll_vote')
LEDGER = ('n reward reward_earned total_energy net_goal_progress goal_progress goals_reached '
          'goal_serial target goal_hold best_goal_distance best_planar_distance last_goal_distance retreat_debit '
          'payload_kg posture_tilt_deg posture_cost_total posture_overlimit_ticks posture_limit_events '
          'exploration_credit novelty_credit last_progress_tick edge_escapes recoveries falls jump_count').split()


def fields(obj,names):
    data={}
    for name in names:
        if hasattr(obj,name):
            value=getattr(obj,name)
            data[name]=value.tolist() if isinstance(value,(np.ndarray,np.generic)) else value
    return data


def assign(obj,data):
    for name,value in data.items():
        setattr(obj,name,np.asarray(value) if isinstance(value,list) else value)


def bodies(world):
    yield world.body
    for leg in world.legs:
        yield from leg
    for _,nodes,_ in world.tiles.values():
        for path in nodes[1:]:
            if path.node().getMass()>0:yield path


def capture_pose(w):
    poses={}
    for path in bodies(w):
        node=path.node()
        q=path.getQuat()
        poses[path.getName()]=[*path.getPos(),q.getR(),q.getI(),q.getJ(),q.getK(),
                               *node.getLinearVelocity(),*node.getAngularVelocity()]
    return dict(xyz=w.d.qpos[:3].tolist(),bodies=poses,motion=fields(w,[*MOTION,*ROLL_STATE]),
                window=w.chunk_index,tiles=[[*key,v] for key,v in w.tile_levels.items()],
                up=w.imu.up.tolist(),gyro=w.imu.gyro.tolist(),joint_speed=w.d.qvel[6:].tolist(),
                contacts=w.d.sensordata.tolist(),load=w.foot_load.tolist(),slip=w.foot_slip.tolist(),
                foot_plant=w.foot_plant.checkpoint_state())


def restore_pose(w,pose):
    w.stream_terrain(0.,window=pose['window'],levels={(x,y):v for x,y,v in pose['tiles']})
    # Remove old Bullet manifolds, including contacts at the failed location.
    paths=list(bodies(w))
    for path in paths:w.world.removeRigidBody(path.node())
    for path in paths:
        v=pose['bodies'][path.getName()]
        path.setPosQuat(Point3(*v[:3]),Quat(*v[3:7]))
        node=path.node()
        w.world.attachRigidBody(node)
        node.setLinearVelocity(Vec3(*v[7:10])); node.setAngularVelocity(Vec3(*v[10:13]))
        node.clearForces(); node.setActive(True)
    for name in ROLL_STATE:setattr(w,name,0)
    assign(w,pose['motion'])
    w.last_q=None; w.sync()
    w.d.qvel[6:]=pose['joint_speed']
    w.d.sensordata[:]=pose['contacts']; w.foot_load[:]=pose['load']; w.foot_slip[:]=pose['slip']
    w.imu.up=np.asarray(pose['up']); w.imu.gyro=np.asarray(pose['gyro'])
    w.stereo_tick=w.n-CAPTURE_INTERVAL; w.stereo_frame=None; w.rock_motion=RockMotion()
    w.rock_risk=0.
    w.foot_plant.reset()
    if 'foot_plant' in pose:
        assign(w.foot_plant,pose['foot_plant'])
        w.foot_plant.locked=np.asarray(w.foot_plant.locked,dtype=bool)
        if 'touch_action' not in pose['foot_plant']:
            w.foot_plant.locked.fill(False)
        w.foot_plant.release_ticks=np.asarray(w.foot_plant.release_ticks,dtype=np.int32)


class NavigationCourse:
    def __init__(self,world,saved=None):
        self.world=world
        world.continuous=True
        self.rng=np.random.default_rng(world.seed)
        self.successes=0; self.rollbacks=0; self.idle_ticks=0
        self.goal=world.goal_serial
        self.frontier=self.watch_frontier=world.goal_progress
        self.anchors=[capture_pose(world)]
        self.last_event=''
        if saved is not None:self.restore(saved)

    def snapshot(self):
        w=self.world
        return dict(seed=w.seed,level=w.level,pose=capture_pose(w),ledger=fields(w,LEDGER),
                    visited=[list(map(int,cell)) for cell in w.visited],
                    edge_paid=sorted(w.edge_paid),recovery_paid=sorted(w.recovery_paid),
                    novel_states=[[[int(v) for v in c],[int(v) for v in q]] for c,q in w.novel_states],
                    footwork=fields(w.footwork,vars(w.footwork)),goal_rng=w.goal_rng.bit_generator.state,
                    rng=self.rng.bit_generator.state,anchors=self.anchors,
                    route=fields(w.route,vars(w.route)),stride=fields(w,('stride_ticks','stride_nav','stride_relief')),
                    course=fields(self,('successes','rollbacks','idle_ticks','goal','frontier','watch_frontier')))

    def restore(self,saved):
        w=self.world
        assign(w,saved['ledger']); restore_pose(w,saved['pose'])
        w.visited={tuple(cell) for cell in saved['visited']}
        w.edge_paid=set(saved['edge_paid']); w.recovery_paid=set(saved['recovery_paid'])
        w.novel_states={(tuple(c),tuple(q)) for c,q in saved.get('novel_states',[])}
        assign(w.footwork,saved['footwork'])
        w.goal_rng.bit_generator.state=saved['goal_rng']; self.rng.bit_generator.state=saved['rng']
        self.anchors=saved['anchors']; assign(self,saved['course'])
        if 'route' not in saved:
            from navigation import DETOUR_ALLOWANCE, DETOUR_POINTS_PER_METRE
            w.retreat_debit=DETOUR_POINTS_PER_METRE*max(0.,w.last_goal_distance-w.best_goal_distance-DETOUR_ALLOWANCE)
        assign(w.route,saved.get('route',{})); assign(w,saved.get('stride',{}))

    def rollback(self):
        w=self.world
        xyz=w.d.qpos[:3]
        pose=min(self.anchors,key=lambda a:np.linalg.norm(xyz-a['xyz'])) if np.isfinite(xyz).all() else self.anchors[-1]
        previous_bearing=w.goal_bearing_error()
        previous_distance=w.last_goal_distance
        restore_pose(w,pose)
        # A safety rollback starts a fresh attempt, not another violation on
        # the first frame. Keep cumulative safety events in the reward ledger.
        w.posture_overlimit_ticks=0
        from body_balance import tilt_deg
        w.posture_tilt_deg=tilt_deg(w.d.xmat[0].reshape(3,3)[2,:])
        w.route.offset=0.; w.route.deadline=-1
        w.route.offer=False; w.route.vote_ticks=0
        w.stride_ticks=0
        # The destination, goal frontier and previous rewards belong to the live
        # task. Rebase distance so the simulator intervention earns zero progress.
        from navigation import APPROACH_POINTS_PER_METRE, DETOUR_ALLOWANCE, DETOUR_POINTS_PER_METRE, TURN_POINTS_PER_RADIAN
        w.last_goal_distance=float(np.linalg.norm(w.target-w.d.qpos[:3]))
        w.best_planar_distance=min(w.best_planar_distance,float(np.linalg.norm(w.target[:2]-w.d.qpos[:2])))
        w.reward+=APPROACH_POINTS_PER_METRE*min(0.,previous_distance-w.last_goal_distance)
        w.reward+=TURN_POINTS_PER_RADIAN*min(0.,previous_bearing-w.goal_bearing_error())
        w.retreat_debit=min(w.retreat_debit,DETOUR_POINTS_PER_METRE*max(0.,w.last_goal_distance-w.best_goal_distance-DETOUR_ALLOWANCE))
        w.goal_hold=0
        footwork=Footwork()
        # Never erase novel poses and successful single-leg footholds on rollback.
        # Only contact timing/airborne transient state is reset.
        footwork.preserve_discoveries(w.footwork)
        w.footwork=footwork
        self.idle_ticks=0; self.rollbacks+=1; self.last_event='връщане'

    def step(self,weights,**commands):
        w=self.world
        if self.goal!=w.goal_serial:  # Manual marker change in Studio.
            self.goal=w.goal_serial
            self.frontier=self.watch_frontier=w.goal_progress; self.idle_ticks=0
        previous_goals=w.goals_reached
        escape=max(w.edge_paid,default=-1); recovery=max(w.recovery_paid,default=-1)
        exploration=w.exploration_credit
        self.last_event=''
        terminal=w.step(weights,**commands)
        if terminal:  # A non-finite physics state cannot advance for another tick.
            self.rollback()
            return True
        self.idle_ticks+=1
        safe=(not w.recovering and not w.jump_stage and not w.roll_stage and not w.edge_active and w.d.xmat[0,8]>.80
              and w.d.qpos[2]>w.terrain_base+.5 and np.count_nonzero(w.foot_load>1e-6)>=3
              and (w.payload_kg<=0 or w.posture_tilt_deg<=15.))
        reached=w.goals_reached>previous_goals
        if reached:
            self.goal=w.goal_serial
        event=''
        if reached:event='цел'
        elif safe and max(w.edge_paid,default=-1)>escape:event='измъкване'
        elif safe and max(w.recovery_paid,default=-1)>recovery:event='самоизправяне'
        elif safe and w.goal_progress-self.frontier>=ACTION_METRES:event='приближаване'
        if event:
            self.frontier=w.goal_progress
            self.successes+=1; self.last_event=event
            if safe:
                self.anchors.append(capture_pose(w)); self.anchors=self.anchors[-MAX_ANCHORS:]
        if event or (safe and (w.goal_progress-self.watch_frontier>=.05 or w.exploration_credit>exploration)):
            self.watch_frontier=w.goal_progress; self.idle_ticks=0
        if self.idle_ticks>=round(STALL_SECONDS/w.h.DT):
            self.rollback()
            return True
        return False
