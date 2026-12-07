"""Bullet rigid-body backend via Panda3D. No MuJoCo or OpenGL import needed."""
import math
from types import SimpleNamespace
import numpy as np
from panda3d.core import Vec3, Point3, Quat, TransformState, NodePath, loadPrcFileData
from panda3d.bullet import (BulletWorld, BulletRigidBodyNode, BulletBoxShape,
                            BulletSphereShape, BulletCapsuleShape, BulletPlaneShape,
                            BulletHingeConstraint, BulletConvexHullShape, XUp, YUp, ZUp)
from adventure_terrain import CHUNK, FLOOR, HALF_WIDTH, chunk_geometry
from leg_control import expand_joint_targets
# This Panda3D 1.10 setting is read when BulletWorld constructs its solver.
# More contact iterations reduce joint/foot penetration at the cost of CPU.
loadPrcFileData('skyrun-contacts', 'bullet-solver-iterations 24\nbullet-split-impulse true')

def v3(a): return Vec3(*map(float,a))
def rot(axis,angle):
    q=Quat(); q.setFromAxisAngle(math.degrees(angle),v3(axis)); return q
def mat(q): return np.column_stack([list(q.xform(Vec3(1,0,0))),list(q.xform(Vec3(0,1,0))),list(q.xform(Vec3(0,0,1)))])
def transform(pos,q=None): return TransformState.makePosQuatScale(v3(pos),q or Quat.identQuat(),Vec3(1))

# Two tubular dorsal guards carry the chassis across its square shoulder when
# rolled. These are passive colliders fixed to the shell, not actuators.
def roll_guards():
    arc=np.linspace(-1.8,1.8,11)
    return np.array([[[x,-.11,.04],
                      *[[x,.26*math.sin(a),.10+.26*math.cos(a)] for a in arc],
                      [x,.11,.04]] for x in (-.11,.11)])

GUARD_PATHS=roll_guards()
GUARD_RADIUS=.012

class BulletHexapod:
    recovery_step_cost=.04
    foot_radius=.027
    foot_pad_span=0.  # Distance between the centres of the two rounded ends.
    foot_friction=1.4
    foot_studs=()
    def __init__(self,seed,level,mode='residual',*,defer_reset=False):
        # Delayed import avoids circular dependency at module load.
        import hexapod as h
        self.h=h; self.seed=seed; self.level=level; self.blocks=h.terrain(seed,level); self.mode=mode; self.model=None; self.bodyid=0
        self.navigation=mode=='navigation'
        self.adventure=mode in ('adventure','navigation'); self.terrain_base=FLOOR if self.adventure else 0.
        self.recovery_weights=None
        if mode!='recovery':
            path=h.RUN/'studio_recovery'/f'best_level{level}.npz'
            if not path.exists():path=h.RUN/'studio_recovery'/'latest.npz'
            if not path.exists():path=h.RECOVERY_STARTER
            if path.exists():
                try:self.recovery_weights=h.load(path)[0]
                except (OSError,ValueError):pass
            if self.recovery_weights is None:self.recovery_weights=h.init_policy()
        if not defer_reset:self.reset()

    def pad_shapes(self):
        pad=(BulletCapsuleShape(self.foot_radius,self.foot_pad_span,YUp)
             if self.foot_pad_span else BulletSphereShape(self.foot_radius))
        offset=[self.h.L2,0,0]
        shapes=[(pad,offset)]
        for vertices in self.foot_studs:
            hull=BulletConvexHullShape()
            hull.setMargin(.0005)
            for vertex in vertices:hull.addPoint(Point3(*map(float,vertex)))
            shapes.append((hull,offset))
        return shapes

    def rigid(self,name,mass,shapes,pos,quat=None,friction=1.):
        node=BulletRigidBodyNode(name); node.setMass(mass); node.setFriction(friction); node.setLinearDamping(.05); node.setAngularDamping(.08)
        for shape,offset in shapes: node.addShape(shape,transform(offset))
        if name=='shell' and self.has_guards:
            for path in GUARD_PATHS:
                for start,end in zip(path,path[1:]):
                    delta=end-start
                    angle=-math.atan2(delta[1],delta[2])
                    node.addShape(BulletCapsuleShape(GUARD_RADIUS,float(np.linalg.norm(delta)),ZUp),
                                  transform((start+end)/2,rot([1,0,0],angle)))
        npth=self.root.attachNewNode(node); npth.setPos(v3(pos)); npth.setQuat(quat or Quat.identQuat()); self.world.attachRigidBody(node)
        if mass:
            node.setDeactivationEnabled(False)
            # Fast feet must not tunnel through a ledge during a jump.
            if self.adventure:
                node.setCcdMotionThreshold(.012)
                node.setCcdSweptSphereRadius(.013)
        return npth

    def close(self):
        if hasattr(self,'world'):
            for joint in self.hinges: self.world.removeConstraint(joint)
            for node in self.world.getRigidBodies(): self.world.removeRigidBody(node)
            self.root.removeNode()
            self.hinges=[]; self.legs=[]; self.chunks={}
            if hasattr(self,'tiles'):self.tiles={}
            self.body=NodePath()
            del self.world
            TransformState.garbageCollect()

    def reset(self):
        h=self.h
        self.close()
        self.root=NodePath('physics'); self.world=BulletWorld(); self.world.setGravity(Vec3(0,0,-9.81)); self.hinges=[]; self.legs=[]
        self.rigid('ground',0,[(BulletPlaneShape(Vec3(0,0,1),0),[0,0,0])],[0,0,self.terrain_base])
        self.chunks={}; self.gaps=[]; self.chunk_index=None
        if self.adventure:
            self.stream_terrain(0.)
        else:
            for i,(x,y,sx,sy,ht,ang) in enumerate(self.blocks):
                self.rigid(f'rock{i}',0,[(BulletBoxShape(Vec3(sx,sy,ht/2)),[0,0,0])],[x,y,ht/2],rot([0,1,0],ang))
        self.has_guards=self.navigation or self.mode=='recovery'
        p0=np.array([0.,0.,.27])
        q0=h.gait(0).reshape(6,3)
        if self.navigation:
            # Initial placement only. Start all six soles above their supports,
            # including on an incline, before handing control to Bullet.
            feet_xy=.26*h.LEG_DIRECTIONS
            ground=self.height_at(h.HIP+feet_xy)
            floor=self.height_at(np.zeros((1,2)))[0]
            p0[2]+=floor
            q0=h.inverse_kinematics(feet_xy[:,0],feet_xy[:,1],
                    np.clip(ground+.035-p0[2],-.315,-.115),navigation=True).reshape(6,3)
        self.body=self.rigid('shell',1.0,[(BulletBoxShape(Vec3(.18,.115,.055)),[0,0,0])],p0)
        pitch_frame=rot([1,0,0],-math.pi/2)
        def hinge(parent,child,pivot,parent_frame,child_frame,limits):
            j=BulletHingeConstraint(parent.node(),child.node(),transform(pivot,parent_frame),transform([0,0,0],child_frame),True)
            # Beam rotation convention checked in sync: Bullet's reference-frame-A uses positive q.
            j.setLimit(math.degrees(limits[0]),math.degrees(limits[1])); self.world.attachConstraint(j,True); self.hinges.append(j)
        pads=self.pad_shapes()
        for i,(hip,angle) in enumerate(zip(h.HIP,h.ANGLES)):
            yaw,hipq,knee=q0[i]; radial=rot([0,0,1],angle); cq=radial*rot([0,0,1],yaw)
            cp=p0+np.array([*hip,0]); c=self.rigid(f'coxa{i}',.10,[(BulletCapsuleShape(.023,max(.006,h.COXA-.046),XUp),[h.COXA/2,0,0])],cp,cq)
            fp=cp+np.array(cq.xform(Vec3(h.COXA,0,0))); fq=rot([0,1,0],hipq)*cq
            f=self.rigid(f'femur{i}',.16,[(BulletCapsuleShape(.023,h.L1-.046,XUp),[h.L1/2,0,0])],fp,fq)
            tp=fp+np.array(fq.xform(Vec3(h.L1,0,0))); tq=rot([0,1,0],knee)*fq
            t=self.rigid(f'tibia{i}',.15,[(BulletCapsuleShape(.018,h.L2-.036,XUp),[h.L2/2,0,0]),
                                          *pads],tp,tq,self.foot_friction)
            hinge(self.body,c,[*hip,0],radial,Quat.identQuat(),(h.NAV_JOINT_MIN[0],h.NAV_JOINT_MAX[0]) if self.navigation else (-.85,.85))
            hinge(c,f,[h.COXA,0,0],pitch_frame,pitch_frame,(-1.8,1.1))
            knee_limits=(h.NAV_JOINT_MIN[2],h.NAV_JOINT_MAX[2]) if self.navigation else (.15,2.35)
            hinge(f,t,[h.L1,0,0],pitch_frame,pitch_frame,knee_limits)
            self.legs.append((c,f,t))
        self.d=SimpleNamespace(qpos=np.zeros(25),qvel=np.zeros(24),xmat=np.zeros((1,9)),sensordata=np.zeros(6))
        self.phase=0.; self.prev=np.zeros(h.ACT); self.n=0; self.reward=0.; self.last_q=None; self.energy=0.; self.sync()
        for _ in range(15): self.motor(q0.ravel()); self.advance()
        self.start=float(self.d.qpos[0]); self.phase=0.; self.prev=np.zeros(h.ACT); self.n=0; self.reward=0.
        self.recovering=False; self.recovery_ticks=0; self.stable_ticks=0; self.recoveries=0; self.falls=0; self.recovery_success=False; self.recovery_side=1
        self.jump_stage=0; self.jump_cooldown=0; self.air_ticks=0; self.airborne=False
        self.jump_count=0; self.gaps_crossed=0; self.max_x=self.start; self.pending_gap=None
        self.reward_frontier=self.start; self.reverse=False; self.retreat_distance=0.
        self.motion=np.array([1.,0.,0.]); self.nav_active=False; self.phase_direction=1; self.jump_direction=np.array([1.,0.]); self.takeoff_y=0.
        self.edge_active=False; self.edge_ticks=0; self.edge_safe_ticks=0; self.edge_origin=None; self.edge_paid=set(); self.edge_escapes=0
        self.takeoff_x=0.; self.takeoff_z=0.; self.peak_z=0.; self.was_grounded=True
        self.grounded=True
        if self.mode=='recovery':
            rng=np.random.default_rng(self.seed); side=1 if self.seed%2 else -1
            ranges=[(55,110),(75,140),(90,170),(95,179),(105,179)]
            severity=math.pi if self.level>=3 and self.seed%4==0 else math.radians(rng.uniform(*ranges[self.level]))
            # At the hardest level, some episodes begin directly among obstacles.
            if self.level==4 and self.seed%2:
                offset=Vec3(float(rng.uniform(.55,1.8)),float(rng.uniform(-.18,.18)),0.)
                for node in [self.body]+[n for leg in self.legs for n in leg]:
                    node.setPos(node.getPos()+offset)
                self.sync(); self.start=float(self.d.qpos[0])
            self.flip(side*severity,math.radians(rng.uniform(-12,12)))

    def stream_terrain(self,x):
        """Keep only a sliding window of physical obstacles around the robot."""
        index=math.floor(x/CHUNK)
        if index==self.chunk_index:return
        self.chunk_index=index
        wanted=set(range(index-2,index+4))
        for old in list(self.chunks):
            if old not in wanted:
                _,nodes,_=self.chunks.pop(old)
                for node in nodes:
                    self.world.removeRigidBody(node.node()); node.removeNode()
        for chunk in sorted(wanted-self.chunks.keys()):
            rows,gaps=chunk_geometry(self.seed,self.level,chunk); nodes=[]
            for i,(x,y,sx,sy,ht,ang) in enumerate(rows):
                nodes.append(self.rigid(f'terrain{chunk}_{i}',0,[(BulletBoxShape(Vec3(sx,sy,ht/2)),[0,0,0])],[x,y,self.terrain_base+ht/2],rot([0,1,0],ang)))
            self.chunks[chunk]=(rows,nodes,gaps)
        self.blocks=np.concatenate([self.chunks[k][0] for k in sorted(self.chunks)])
        self.gaps=[g for k in sorted(self.chunks) for g in self.chunks[k][2]]

    def flip(self,roll=math.pi,pitch=0.):
        """Intentional test disturbance, moving all rigid bodies together; no reset during recovery."""
        h=self.h; target=rot([1,0,0],roll)*rot([0,1,0],pitch); inverse=Quat(self.body.getQuat()); inverse.invertInPlace(); q=inverse*target; center=np.array(self.body.getPos()); nodes=[self.body]+[n for leg in self.legs for n in leg]
        # Panda composes left to right. Rotate each link and its position by
        # the same world rotation so a manual flip preserves all joint angles.
        poses=[(node, np.array(q.xform(v3(np.array(node.getPos())-center))), node.getQuat()*q) for node in nodes]
        minz=min(0.,float(np.min(GUARD_PATHS@mat(target)[2]))-GUARD_RADIUS) if self.has_guards else 0.
        for i,(_,p,quat) in enumerate(poses[1:]):
            length=[h.COXA,h.L1,h.L2][i%3]; end=p+np.array(quat.xform(Vec3(length,0,0))); minz=min(minz,p[2]-.03,end[2]-.03)
        center[2]=max(.12,-minz+.10)+float(self.height_at(center[None,:2])[0])
        for node,p,quat in poses:
            node.setPos(v3(center+p)); node.setQuat(quat); node.node().setLinearVelocity(Vec3(0)); node.node().setAngularVelocity(Vec3(0)); node.node().clearForces(); node.node().setActive(True)
        self.last_q=None; self.sync(); self.begin_recovery()

    def begin_recovery(self):
        self.recovering=True; self.recovery_ticks=0; self.stable_ticks=0; self.falls+=1; self.recovery_success=False
        self.jump_stage=0; self.airborne=False; self.air_ticks=0
        self.righting_phase='push'
        self.edge_active=False; self.edge_ticks=0; self.edge_safe_ticks=0
        # Gravity in body coordinates tells us which side to push. Near exact inversion choose a side.
        gy=float(self.d.xmat[0].reshape(3,3)[2,1]); self.recovery_side=1 if gy>=0 else -1

    def recovery_target(self,a):
        """Learned residual on a simple asymmetric leverage maneuver, no external force."""
        m=self.d.xmat[0].reshape(3,3); up=float(m[2,2]); side=self.recovery_side
        target=np.zeros((6,3)); push=(self.h.HIP[:,1]*side)>0
        if self.has_guards:
            if up>.70:
                self.righting_phase='stand'
            elif self.righting_phase=='push' and up>-.12:
                self.righting_phase='tuck'
            if self.righting_phase=='stand':
                base=self.h.stance(-.235)
            elif self.righting_phase=='tuck':
                target[:]=[0,1.08,2.33]
                # Sweep knees toward the longitudinal axis. A knee left out
                # sideways can act as a kickstand and stop the roll on its side.
                target[:,0]=np.where(self.h.HIP[:,0]>=0,-1,1)*np.sign(self.h.HIP[:,1])*.80
                base=target.ravel()
            else:
                target[push]=[0,-1.8,.18]
                target[~push]=[0,1.08,2.33]
                base=target.ravel()
            if self.navigation:
                # Recovery gets the SAME per-joint authority as locomotion.
                return expand_joint_targets(base.reshape(6,3),a,self.h.NAV_JOINT_MIN,self.h.NAV_JOINT_MAX).ravel()
            return base+a*np.tile([.035,.045,.045],6)
        # Extend the high-side legs above the inverted shell, fold opposite legs.
        target[push]=[0,-1.80,.15]; target[~push]=[0,1.,2.30]
        if up>.15:
            target[:]=self.h.gait(0).reshape(6,3)
        # Allow the model to discover altered leverage, timing and footholds.
        return (target+a.reshape(6,3)*np.array([.55,.85,.95])).ravel()

    def recovery_step(self,w,command=None):
        h=self.h; d=self.d; old=float(d.xmat[0].reshape(3,3)[2,2])
        a=h.policy(self.observation(),w) if command is None else command[:h.ACT]
        limits=np.column_stack((h.NAV_JOINT_MIN,h.NAV_JOINT_MAX)) if self.navigation else np.array([[-.85,.85],[-1.8,1.1],[.15,2.35]])
        self.motor(np.clip(self.recovery_target(a),np.tile(limits[:,0],6),np.tile(limits[:,1],6))); self.phase=(self.phase+h.DT*.8)%1
        self.advance(); self.n+=1; self.recovery_ticks+=1
        up=float(d.xmat[0].reshape(3,3)[2,2]); ground=self.height_at(d.qpos[None,:2])[0]; clearance=d.qpos[2]-ground
        stable=up>.80 and clearance>.13 and np.linalg.norm(d.qvel[3:6])<3.0
        if self.has_guards:
            stable=stable and np.count_nonzero(d.sensordata)>=3
        self.stable_ticks=self.stable_ticks+1 if stable else 0
        r=.07*(up+1)+.025*min(1.,max(0.,clearance/.20)) + .18*(up-old)-.002*self.energy
        self.reward+=r; self.prev=a
        if self.stable_ticks>=12:
            self.recovering=False; self.recovery_success=True; self.recoveries+=1; self.reward+=32.+8.*max(0,1-self.recovery_ticks/400); self.phase=0.; self.prev=np.zeros(h.ACT)
            if self.navigation:self.reset_gait_handoff()
            return True
        if self.recovery_ticks%110==0:
            if not self.has_guards:self.recovery_side*=-1
            elif up<.35:
                self.righting_phase='push'
                self.recovery_side=-self.recovery_side if abs(d.xmat[0,7])<.25 else (1 if d.xmat[0,7]>0 else -1)
        return False

    def sync(self):
        # Headless Bullet and the Tk preview do not run Panda's task manager.
        # Each substep interns new body transforms in Panda's native cache.
        if self.n % 32 == 31:
            TransformState.garbageCollect()
        h=self.h; node=self.body.node(); q=self.body.getQuat(); r=mat(q)
        self.d.qpos[:3]=list(self.body.getPos()); self.d.qpos[3:7]=[q.getR(),q.getI(),q.getJ(),q.getK()]; self.d.xmat[0]=r.ravel()
        self.d.qvel[:3]=list(node.getLinearVelocity()); self.d.qvel[3:6]=list(node.getAngularVelocity())
        angles=np.deg2rad([j.getHingeAngle() for j in self.hinges]); self.d.qpos[7:]=angles
        if self.last_q is not None:self.d.qvel[6:]=(angles-self.last_q)/h.DT
        self.last_q=angles.copy(); self.feet=np.array([list(t.getPos()+t.getQuat().xform(Vec3(h.L2,0,0))) for c,f,t in self.legs])
        # Foot contact observation, not the source of contact forces (Bullet computes those).
        if not self.navigation:self.d.sensordata[:]=np.where(self.feet[:,2]-.033<=self.height_at(self.feet[:,:2])+.012,15.,0.)

    def motor(self,target):
        q=self.d.qpos[7:]; vmax=18 if self.adventure else 12
        velocity=np.clip(16*(target-q)-.25*self.d.qvel[6:],-vmax,vmax)
        self.energy=float(np.mean(abs(velocity*self.d.qvel[6:])))*.25
        for j,vel in zip(self.hinges,velocity): j.enableAngularMotor(True,float(vel),.10 if self.adventure else .06)

    def advance(self):
        self.world.doPhysics(self.h.DT,self.h.SUBSTEPS,self.h.DT/self.h.SUBSTEPS)
        self.sync()

    def height_at(self,pos):
        if not len(self.blocks):return np.full(len(pos),self.terrain_base)
        b=self.blocks; mask=(abs(pos[:,None,0]-b[:,0])<=b[:,2]) & (abs(pos[:,None,1]-b[:,1])<=b[:,3])
        return self.terrain_base+np.max(np.where(mask,b[:,4],0.),axis=1)

    def observation(self):
        h=self.h; d=self.d; m=d.xmat[0].reshape(3,3)
        samples=h.SAMPLE
        if self.adventure and getattr(self,'nav_active',False) and np.linalg.norm(self.motion[:2])>.15:
            heading=math.atan2(self.motion[1],self.motion[0]); c,s=math.cos(heading),math.sin(heading)
            samples=samples@np.array([[c,s],[-s,c]])
        pos=samples@m[:2,:2].T+d.qpos[:2]
        surface=self.height_at(d.qpos[None,:2])[0] if self.adventure else 0.
        heights=(self.height_at(pos)-surface)*6
        return np.clip(np.concatenate([m[2,:],m.T@d.qvel[:3],d.qvel[3:6]*.3,[(d.qpos[2]-surface)*3,math.sin(2*math.pi*self.phase),math.cos(2*math.pi*self.phase)],d.qpos[7:],d.qvel[6:]*.12,np.tanh(d.sensordata*.05),heights,[m[0,0],m[1,0],d.qpos[1],1.]]),-4,4).astype(np.float32)

    def ground_contact(self):
        # Test real Bullet contacts (not just rendered foot positions).
        for manifold in self.world.getManifolds():
            n0,n1=manifold.getNode0(),manifold.getNode1()
            if not hasattr(n0,'getMass') or not hasattr(n1,'getMass'):continue
            if (n0.getMass()==0)==(n1.getMass()==0):continue
            if any(p.getDistance()<=.003 for p in manifold.getManifoldPoints()):return True
        return False

    def request_jump(self):
        """Test the same motor maneuver available to the learned controller."""
        if self.adventure and not self.recovering and self.jump_stage==0 and self.jump_cooldown==0 and self.grounded:
            delta=self.motion[:2].copy(); length=np.linalg.norm(delta)
            self.jump_direction=delta/max(length,.001) if length>.15 else np.array([1.,0.])
            self.jump_stage=1; return True
        return False

    def adventure_target(self,a,nav=None):
        h=self.h
        # The common yaw output also acts as a learned direction command.
        # Hysteresis prevents alternate forward/backward steps at the threshold.
        direction=float(np.mean(a.reshape(6,3)[:,0]))
        nav=np.zeros(3) if nav is None else np.asarray(nav)
        if not self.jump_stage and self.grounded:
            self.reverse=direction<(-.12 if self.reverse else -.22)
            self.nav_active=bool(np.max(np.abs(nav))>.035)
            if self.nav_active:
                self.motion=np.array([np.clip(1.+2.*nav[0],-1.,1.),nav[1],nav[2]],dtype=float)
                self.reverse=bool(self.motion[0]<-.15)
                self.phase_direction=1
            else:
                self.motion=np.array([-1. if self.reverse else 1.,0.,0.])
                self.phase_direction=-1 if self.reverse else 1
        # The controller decides if and when to initiate a coordinated push.
        # No velocity injection, external force, or pose teleport is used.
        if np.mean(a.reshape(6,3)[:,2])>.18:self.request_jump()
        if self.jump_stage:
            t=self.jump_stage; self.jump_stage+=1
            # A jump can be aimed along either body axis. Legacy forward
            # behaviour remains unchanged until a new navigation head is used.
            dx,dy=self.jump_direction if self.nav_active else (1.,0.)
            if t<=10:
                base=h.stance(-.135,.055*dx,.055*dy)
            elif t<=19:
                base=h.stance(-.35,-.105*dx,-.105*dy)
            else:
                base=h.stance(-.24,.03*dx,.03*dy)
            if t>=26:self.jump_stage=0; self.jump_cooldown=28
            return base+a*np.tile([.18,.22,.22],6)
        self.jump_cooldown=max(0,self.jump_cooldown-1)
        residual=a.copy()
        if self.reverse and not self.nav_active:
            residual.reshape(6,3)[:,0]-=direction
        travel=self.motion[:2] if self.nav_active else (1.,0.)
        turn=self.motion[2] if self.nav_active else 0.
        result=h.gait(self.phase,residual*.6,travel,turn)+residual*np.tile([.30,.48,.48],6)
        return result

    def adventure_metrics(self,x0):
        d=self.d; x,z=d.qpos[0],d.qpos[2]
        contact=self.ground_contact(); bonus=0.
        if not contact:
            if self.was_grounded:
                self.takeoff_x=x; self.takeoff_y=d.qpos[1]; self.takeoff_z=z; self.peak_z=z; self.air_ticks=0
            self.air_ticks+=1; self.peak_z=max(self.peak_z,z)
            self.airborne=self.air_ticks>=3
        else:
            if self.air_ticks>=3 and self.peak_z-self.takeoff_z>.035 and math.hypot(x-self.takeoff_x,d.qpos[1]-self.takeoff_y)>.035 and d.xmat[0].reshape(3,3)[2,2]>.65:
                self.jump_count+=1
                # A jump only pays for new ground, never repeated hops in place.
                bonus+=1.2*max(0.,min(x-self.takeoff_x,x-self.reward_frontier,.5))
            self.airborne=False; self.air_ticks=0
        self.was_grounded=contact; self.grounded=contact
        # Credit only first forward crossing above the upper surface; no
        # reward for oscillating back and forth or for falling into a gap.
        for lo,hi in self.gaps:
            if self.max_x<hi<=x and x0<hi and z>-.09:
                self.pending_gap=hi
        if self.pending_gap is not None and contact and x>self.pending_gap+.10 and z>self.height_at(d.qpos[None,:2])[0]+.12 and d.xmat[0].reshape(3,3)[2,2]>.65:
            self.gaps_crossed+=1;bonus+=8.;self.pending_gap=None
        self.max_x=max(x,self.max_x)
        self.retreat_distance+=max(0.,float(x0-x))
        return bonus

    def adventure_reward(self,x0,up,a):
        """Pay once for reaching safe new ground, never punish a tactical retreat."""
        x=float(self.d.qpos[0]); y=float(self.d.qpos[1])
        bonus=self.adventure_metrics(x0)
        # Airborne overshoot or falling into a pit is not a new safe waypoint.
        surface=self.height_at(self.d.qpos[None,:2])[0]
        if self.grounded and up>.60 and self.d.qpos[2]>surface+.10 and self.d.qpos[2]>-.09:
            gain=max(0.,x-self.reward_frontier)
            self.reward_frontier=max(x,self.reward_frontier)
            bonus+=12.*gain
        # Tiny time/energy cost avoids rewarding camping, spinning or shuffling.
        return bonus-.006-.005*(1.-up)-.012*max(0.,abs(y)-(HALF_WIDTH-.45))-.0015*self.energy-.008*np.mean((a-self.prev)**2)

    def edge_escape(self,up,surface):
        """Keep the navigation policy in charge while supported by a bank."""
        if not self.adventure:return 0.,False
        d=self.d; heights=self.height_at(self.feet[:,:2]); bank=heights>self.terrain_base+.18
        supported=bank & (d.sensordata>0)
        hanging=self.grounded and bool(supported.any()) and (
            (surface<self.terrain_base+.18 and (up<.80 or d.qpos[2]<float(np.max(heights[supported]))+.10))
            or (not bank.all() and d.qpos[2]<float(np.max(heights[supported]))+.10))
        if hanging and not self.edge_active:
            self.edge_active=True;self.edge_ticks=0;self.edge_safe_ticks=0
            # One bonus per obstacle area, not per repeated deliberate fall.
            self.edge_origin=(int(math.floor(d.qpos[0]/.75)),int(math.floor(d.qpos[1]/.75)))
            self.edge_paid={k for k in self.edge_paid if abs(k[0]-self.edge_origin[0])<24}
        if not self.edge_active:return 0.,False
        self.edge_ticks+=1
        safe=self.grounded and up>.65 and surface>self.terrain_base+.18 and d.qpos[2]>surface+.12
        self.edge_safe_ticks=self.edge_safe_ticks+1 if safe else 0
        if self.edge_safe_ticks>=8:
            self.edge_active=False;self.edge_escapes+=1
            bonus=0.
            if self.edge_origin not in self.edge_paid:
                self.edge_paid.add(self.edge_origin);bonus=2.0
            return bonus,False
        if self.edge_ticks>=int(4./self.h.DT):
            self.edge_active=False
            return 0.,True
        return 0.,False

    def step(self,w,*,command=None,phase_rates=None):
        h=self.h; d=self.d; x0=d.qpos[0]
        if self.adventure:
            if not np.isfinite(d.qpos).all() or (d.qpos[2]<self.terrain_base+.20 and not getattr(self,'continuous',False)) or (not self.navigation and abs(d.qpos[1])>HALF_WIDTH+.35):
                self.reward-=8.;return True
            self.stream_terrain(x0)
        if self.mode=='recovery':
            return self.recovery_step(w) or self.recovery_ticks>=int(8/h.DT)
        if self.recovering:
            rw=self.recovery_weights
            previous_reward=self.reward
            success=self.recovery_step(rw,command)
            self.reward=previous_reward-self.recovery_step_cost  # Recovery must not reward deliberate falls in locomotion.
            # A recovered robot continues its original episode without restoring its pose.
            return (not getattr(self,'continuous',False) and not success and self.recovery_ticks>=int(8/h.DT)) or not np.isfinite(d.qpos).all()
        out=h.policy(self.observation(),w,full=self.adventure,navigation=self.navigation) if command is None else command
        a=out[:h.ACT]
        if self.navigation:target=self.adventure_target(a,out[h.ACT:],phase_rates=phase_rates)
        elif self.adventure:target=self.adventure_target(a,out[h.ACT:])
        else:target=h.gait(self.phase,a) if self.mode=='residual' else np.tile([0,-.15,1.25],6)+a*np.tile([.8,1,1.05],6)
        lower,upper=(h.NAV_JOINT_MIN,h.NAV_JOINT_MAX) if self.navigation else ([-.85,-1.5,.15],[.85,1.1,2.35])
        self.motor(np.clip(target.reshape(6,3),lower,upper).ravel())
        direction=self.phase_direction if self.adventure and not self.jump_stage else 1
        self.phase=(self.phase+direction*h.DT*h.GAIT_HZ)%1
        self.advance(); up=d.xmat[0].reshape(3,3)[2,2]; self.n+=1
        r=self.adventure_reward(x0,up,a) if self.adventure else (d.qpos[0]-x0)*12+.018*up-.022*abs(d.qpos[1])-.002*self.energy-.012*np.mean((a-self.prev)**2)
        self.prev=a
        surface=self.height_at(d.qpos[None,:2])[0] if self.adventure else 0.
        low=(d.qpos[2]-surface<.075 and self.grounded) if self.adventure else d.qpos[2]<.105
        escape_bonus,edge_timeout=self.edge_escape(up,surface)
        r+=escape_bonus
        if not getattr(self,'roll_stage',0) and (edge_timeout or ((up<.35 or low) and not self.edge_active)):
            if self.navigation:self.reward+=r  # Include this motor step in the navigation reward ledger.
            self.begin_recovery(); self.reward-=3; return False
        done=not np.isfinite(d.qpos).all() or (not self.navigation and abs(d.qpos[1])>(HALF_WIDTH+.15 if self.adventure else 1.25)) or (not self.adventure and d.qpos[0]>6.5)
        if done and (self.adventure or d.qpos[0]<=6.5):r-=3
        self.reward+=r; return done

    def episode(self,w,steps):
        self.reset()
        for _ in range(steps):
            if self.h.stop_requested():break
            if self.step(w):break
        if self.mode=='recovery': return self.reward,float(self.recovery_success),self.n
        if self.adventure:return self.reward,float(self.d.qpos[0]-self.start),self.n,self.jump_count,self.gaps_crossed
        return self.reward,float(self.d.qpos[0]-self.start),self.n

    def visual_legs(self):
        return [[list(c.getPos()),list(f.getPos()),list(t.getPos()),list(self.feet[i])] for i,(c,f,t) in enumerate(self.legs)]

    def visual_guards(self):
        if not self.has_guards:return ()
        return GUARD_PATHS@self.d.xmat[0].reshape(3,3).T+self.d.qpos[:3]
