"""Independent per-leg discovery and foothold credit, using measured physics.

Learning signals are additive only. The module never changes actuator commands,
blocks exploration, resets an episode, or replaces the policy with a gait.
"""
import numpy as np


class Footwork:
    stable_allowance = 2.10    # extra credit for distinct effective footholds per target
    hover_grace = .65          # seconds, longer than a nominal swing
    hover_cost = .45           # points per second per persistently unloaded leg
    slip_cost = 4.0          # penalize measured sliding of loaded feet
    max_slip_speed = 1.5
    POSE_CELLS = 7
    JOINT_MIN = np.array([-1.35, -1.80, .12], dtype=float)
    JOINT_MAX = np.array([1.35, 1.10, np.deg2rad(160.)], dtype=float)

    def __init__(self):
        # Long-lived progress: serialized in navigation_course and kept on rollback.
        self.stable_balance = np.full(6, self.stable_allowance, dtype=float)
        self.seen_poses = np.zeros((6,7,7,7), dtype=np.uint8)
        self.good_poses = np.zeros((6,7,7,7), dtype=np.uint8)
        self.last_discovery_angles = np.zeros((6,3), dtype=float)
        self.tracked = np.zeros(6, dtype=bool)
        self.discoveries = np.zeros(6, dtype=int)
        self.footholds = np.zeros(6, dtype=int)
        self.best_quality = np.zeros(6, dtype=float)
        self.best_angles = np.zeros((6,3), dtype=float)
        self.total = np.zeros(6, dtype=float)
        # Transient episode state, not carried through a physical rollback.
        self.last = np.zeros(6, dtype=float)
        self.previous_contact = np.zeros(6, dtype=bool)
        self.previous_xy = np.zeros((6,2), dtype=float)
        self.previous_z = np.zeros(6, dtype=float)
        self.takeoff_xy = np.zeros((6,2), dtype=float)
        self.takeoff_z = np.zeros(6, dtype=float)
        self.peak = np.zeros(6, dtype=float)
        self.in_swing = np.zeros(6, dtype=bool)
        self.pending = np.zeros(6, dtype=bool)
        self.settle_ticks = np.zeros(6, dtype=int)
        self.travel = np.zeros(6, dtype=float)
        self.landing_peak = np.zeros(6, dtype=float)
        self.unloaded_time = np.zeros(6)
        self.stride_gain = np.zeros(6)

    @classmethod
    def pose_bins(cls, q):
        values = (np.asarray(q, dtype=float)-cls.JOINT_MIN) / (cls.JOINT_MAX-cls.JOINT_MIN)
        return np.clip((values*cls.POSE_CELLS).astype(int), 0, cls.POSE_CELLS-1)

    def next_goal(self):
        """Reopen bounded credit when an actual new marker appears, not per step."""
        self.stable_balance.fill(self.stable_allowance)
        self.interrupt_step()

    def interrupt_step(self):
        self.in_swing.fill(False); self.pending.fill(False); self.stride_gain.fill(0.)
        self.unloaded_time.fill(0.); self.previous_contact.fill(False)

    def preserve_discoveries(self, old):
        """Carry learned milestones across a physics rollback, not its contacts."""
        for name in ('stable_balance','seen_poses','good_poses',
                     'last_discovery_angles','tracked','discoveries','footholds',
                     'best_quality','best_angles','total'):
            if hasattr(old, name):
                setattr(self, name, np.asarray(getattr(old,name)).copy())

    def score(self, contact, xy, relative_z, slip, gain, dt, walking, joints=None):
        """Log exploration. Credit a settled foot for new supported horizontal approach during its step."""
        contact=np.asarray(contact,dtype=bool).reshape(6)
        xy=np.asarray(xy,dtype=float).reshape(6,2)
        z=np.asarray(relative_z,dtype=float).reshape(6)
        slip=np.asarray(slip,dtype=float).reshape(6)
        if not (np.isfinite(xy).all() and np.isfinite(z).all() and np.isfinite(slip).all()
                and np.isfinite(dt) and dt>0):
            raise FloatingPointError('Non-finite foot contact/position/slip in discovery reward')
        q=None if joints is None else np.asarray(joints,dtype=float).reshape(6,3)
        if q is not None and not np.isfinite(q).all():
            raise FloatingPointError('Non-finite joint position in discovery reward')
        earned=np.zeros(6,dtype=float)

        if walking:
            # Novelty is diagnostic: bending joints in the air earns no points.
            if q is not None:
                idx=self.pose_bins(q)
                for i in range(6):
                    if not self.tracked[i]:
                        self.tracked[i]=True
                        self.last_discovery_angles[i]=q[i]
                        continue
                    if np.max(np.abs(q[i]-self.last_discovery_angles[i])) < .13:
                        continue
                    self.last_discovery_angles[i]=q[i]
                    cell=(i,*idx[i]);
                    if not self.seen_poses[cell]:
                        self.seen_poses[cell]=1
                        self.discoveries[i]+=1

            leaving=self.previous_contact & ~contact
            self.in_swing[leaving]=True
            self.stride_gain[leaving]=0.
            self.pending[leaving]=False
            self.stride_gain[self.in_swing | self.pending]+=max(0.,gain)
            self.takeoff_xy[leaving]=self.previous_xy[leaving]
            self.takeoff_z[leaving]=self.previous_z[leaving]
            self.peak[leaving]=0.
            height=np.clip(z-self.takeoff_z,0.,.20)
            self.peak=np.where(self.in_swing & ~contact, np.maximum(self.peak,height),self.peak)
            touching=self.in_swing & contact
            if np.any(touching):
                self.travel[touching]=np.linalg.norm(xy[touching]-self.takeoff_xy[touching],axis=1)
                self.landing_peak[touching]=self.peak[touching]
                self.pending[touching]=(self.travel[touching]>=.025)&(self.peak[touching]>=.018)
                self.settle_ticks[touching]=0
                self.in_swing[touching]=False
            self.pending[~contact]=False
            self.settle_ticks=np.where(self.pending & contact & (slip<.065),
                                       self.settle_ticks+1,0)
            if q is not None:
                idx=self.pose_bins(q)
                for i in np.where(self.pending & (self.settle_ticks>=3))[0]:
                    cell=(i,*idx[i])
                    quality=(min(1.,self.travel[i]/.08)*min(1.,self.landing_peak[i]/.065)
                             * max(.25,1.-slip[i]/.065))
                    credit=quality*min(.15,2.*self.stride_gain[i])
                    earned[i]+=credit  # A repeatable, effective walking step stays useful.
                    if not self.good_poses[cell]:
                        self.good_poses[cell]=1
                        self.footholds[i]+=1
                        award=min(credit,self.stable_balance[i])
                        earned[i]+=award
                        self.stable_balance[i]-=award
                        if quality>self.best_quality[i]:
                            self.best_quality[i]=quality
                            self.best_angles[i]=q[i]
                    self.pending[i]=False
        else:
            # No discovery reward if scripted recovery or externally forced motion.
            self.in_swing.fill(False)
            self.pending.fill(False)
            self.settle_ticks.fill(0)

        # Sliding costs are physical costs, even in scripted phases.
        cost=contact*self.slip_cost*dt*np.clip(slip-.015,0.,self.max_slip_speed)/max(1,np.count_nonzero(contact))
        self.unloaded_time=np.where(walking & ~contact,self.unloaded_time+dt,0.)
        cost+=(self.unloaded_time>self.hover_grace)*self.hover_cost*dt
        self.previous_contact[:]=contact
        self.previous_xy[:]=xy
        self.previous_z[:]=z
        self.last[:]=earned-cost
        self.total+=self.last
        return float(earned.sum()),float(cost.sum())
