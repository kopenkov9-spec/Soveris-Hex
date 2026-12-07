"""Continuous physical sessions and paired validation branches, without timed resets."""
import json
import shutil
from pathlib import Path
import numpy as np
from navigation_course import NavigationCourse,capture_pose


class MotionRecovery:
    def __init__(self,session,course=None,watch=None):
        self.course=course or NavigationCourse(session.world)
        self.position=session.world.d.qpos[:2].copy();self.last_move=session.steps;self.fallen=0
        self.resets=0;self.reason=''
        if watch:
            self.position=np.asarray(watch['position']);self.last_move=watch['last_move']
            self.fallen=watch['fallen'];self.resets=watch['resets'];self.reason=watch['reason']

    def snapshot(self):
        return dict(position=self.position.tolist(),last_move=self.last_move,fallen=self.fallen,resets=self.resets,reason=self.reason)

    def check(self,s,alive):
        w=s.world
        if s.safety.reason=='human stop':return False
        if np.isfinite(w.d.qpos[:2]).all() and np.linalg.norm(w.d.qpos[:2]-self.position)>=.08:
            self.position=w.d.qpos[:2].copy();self.last_move=s.steps
        self.fallen=self.fallen+1 if w.imu.up[2]<.45 else 0
        reason=s.safety.reason or 'physical recovery' if not alive else 'fallen' if self.fallen>=100 else 'stationary for 10 seconds' if s.steps-self.last_move>=500 else ''
        if reason:self.recover(s,reason)
        elif w.imu.up[2]>.9 and np.count_nonzero(w.foot_load>1e-6)>=3 and not (w.recovering or w.jump_stage or w.roll_stage):
            if np.linalg.norm(w.d.qpos[:2]-np.asarray(self.course.anchors[-1]['xyz'])[:2])>.25:
                self.course.anchors.append(capture_pose(w));self.course.anchors=self.course.anchors[-32:]
        return True

    def recover(self,s,reason):
        w=s.world;anchors=self.course.anchors
        choices=[a for a in anchors if np.linalg.norm(np.asarray(a['xyz'])[:2]-w.d.qpos[:2])>=.30]
        chosen=choices[-1] if reason.startswith('stationary') and choices else anchors[-1]
        self.course.anchors=[chosen]
        self.course.rollback();self.course.anchors=anchors
        from .safety import SafetyCore
        s.safety=SafetyCore();w.motors.safety=s.safety;s.done=False
        s.last_goal=w.goal_serial;s.last_distance=float(np.linalg.norm(w.target-w.d.qpos[:3]));s.lidar_frame=None
        s.navigator.path=[];s.navigator.last_plan=-1000;s.navigator.last_position=None
        s.navigator.odometry_position=None;s.navigator.waypoint=None
        s.hybrid.reset_motion()
        s.nav_choice=None;s.nav_choice_since=s.steps;s.last_nav_command.fill(0.)
        s.colony.signals.clear();s.colony.trace.clear()
        for a in s.colony.agents.values():a.net.state.fill(0)
        self.position=w.d.qpos[:2].copy();self.last_move=s.steps;self.fallen=0;self.resets+=1;self.reason=reason


class RollingValidation:
    """Commit the winning branch's END state; next round starts exactly there."""
    def __init__(self,trainer):
        self.root=trainer.directory/'continuation';self.root.mkdir(parents=True,exist_ok=True)
        self.pointer=self.root/'current.json';self.anchor=None
        if self.pointer.exists():
            meta=json.loads(self.pointer.read_text(encoding='utf-8'))
            if meta['world_profile']==trainer.config.world_profile:self.anchor=self.root/meta['slot']
        if self.anchor is None:
            from .hexapod_adapter import HexapodSession
            s=HexapodSession(seed=trainer.config.seed,level=trainer.config.level,world_profile=trainer.config.world_profile,reflexes=trainer.config.reflexes)
            try:
                trainer.layout.apply(s,trainer.theta);s.enable_continuous();self.anchor=self.root/'state_a';s.save(self.anchor)
                self.publish(trainer)
            finally:s.close()

    def publish(self,trainer):
        from .joint_training import atomic_json
        atomic_json(self.pointer,dict(slot=self.anchor.name,world_profile=trainer.config.world_profile,iteration=trainer.iteration))

    def evaluate(self,trainer,theta,seed,stage):
        from .joint_training import physical_rollout
        end=self.root/('candidate' if stage.endswith('candidate') else 'reference') if stage.startswith('validate ') else None
        return trainer.rollout(theta,seed,stage,start_state=self.anchor,end_state=end)

    def commit(self,trainer,accepted):
        source=self.root/('candidate' if accepted else 'reference')
        destination=self.root/('state_b' if self.anchor.name=='state_a' else 'state_a')
        shutil.copytree(source,destination,dirs_exist_ok=True)
        self.anchor=destination;self.publish(trainer)
        data=json.loads((destination/'session.json').read_text(encoding='utf-8'))
        trainer.status_update(continuous_simulated_seconds=data['steps']*.02,
                              continuous_resets=data.get('motion_watch',{}).get('resets',0))
