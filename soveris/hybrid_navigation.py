"""Jointly trained action scorer. A* is one proposal, not the action selector.

Features use observed occupancy, goal/localization, tactile state and colony outputs.
Geometric masks only reject measured collision trajectories. No world mesh queries.
"""
import math
import numpy as np
from .neural import Circuit
from .route_map import key, point

NINPUT=32


def decision_spec():
    c=Circuit(NINPUT);rng=np.random.default_rng(74621)
    hidden=[c.affine(*[(j,float(w)) for j,w in enumerate(rng.normal(0,.15,NINPUT))],activation='tanh') for _ in range(12)]
    # Warm start from useful preferences, all coefficients remain trainable.
    # A* alignment is a feature, never a post-network command override.
    prior=np.full(NINPUT,1e-6)
    prior[0]=.35;prior[1]=1.25;prior[2]=.35;prior[3]=-.2
    prior[4]=-1.5;prior[5]=.22;prior[6]=-.65;prior[7]=.12
    prior[8]=.45;prior[9]=-.06;prior[10]=.12;prior[11]=-.08
    prior[12]=.32;prior[13]=.4;prior[14]=-.25;prior[15]=.15
    out=c.affine(*[(j,float(w)) for j,w in enumerate(prior)],*[(j,float(w)) for j,w in zip(hidden,rng.normal(0,.015,len(hidden)))])
    return c.pack('route_decision',[out],description='Learned ranking of feasible navigation and foot-clearance proposals',
                  formula='32 observed action/context features -> 12 tanh units + trainable skip -> action value')


class HybridDecision:
    def __init__(self):
        self.choice='guide';self.last_tick=-1000;self.previous_position=None;self.motion=0.
        self.recent={};self.last_goal=None;self.report={};self.decisions=0;self.overrides=0
        self.choice_since=-1000;self.route_revision=-1

    def reset_motion(self):
        self.previous_position=None;self.last_tick=-1000;self.recent={}

    def choose(self,s,motor):
        nav=s.navigator;w=s.world;tick=s.steps;pos=w.d.qpos[:3];rot=w.d.xmat[0].reshape(3,3)
        if self.previous_position is not None:
            delta=float(np.linalg.norm(pos[:2]-self.previous_position))
            if delta<.08:self.motion=.95*self.motion+.05*min(1.,delta/.004)
        self.previous_position=pos[:2].copy()
        guide=np.clip(nav.steering,-1,1);goal=(w.target-pos)@rot
        committed=nav.locked and nav.waypoint is not None and tick>=nav.escape_until
        revision_changed=self.route_revision!=nav.route_revision
        if revision_changed:self.route_revision=nav.route_revision;self.last_tick=-1000;self.choice_since=-1000
        goal_xy=goal[:2]/max(.001,np.linalg.norm(goal[:2]))
        if self.last_goal!=w.goal_serial:self.recent={};self.last_goal=w.goal_serial
        # Re-evaluate at 5 Hz; the physical controller continues at 50 Hz.
        if tick-self.last_tick<10 and self.report:
            return np.array(self.report['command']),self.report['lift'],self.report['spread']
        self.last_tick=tick
        options=[('guide',guide,0.,0.),('careful',guide*np.array([.7,.7,1.]),0.,0.),
                 ('motor',np.clip(motor,-1,1),0.,0.)]
        for label,angle in [('forward',0),('left',.8),('right',-.8),('wide_left',1.55),('wide_right',-1.55)]:
            options.append((label,np.array([.65*max(0.,math.cos(angle))**2,.3*math.sin(angle),np.clip(angle*1.6,-1,1)]),0.,0.))
        options.extend([('backward',np.array([-.35,0.,0.]),0.,0.),
                        ('back_left',np.array([-.3,.12,.55]),0.,0.),('back_right',np.array([-.3,-.12,-.55]),0.,0.),
                        ('turn_left',np.array([0.,0.,.65]),0.,0.),('turn_right',np.array([0.,0.,-.65]),0.,0.)])
        if nav.step_lift>0:
            options.append(('step_over',guide,nav.step_lift,0.))
            if nav.spread>0:options.append(('straddle',guide,nav.step_lift,nav.spread))
        obs=nav._obstacle_points
        initial=float(np.linalg.norm(obs-pos[:2],axis=1).min()) if len(obs) else 2.
        stuck=float(np.clip((tick-nav.last_move)/150,0,1))
        colony=[float(s.colony.read(name,1)[0]) for name in ('risk','planning','alternatives','short_memory','prediction_error')]
        ranked=[]
        for name,cmd,lift,spread in options:
            velocity=cmd[:2];speed=float(np.linalg.norm(velocity));direction=velocity/max(.001,speed)
            if committed:
                # The model controls gait/speed/clearance within the committed
                # corridor. A changing action score cannot reverse the route.
                if abs(cmd[2]-guide[2])>.35:continue
                gs=float(np.linalg.norm(guide[:2]))
                if gs>.08:
                    if speed<.04 or float(direction@(guide[:2]/gs))<.8:continue
                elif speed>.12:continue
            # Short prediction of translation only; pure rotation is always a candidate.
            segment=(rot[:2,:2]@velocity)*.5
            sample=pos[:2]+np.linspace(.2,1.,5)[:,None]*segment
            clear=float(np.linalg.norm(obs[:,None,:]-sample[None,:,:],axis=2).min()) if len(obs) else 2.
            blocked=bool(speed>.05 and clear<min(.48,initial-.025))
            if blocked:continue
            unknown=np.mean([key(p) not in nav.cells for p in sample])
            failed=np.mean([key(p) in nav.failures for p in sample])
            visits=float(np.mean([self.recent.get(key(p),0) for p in sample]))
            alignment=1.-float(np.linalg.norm(cmd-guide))/2.5
            low=float(nav.step_lift>0)
            x=np.array([direction@goal_xy if speed>.05 else 0.,alignment,min(clear/1.2,1.),unknown,
                        max(0.,(.7-clear)/.7),speed,failed,float(name==self.choice),
                        stuck*float(cmd[0]<-.05),abs(cmd[2]),float(cmd[0]>0),lift/.13,
                        low*float(lift>0),float(nav.spread>0 and spread>0),min(1.,visits/20),
                        float(cmd@np.clip(motor,-1,1)/3),*colony,
                        float(w.imu.up[2]),float(np.mean(w.foot_load>1e-6)),float(np.mean(w.foot_slip)),
                        min(1.,w.payload_kg/2),self.motion,stuck,min(1.,np.linalg.norm(goal[:2])/8),
                        cmd[0],cmd[1],cmd[2],low],dtype=np.float32)
            score=float(s.route_decision(np.clip(x,-1,1))[0])
            ranked.append((score,name,cmd,lift,spread))
        if not ranked:
            ranked=[(0.,'observe',np.array([0.,0.,.3]),0.,0.)]
        ranked.sort(key=lambda r:r[0],reverse=True);score,name,cmd,lift,spread=ranked[0]
        previous=next((r for r in ranked if r[1]==self.choice),None)
        if previous is not None and not revision_changed:
            if tick-self.choice_since<60 or score<previous[0]+.25:
                score,name,cmd,lift,spread=previous
        if name!=self.choice:self.choice_since=tick
        # When sensors are absent, do not translate into an unseen scene.
        guard=''
        if not nav.cells:cmd=np.array([0.,0.,float(cmd[2]) or .3]);guard='no sensor map: translation blocked'
        if np.linalg.norm(goal[:2])<.25:cmd=np.zeros(3);guard='inside goal radius'
        self.choice=name;self.decisions+=1;self.overrides+=int(name!='guide')
        cell=key(pos);self.recent[cell]=self.recent.get(cell,0)+1
        if len(self.recent)>512:self.recent={k:v for k,v in self.recent.items() if np.linalg.norm(point(k)-pos[:2])<6}
        self.report=dict(mode='hybrid',selector='route_decision neural network',choice=name,score=score,
                         guide_used=name=='guide',guard=guard,command=cmd.tolist(),lift=float(lift),spread=float(spread),
                         route_locked=committed,route_revision=nav.route_revision,
                         heading_point=(pos[:2]+rot[:2,:2]@cmd[:2]).tolist(),
                         alternatives=[dict(action=r[1],score=round(r[0],4)) for r in ranked[:3]],
                         decisions=self.decisions,non_guide_choices=self.overrides)
        return cmd,lift,spread

    def snapshot(self):
        return dict(choice=self.choice,last_tick=self.last_tick,motion=self.motion,last_goal=self.last_goal,
                    previous_position=None if self.previous_position is None else self.previous_position.tolist(),
                    recent=[[int(x),int(y),int(v)] for (x,y),v in self.recent.items()],report=self.report,
                    decisions=self.decisions,overrides=self.overrides,choice_since=self.choice_since,route_revision=self.route_revision)

    @classmethod
    def restore(cls,data):
        obj=cls()
        for k in ('choice','last_tick','motion','last_goal','report','decisions','overrides','choice_since','route_revision'):
            if k in data:setattr(obj,k,data[k])
        if data.get('previous_position') is not None:obj.previous_position=np.array(data['previous_position'])
        obj.recent={(x,y):v for x,y,v in data.get('recent',[])}
        return obj
