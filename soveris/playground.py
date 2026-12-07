"""Independent partially observed 2D world. Randomness is in worlds, never abilities."""
import math
import numpy as np
from .runtime import Colony
from .library import build_library
from .neural import Network


class Playground:
    def __init__(self,seed=1):
        rng=np.random.default_rng(seed);self.seed=seed;self.t=0.;self.steps=0
        self.position=np.array([.15,float(rng.uniform(-.3,.3))]);self.velocity=np.zeros(2)
        self.goal=np.array([3.5,float(rng.uniform(-1,1))]);self.distance=np.linalg.norm(self.goal-self.position)
        self.obstacles=[(np.array([1.2,rng.uniform(-.3,.3)]),.23),(np.array([2.35,rng.uniform(-.5,.5)]),.3)]
        self.hazard=np.array([1.9,-.85]);self.hazard_radius=.28
        self.cue=float(rng.choice([-1,1]));self.cue_visible=True
        self.switch=np.array([1.6,.8]);self.gate_open=False;self.switch_events=0
        self.contacts=0;self.hazards=0;self.goals=0;self.reward=0.;self.effort=0.;self.path=[self.position.copy()]
        self.colliding=False;self.last_progress=0.;self.dt=.02

    def solid(self,p):
        if abs(p[1])>1.5 or p[0]<-.5 or p[0]>4:return True
        for center,radius in self.obstacles:
            if np.linalg.norm(p-center)<radius+.06:return True
        # A visible moving gate is opened by contact with an unlabelled switch.
        if not self.gate_open and 2.7<p[0]<2.8 and -.65<p[1]<.65:return True
        return False

    def clearance(self,angle):
        ray=np.array([math.cos(angle),math.sin(angle)])
        for d in np.linspace(.08,.9,12):
            if self.solid(self.position+ray*d):return d/.9
        return 1.

    def observe(self):
        goal=np.clip((self.goal-self.position)/4,-1,1)
        cue=self.cue if self.t<.3 else 0.
        # These are local range and proprioceptive observations; hidden switch rules are not exposed.
        return np.array([*goal,*self.velocity,self.clearance(0),self.clearance(math.pi/3),self.clearance(-math.pi/3),
                         1.,1.,float(self.colliding),self.effort,1.,cue,self.last_progress,0.,1.,float(self.t<.3)],np.float32)

    def step(self,action):
        action=np.clip(np.asarray(action,float),-1,1)
        if action.shape!=(2,) or not np.isfinite(action).all():raise ValueError('Invalid playground action')
        self.velocity=.5*self.velocity+.5*action
        proposed=self.position+self.velocity*self.dt
        self.colliding=self.solid(proposed)
        if self.colliding:self.contacts+=1;self.velocity*=0.
        else:self.position=proposed
        if np.linalg.norm(self.position-self.switch)<.2 and not self.gate_open:
            self.gate_open=True;self.switch_events+=1
        if np.linalg.norm(self.position-self.hazard)<self.hazard_radius:self.hazards+=1
        distance=float(np.linalg.norm(self.goal-self.position))
        self.last_progress=float(np.clip((self.distance-distance)/self.dt,-1,1));self.distance=distance
        self.reward+=self.last_progress*self.dt-.01*self.colliding
        self.effort=float(np.mean(action*action))
        self.t+=self.dt;self.steps+=1
        if self.steps%5==0:self.path.append(self.position.copy())
        return distance<.15

    def metrics(self):
        return dict(seed=self.seed,steps=self.steps,distance=self.distance,collision_ticks=self.contacts,hazard_ticks=self.hazards,
                    reward=self.reward,success=self.distance<.15,switch_events=self.switch_events,position=self.position.tolist())


def monolithic_spec(specs):
    """Single recurrent sparse neural graph with the same cognitive coefficients.

    Message outputs become recurrent neurons. It is an architectural control,
    not an independently trained competitor. No analytical task oracle is used.
    """
    specs=[s for s in specs if s['group'] in ('cognitive','body')]
    nin=19;offset=nin;memory={};published={}
    for spec in specs:
        memory[spec['name']]=list(range(offset,offset+spec['states']));offset+=spec['states']
        published[spec['name']]=list(range(offset,offset+len(spec['outputs'])));offset+=len(spec['outputs'])
    nstate=offset-nin;nodes=[];state_outputs=[];current_outputs={}
    for spec in specs:
        remap=[]
        for source,index in spec['ports']:
            remap.append(index if source=='sensor' else 17 if source=='clock' else 18 if source=='load' else published[source][index])
        remap.extend(memory[spec['name']])
        for node in spec['nodes']:
            remap.append(nin+nstate+len(nodes))
            nodes.append({**node,'indices':[remap[i] for i in node['indices']]})
        state_outputs.extend(remap[i] for i in spec['state_outputs'])
        state_outputs.extend(remap[i] for i in spec['outputs'])
        current_outputs[spec['name']]=[remap[i] for i in spec['outputs']]
    return dict(version=1,name='monolithic_control',inputs=nin,states=nstate,nodes=nodes,
                outputs=current_outputs['coordination'],state_outputs=state_outputs,domain=[[-1,1]]*nin,
                description='parameter-matched flattening, all modules at one common rate',formula='identical local equations, shared recurrent vector')


def matched_controls(seed,steps=500):
    """Exactly the same equations, coefficients, logical rate and inputs; only dispatch differs."""
    import time
    specs=[s for s in build_library() if s['group'] in ('cognitive','body')]
    colony=Colony(specs,temporal=False)
    for spec in specs:colony.publish(spec['name'],np.zeros(len(spec['outputs'])),confidence=1,ttl=60)
    monolith=Network(monolithic_spec(specs))
    env=Playground(seed);difference=0.;colony_ns=0;mono_ns=0
    for _ in range(steps):
        x=env.observe();colony.compute_ms=0;colony.publish('sensor',x)
        started=time.perf_counter_ns();colony.step(.02);a=colony.read('coordination',2);colony_ns+=time.perf_counter_ns()-started
        started=time.perf_counter_ns();b=monolith([*x,.02,0.]);mono_ns+=time.perf_counter_ns()-started
        difference=max(difference,float(np.max(abs(a-b))))
        if env.step(a):break
    return {**env.metrics(),'colony_parameters':sum(a.net.parameters for a in colony.agents.values()),
            'monolithic_parameters':monolith.parameters,'max_action_difference':difference,
            'colony_dispatch_ms':colony_ns/1e6,'monolithic_dispatch_ms':mono_ns/1e6,
            'same_logical_neural_work':True,'conclusion':'algebraic composition, not evidence of emergent capability'}


def run_playground(seed,variant='full',steps=500):
    env=Playground(seed);specs=build_library()
    colony=Colony(specs,temporal=variant!='no_temporal',recurrence=variant!='no_recurrence',memory=variant!='no_memory')
    colony.load_override=0.
    monolith=Network(monolithic_spec(specs)) if variant=='monolithic' else None
    if variant in {'zero','random','shuffle'}:
        for i,a in enumerate(colony.agents.values()):a.net=a.net.altered(variant,seed+i)
    if variant=='isolated':colony.blocked={(s,n) for n,a in colony.agents.items() for s,_ in a.ports if s in colony.agents}
    if variant=='partial':
        for n in ('prediction','associative','risk'):colony.set_enabled(n,False)
    if variant=='adaptation':colony.adaptation=True
    for tick in range(steps):
        observation=env.observe()
        if variant=='algorithmic':
            # Explicit conventional baseline; kept outside neural runtime.
            action=observation[:2]/max(.1,float(np.linalg.norm(observation[:2])))
            if observation[4]<.5:action=np.array([0.,1. if observation[5]>=observation[6] else -1.])
        elif monolith is not None:action=monolith([*observation,.02,0.])
        else:
            colony.publish('sensor',observation);colony.step(env.dt);action=colony.read('coordination',2)
        if env.step(action):break
    return {**env.metrics(),'variant':variant,'colony':colony.metrics(),
            'monolithic_parameters':monolith.parameters if monolith else None,
            'compute_budget_note':'monolithic activates all cognitive modules every tick; rates and transport cost differ'}
