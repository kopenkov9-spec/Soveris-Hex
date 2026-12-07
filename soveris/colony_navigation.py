"""Neural route choice over measured, collision-checked local movements."""
import numpy as np
from .neural import Circuit
from .route_map import key,point


INPUTS=93
ACTION_NAMES=('route','front_left','left','back_left','back','back_right','right',
              'front_right','turn_left','turn_right')
ACTION_COMMANDS=np.array([[.65,0,0],[.45,.35,0],[0,.65,0],[-.4,.4,0],
                          [-.5,0,0],[-.4,-.4,0],[0,-.65,0],[.45,-.35,0],
                          [0,0,.7],[0,0,-.7]],np.float32)


def occupied_points(session):
    return np.array([point(cell) for cell,value in session.navigator.cells.items() if value[0]>.65],np.float32).reshape(-1,2)


def traversable_height(session):
    world=session.world;rotation=world.d.xmat[0].reshape(3,3)
    position=world.d.qpos[:2];height=0.
    for cell,(value,tick) in session.navigator.surfaces.items():
        if session.steps-tick>=250 or not .035<value<=.25:continue
        local=(point(cell)-position)@rotation[:2,:2]
        if .08<local[0]<.95 and abs(local[1])<.48:height=max(height,float(value))
    return height


def navigation_input(session,obs):
    lidar=session.colony.read('lidar_perception',17)
    sensor=session.colony.read('sensor',17)
    previous=getattr(session,'last_nav_command',np.zeros(3,np.float32))
    world=session.world;rot=world.d.xmat[0].reshape(3,3)
    goal=obs[61:64].copy()
    if session.navigator.waypoint is not None:
        goal=np.clip(((session.navigator.waypoint-world.d.qpos[:3])@rot)/2,-1,1)
    offsets=np.array([[x,y,0.] for x in np.linspace(-1.2,1.2,7) for y in np.linspace(-1.2,1.2,7)])
    points=world.d.qpos[:3]+offsets@rot.T
    local=np.array([np.clip(session.navigator.cells.get(key(p),(0,0))[0]/3,-1,1) for p in points],np.float32)
    for i,p in enumerate(points):
        surface=session.navigator.surfaces.get(key(p))
        if surface is not None and .035<surface[0]<=.25 and session.steps-surface[1]<250:
            local[i]=max(local[i],min(.45,float(surface[0])*2))
    occupied=occupied_points(session)
    if len(occupied):
        distances=np.linalg.norm(occupied[:,None,:]-points[None,:,:2],axis=2).min(axis=0)
        local=np.where(distances<.48,1.,local)
    x=np.r_[goal,obs[:2],obs[3:5],lidar,sensor,previous,local].astype(np.float32)
    if x.shape!=(INPUTS,):raise ValueError('Navigation input size mismatch')
    return np.clip(x,-1,1)


def feasible_actions(session):
    occupied=occupied_points(session)
    mask=np.ones(len(ACTION_NAMES),bool)
    if not len(occupied):return mask
    world=session.world;rotation=world.d.xmat[0].reshape(3,3)
    commands=ACTION_COMMANDS.copy();commands[0]=np.clip(session.navigator.steering,-1,1)
    for i,command in enumerate(commands[:8]):
        if np.linalg.norm(command[:2])<.05:continue
        direction=command[:2]/max(.001,np.linalg.norm(command[:2]))
        xy=rotation[:2,:2]@direction
        samples=world.d.qpos[:2]+np.array([.22,.42,.65])[:,None]*xy
        clearance=np.linalg.norm(occupied[:,None,:]-samples[None,:,:],axis=2).min()
        mask[i]=clearance>=.46
    return mask


def choose_action(session,scores):
    scores=np.asarray(scores,np.float32)
    if scores.shape!=(len(ACTION_NAMES),):raise ValueError('Navigation action scores mismatch')
    mask=feasible_actions(session)
    eligible=np.where(mask,scores,-np.inf)
    choice=int(np.argmax(eligible))
    previous=getattr(session,'nav_choice',None)
    if previous is not None and mask[previous] and session.steps-getattr(session,'nav_choice_since',0)<45:
        if eligible[choice]<eligible[previous]+.25:choice=previous
    blocked=previous is not None and not mask[previous]
    if choice!=previous:session.nav_choice_since=session.steps
    session.nav_choice=choice
    command=(np.clip(session.navigator.steering,-1,1).astype(np.float32) if choice==0 else ACTION_COMMANDS[choice].copy())
    session.last_nav_command=command.copy()
    if blocked:
        session.world.stride_ticks=0
        session.world.motion[:2]*=.5
    world=session.world;rotation=world.d.xmat[0].reshape(3,3)
    heading=world.d.qpos[:2]+rotation[:2,:2]@command[:2]*1.2
    report={'mode':'colony_agent','choice':ACTION_NAMES[choice],'command':command.tolist(),
            'heading_point':heading.tolist(),
            'score':float(scores[choice]),'feasible':int(mask[:8].sum()),'blocked_previous':blocked}
    return command,report


def navigation_spec():
    c=Circuit(INPUTS)
    rng=np.random.default_rng(7441)
    hidden=[c.affine(*[(j,float(w)) for j,w in enumerate(rng.normal(0,.026,INPUTS))],
                     activation='tanh') for _ in range(96)]
    features=[*range(INPUTS),*hidden]
    outputs=[]
    for i in range(len(ACTION_NAMES)):
        raw=c.affine()
        node=c.nodes[raw-INPUTS];node['indices']=features.copy()
        node['weights']=[(2. if i==0 and feature==0 else 0.) for feature in features]
        if i==0:node['bias']=13.
        outputs.append(raw)
    spec=c.pack('colony_navigation',outputs,description='Learned scoring of collision-checked local movements',
                formula='Observed occupancy, lidar and goal to ten movement scores; no runtime path search')
    spec.update(ports=[['navigation_input',i] for i in range(INPUTS)],period=1,ttl=.18,
                group='navigation',external_clock=True)
    return spec
