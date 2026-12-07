"""One-time imitation warm start. Runtime uses only the saved neural weights."""
import json
from pathlib import Path
import numpy as np
from .colony_motor import motor_spec,INPUTS as MOTOR_INPUTS
from .colony_navigation import navigation_spec,INPUTS as NAV_INPUTS
from .neural import Network


def motor_teacher(samples=7200):
    import hexapod as h
    rng=np.random.default_rng(4137)
    base=h.stance(-.235).reshape(6,3)
    low=np.asarray(h.NAV_JOINT_MIN);high=np.asarray(h.NAV_JOINT_MAX)
    x=np.zeros((samples,MOTOR_INPUTS),np.float32)
    y=np.zeros((samples,24),np.float32)
    for i in range(samples):
        motion=rng.uniform(-.9,.9,3)
        if i%5==0:motion[:]=[rng.uniform(.1,.9),0.,0.]
        p=rng.random();phases=(p+h.GROUP*.5+rng.normal(0,.035,6))%1.
        blend=1. if i%7 else rng.uniform(0,1)
        step_height=0. if i%2 else rng.uniform(.035,.24)
        activity=blend*min(1.,2.*float(np.max(np.abs(motion))))
        gait=h.gait(p,travel=motion[:2],turn=motion[2],leg_phases=phases,
                    mobility=np.ones(6),activity=activity).reshape(6,3)
        if step_height:
            yaw=gait[:,0]+h.ANGLES
            radial=h.COXA+h.L1*np.cos(gait[:,1])+h.L2*np.cos(gait[:,1]+gait[:,2])
            z=-h.L1*np.sin(gait[:,1])-h.L2*np.sin(gait[:,1]+gait[:,2])
            swing=np.clip((phases-.58)/.42,0,1)
            z+=.65*step_height*np.sin(np.pi*swing)
            gait=h.inverse_kinematics(radial*np.cos(yaw),radial*np.sin(yaw),z,navigation=True).reshape(6,3)
        delta=np.where(gait>=base,high-base,base-low)
        y[i,:18]=np.clip((gait-base)/delta,-1,1).ravel()
        x[i,136:139]=motion
        x[i,139:157]=np.column_stack((phases,np.sin(2*np.pi*phases),np.cos(2*np.pi*phases))).ravel()
        x[i,77]=step_height/.25
        x[i,-1]=blend
    return x,y


def fit_motor():
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(4137)
    x,y=motor_teacher()
    spec=motor_spec();ni=MOTOR_INPUTS
    hidden=spec['nodes'][:64]
    first=np.array([node['weights'] for node in hidden],np.float32)
    first[:,:136]=0.;first[:,77]=np.random.default_rng(4138).normal(0,.1,64)
    first[:,157:163]=0.
    net=torch.nn.Sequential(torch.nn.Linear(ni,64),torch.nn.Tanh(),torch.nn.Linear(64,24))
    with torch.no_grad():
        net[0].weight[:]=torch.tensor(first)
        net[0].bias.zero_();net[2].weight.zero_();net[2].bias.zero_()
    data=torch.tensor(x);target=torch.tensor(y)
    opt=torch.optim.Adam(net.parameters(),lr=.009)
    rng=np.random.default_rng(441)
    for epoch in range(220):
        for indices in np.array_split(rng.permutation(len(x)),15):
            output=torch.clamp(net(data[indices]),-1,1)
            loss=torch.mean((output[:,:18]-target[indices,:18])**2)+.2*torch.mean(output[:,18:]**2)
            opt.zero_grad();loss.backward();opt.step()
        if epoch%25==0 and float(loss)<.001:break
    with torch.no_grad():
        err=float(torch.mean(torch.abs(torch.clamp(net(data[:800]),-1,1)[:,:18]-target[:800,:18])))
        w1=net[0].weight.numpy();b1=net[0].bias.numpy();w2=net[2].weight.numpy();b2=net[2].bias.numpy()
    for j,node in enumerate(spec['nodes'][:64]):
        node['weights']=w1[j].tolist();node['bias']=float(b1[j])
    for j,node in enumerate(spec['nodes'][64:]):
        node['weights']=w2[j].tolist();node['bias']=float(b2[j])
    Network(spec)
    return spec,err


def route_teacher(row):
    import heapq
    from .colony_navigation import ACTION_COMMANDS
    grid=row[-49:].reshape(7,7)>.5
    goal=row[:2]*20  # obs goal is metres / 8; a grid step is .4 m.
    dist=np.full((7,7),np.inf)
    heap=[]
    near=np.clip(np.round(3+goal).astype(int),0,6)
    inside=np.max(abs(goal))<=3
    if inside and not grid[tuple(near)]:
        dist[tuple(near)]=0.;heapq.heappush(heap,(0.,int(near[0]),int(near[1])))
    else:
        for i in range(7):
            for j in range(7):
                if (i not in (0,6) and j not in (0,6)) or grid[i,j]:continue
                cost=float(np.hypot(i-3-goal[0],j-3-goal[1]))
                dist[i,j]=cost;heapq.heappush(heap,(cost,i,j))
    offsets=((1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1))
    while heap:
        cost,i,j=heapq.heappop(heap)
        if cost>dist[i,j]:continue
        for dx,dy in offsets:
            a,b=i+dx,j+dy
            if not (0<=a<7 and 0<=b<7) or grid[a,b]:continue
            step=float(np.hypot(dx,dy))*(1.15 if row[-49+a*7+b]==0 else 1.)
            if cost+step<dist[a,b]:
                dist[a,b]=cost+step;heapq.heappush(heap,(cost+step,a,b))
    costs=np.full(10,25.,np.float32)
    for k,(dx,dy) in enumerate(offsets):
        a,b=3+dx,3+dy
        if grid[a,b] or not np.isfinite(dist[a,b]):continue
        costs[k]=float(np.hypot(dx,dy)+dist[a,b]+.05*abs(ACTION_COMMANDS[k,2]))
    best=float(np.min(costs[:8]))
    costs[8:]=best+2. if best<24 else 8.
    if best>=24:
        costs[8]=7. if goal[1]>=0 else 8.
        costs[9]=7. if goal[1]<0 else 8.
    logits=-np.clip(costs-np.min(costs),0,20)*.8
    probabilities=np.exp(logits-logits.max());probabilities/=probabilities.sum()
    return probabilities.astype(np.float32)


def route_examples(count=14000):
    rng=np.random.default_rng(7441)
    points=np.array([[x,y] for x in np.linspace(-1.2,1.2,7) for y in np.linspace(-1.2,1.2,7)])
    x=np.zeros((count,NAV_INPUTS),np.float32);y=np.zeros((count,10),np.float32)
    for i in range(count):
        angle=rng.uniform(-np.pi,np.pi);distance=rng.uniform(.55,6.)
        goal=np.array([np.cos(angle),np.sin(angle)])*distance
        x[i,:2]=np.clip(goal/8,-1,1)
        nrocks=int(rng.integers(1,6))
        centers=rng.uniform(-1.4,1.4,(nrocks,2))
        if i%5!=0:centers[0]=[rng.uniform(.35,1.),rng.uniform(-.35,.35)]
        radii=rng.uniform(.12,.38,nrocks)
        d=np.linalg.norm(points[None,:,:]-centers[:,None,:],axis=2)-radii[:,None]
        blocked=np.min(d,axis=0)<.48
        local=np.where(blocked,1.,-1.).astype(np.float32)
        if i%4==0:
            unknown=rng.random(49)<.12
            local=np.where(unknown & ~blocked,0.,local)
        x[i,-49:]=local
        y[i]=route_teacher(x[i])
    return x,y


def fit_navigation():
    import torch
    from .colony_navigation import navigation_input
    from .hexapod_adapter import HexapodSession
    torch.set_num_threads(1);torch.manual_seed(7441)
    x,y=route_examples()
    # Give the learner the actual rock scene as an additional route example.
    s=HexapodSession.restore(Path('runs_soveris/joint/continuation/live_state'))
    try:
        real=navigation_input(s,s.world.observation())
        x=np.r_[x,np.tile(real,(64,1))]
        y=np.r_[y,np.tile(route_teacher(real),(64,1))]
    finally:s.close()
    rock=Path('runs_soveris/joint/navigation_rock_teacher.npz')
    if rock.exists():
        with np.load(rock,allow_pickle=False) as data:
            rx=data['x'];ry=data['y']
        hard=np.eye(10,dtype=np.float32)[np.argmax(ry,axis=1)]
        x=np.r_[x,np.tile(rx,(10,1))]
        y=np.r_[y,np.tile(hard,(10,1))]
    spec=navigation_spec();first=torch.nn.Linear(NAV_INPUTS,96);second=torch.nn.Linear(NAV_INPUTS+96,10)
    with torch.no_grad():
        first.weight[:]=torch.tensor([node['weights'] for node in spec['nodes'][:96]])
        first.weight[:,2:44]=0.;first.bias.zero_()
        second.weight.zero_();second.bias.zero_()
    data=torch.tensor(x);target=torch.tensor(y)
    opt=torch.optim.Adam([*first.parameters(),*second.parameters()],lr=.005)
    rng=np.random.default_rng(7442)
    for epoch in range(90):
        for indices in np.array_split(rng.permutation(len(x)),28):
            features=torch.cat((data[indices],torch.tanh(first(data[indices]))),dim=1)
            logits=second(features)
            loss=-(target[indices]*torch.log_softmax(logits,dim=1)).sum(dim=1).mean()
            opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        predicted=second(torch.cat((data[-1024:],torch.tanh(first(data[-1024:]))),dim=1))
        accuracy=float((predicted.argmax(dim=1)==target[-1024:].argmax(dim=1)).float().mean())
        w1=first.weight.numpy();b1=first.bias.numpy();w2=second.weight.numpy();b2=second.bias.numpy()
    for j,node in enumerate(spec['nodes'][:96]):node['weights']=w1[j].tolist();node['bias']=float(b1[j])
    for j,node in enumerate(spec['nodes'][96:]):node['weights']=w2[j].tolist();node['bias']=float(b2[j])
    Network(spec)
    return spec,accuracy


def main():
    root=Path('runs_soveris/joint')
    import sys
    nav_only='--navigation-only' in sys.argv
    motor_only='--motor-only' in sys.argv
    report={}
    if not nav_only:
        motor,me=fit_motor()
        (root/'colony_motor_bootstrap.json').write_text(json.dumps(motor),encoding='utf-8')
        report.update(motor_mae=me,motor_params=Network(motor).parameters)
    if not motor_only:
        navigation,ne=fit_navigation()
        (root/'colony_navigation_bootstrap.json').write_text(json.dumps(navigation),encoding='utf-8')
        report.update(route_teacher_accuracy=ne,navigation_params=Network(navigation).parameters)
    print(json.dumps(report))


if __name__=='__main__':main()
