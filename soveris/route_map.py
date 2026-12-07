"""Sensor-only local occupancy memory, A* routing and waypoint feedback.

No terrain tiles, obstacle meshes, collision queries or hidden world map are read.
Registration uses the simulator's existing body-localization sensor, not visual SLAM.
"""
import heapq
import math
import numpy as np

CELL=.20
RADIUS=.60  # Moving foot envelope around obstacles that cannot be stepped over.
HOP_TRAVEL_LIMIT=.14  # Conservative measured push travel; not certified obstacle clearance.
SPAN=6.4
NEIGHBORS=((1,0,1.),(-1,0,1.),(0,1,1.),(0,-1,1.),(1,1,1.414),(-1,1,1.414),(1,-1,1.414),(-1,-1,1.414))


def key(xy):return tuple(int(v) for v in np.floor(np.asarray(xy)[:2]/CELL))
def point(cell):return (np.array(cell,dtype=float)+.5)*CELL


class RouteMap:
    def __init__(self):
        self.enabled=True;self.cells={};self.failures={};self.path=[];self.waypoint=None
        self.last_scan=-1.;self.last_plan=-1000;self.goal=None;self.reason='observing';self.replans=0
        self.last_position=None;self.last_move=0;self.escape_until=0;self.expanded=0;self.path_length=0.
        self.sensor_hits=0;self.camera_hits=0;self.side='direct';self.steering=np.zeros(3)
        self.odometry_position=None;self.route_progress=0.
        self.surfaces={};self.ground={};self.maneuver='walk';self.maneuver_reason='following route'
        self.step_lift=0.;self.spread=0.;self.last_hop=-10000;self.hop_request=False
        self._obstacle_points=np.empty((0,2))
        self.elevation={};self.route_cost=0.;self.max_slope=0.;self.blocked_checks=0
        self.route_revision=0;self.replan_reason='initial route';self.locked=False
        self.route_scorer=None;self.route_choice='short';self.route_options=[]
    def observe(self,lidar,stereo,position,rotation,clearance,tick):
        if lidar is None or not lidar.valid or lidar.time==self.last_scan:return
        self.last_scan=lidar.time;free=set();occupied=set();origin=lidar.origin[:2]
        count=len(lidar.ranges);heights=lidar.raw[count:2*count]
        for i,end in enumerate(lidar.endpoints):
            delta=end[:2]-origin;distance=float(np.linalg.norm(delta));samples=max(1,int(distance/(CELL*.65)))
            # Free space stops BEFORE the first measured surface.
            fraction=np.arange(samples)/samples
            free.update(map(tuple,np.floor((origin+fraction[:,None]*delta)/CELL).astype(int)))
            # Low steps and loose masonry are traversable surface evidence.
            # Only a high face or a drop blocks the chassis route.
            if lidar.hits[i] and (heights[i]>.25 or heights[i]<-.20):occupied.add(key(end))
            if lidar.hits[i]:
                cell=key(end)
                # Only floor-like downward returns estimate slope. Rock faces
                # create false vertical cliffs if mixed into the ground map.
                if i>=count//2 and abs(heights[i])<.055:
                    old=self.elevation.get(cell)
                    z=float(end[2]);z=z if old is None else min(z,old[0])
                    self.elevation[cell]=(z,tick)
                if heights[i]>.035:self.surfaces[cell]=(float(heights[i]),tick)
                elif abs(heights[i])<.055:self.ground[cell]=tick
        self.sensor_hits=len(occupied);self.camera_hits=0
        if stereo is not None:
            for obj in stereo.objects:
                # Stereo depth is triangulated from pixels. Exclude the orange goal marker.
                if obj.kind==1 and .25<float(obj.xyz@rotation[2]+clearance)<1.5:
                    occupied.add(key(position+rotation@obj.xyz));self.camera_hits+=1
        for k in free-occupied:
            score=self.cells.get(k,(0,tick))[0];self.cells[k]=(max(-3.,score-.4),tick)
        for k in occupied:
            score=self.cells.get(k,(0,tick))[0];self.cells[k]=(min(5.,max(0.,score)+1.4),tick)
        # Clear the physically occupied chassis center, not the surrounding unseen floor.
        self.cells[key(position)]=(-3.,tick)
        self._obstacle_points=np.array([point(k) for k,v in self.cells.items() if v[0]>.65]).reshape(-1,2)
        if tick%100==0 or len(self.cells)>18000:
            cx,cy=key(position)
            self.cells={k:v for k,v in self.cells.items() if abs(k[0]-cx)<80 and abs(k[1]-cy)<80 and tick-v[1]<15000}
            self.failures={k:v for k,v in self.failures.items() if tick-v<3000}
            self.surfaces={k:v for k,v in self.surfaces.items() if k in self.cells and tick-v[1]<250}
            self.ground={k:t for k,t in self.ground.items() if k in self.cells and tick-t<250}
            self.elevation={k:v for k,v in self.elevation.items() if k in self.cells and tick-v[1]<15000}
    def grid(self,position):
        center=np.array(key(position));half=int(SPAN/CELL);n=half*2+1;origin=center-half
        occupied=np.zeros((n,n),bool);known=np.zeros((n,n),bool);failure=np.zeros((n,n),float)
        for cell,(value,_) in self.cells.items():
            p=np.array(cell)-origin
            if np.all((p>=0)&(p<n)):
                known[tuple(p)]=True;occupied[tuple(p)]=value>.65
        for cell in self.failures:
            p=np.array(cell)-origin
            if np.all((p>=0)&(p<n)):failure[tuple(p)]=5.
        # Clearance from measured obstacles only. No wraparound at grid edges.
        clearance=np.full((n,n),1.2)
        for dx in range(-5,6):
            for dy in range(-5,6):
                distance=math.hypot(dx,dy)*CELL
                if distance>1.2:continue
                ax=slice(max(0,dx),min(n,n+dx));bx=slice(max(0,-dx),min(n,n-dx))
                ay=slice(max(0,dy),min(n,n+dy));by=slice(max(0,-dy),min(n,n-dy))
                clearance[ax,ay]=np.minimum(clearance[ax,ay],np.where(occupied[bx,by],distance,1.2))
        return origin,occupied,known,clearance,failure
    def slope_grid(self,origin,n):
        slope=np.zeros((n,n));measured=np.zeros((n,n),bool)
        for cell,(z,_) in self.elevation.items():
            i,j=np.array(cell)-origin
            if not (0<=i<n and 0<=j<n):continue
            values=[]
            for dx,dy in ((2,0),(-2,0),(0,2),(0,-2),(2,2),(-2,-2)):
                other=self.elevation.get((cell[0]+dx,cell[1]+dy))
                if other is not None:values.append(abs(other[0]-z)/(CELL*math.hypot(dx,dy)))
            if values:slope[i,j]=float(np.median(values));measured[i,j]=True
        return slope,measured
    def plan(self,position,goal,tick):
        origin,occupied,known,clearance,failure=self.grid(position);n=len(occupied)
        slope,slope_known=self.slope_grid(origin,n)
        start=tuple(np.array(key(position))-origin)
        # Commit to a viable corridor. Equal-cost left/right alternatives must not
        # make the body oscillate every time a new scan shifts a cell boundary.
        if len(self.path)>1:
            old=np.asarray(self.path);nearest=int(np.argmin(np.linalg.norm(old-position[:2],axis=1)))
            tail=old[nearest:];indices=np.floor(tail/CELL).astype(int)-origin
            inside=np.all((indices>=0)&(indices<n),axis=1)
            if len(tail)>1 and inside.all() and np.linalg.norm(tail[-1]-position[:2])>.35:
                clear=clearance[indices[:,0],indices[:,1]]
                # A little range noise is not a new obstacle. Allow escape from
                # a margin already occupied by the body, but not a new blockage.
                threshold=np.where(np.linalg.norm(tail-position[:2],axis=1)<.8,min(RADIUS-.08,clearance[start]-.02),RADIUS-.08)
                obstructed=bool(np.any(clear<threshold))
                self.blocked_checks=self.blocked_checks+1 if obstructed else 0
                if self.blocked_checks<2:
                    self.path=tail.tolist();self.path_length=float(np.linalg.norm(np.diff(tail,axis=0),axis=1).sum())
                    self.last_plan=tick;self.reason='following committed route';self.locked=True;return
                self.replan_reason='confirmed obstacle on route'
            else:self.replan_reason='local route endpoint reached'
        self.locked=False;self.blocked_checks=0
        delta=goal[:2]-position[:2];distance=np.linalg.norm(delta)
        local_goal=position[:2]+delta*min(1.,(SPAN-.8)/max(distance,.001))
        finish=tuple(np.clip(np.array(key(local_goal))-origin,0,n-1))
        blocked=(clearance<RADIUS)|occupied
        if blocked[finish]:
            options=np.argwhere(~blocked)
            if not len(options):self.path=[];self.reason='no observed exit';return
            finish=tuple(options[np.argmin(np.sum((options-np.array(finish))**2,axis=1))])
        initial_clear=clearance[start]
        def allowed(p):
            if not (0<=p[0]<n and 0<=p[1]<n) or occupied[p]:return False
            if not blocked[p]:return True
            # If already too close, permit movement out of the inflated margin,
            # never into an occupied cell or closer to the obstacle.
            return math.dist(p,start)*CELL<=.8 and clearance[p]>=initial_clear-.01
        # Generate feasible alternatives. The neural decision layer ranks them;
        # search only supplies collision-safe candidates from observed cells.
        candidates=[];direct=goal[:2]-position[:2];norm=max(.001,float(np.linalg.norm(direct)))
        for label,bias in (('short',0.),('left',1.2),('right',-1.2)):
            heap=[(0.,0.,start)];cost={start:0.};parent={};best=start;best_h=math.dist(start,finish);expanded=0
            while heap and expanded<6500:
                _,g,p=heapq.heappop(heap)
                if g>cost[p]+1e-8:continue
                expanded+=1;h=math.dist(p,finish)
                if h<best_h:best_h=h;best=p
                if p==finish:best=p;break
                for dx,dy,length in NEIGHBORS:
                    q=(p[0]+dx,p[1]+dy)
                    if not allowed(q):continue
                    if dx and dy and (not allowed((p[0]+dx,p[1])) or not allowed((p[0],p[1]+dy))):continue
                    lateral=(direct[0]*(q[1]-start[1])-direct[1]*(q[0]-start[0]))*CELL/norm
                    side_penalty=max(0.,-np.sign(bias)*lateral)*abs(bias) if bias else 0.
                    step=length*(1.+(.2 if not known[q] else 0.)+.08/max(.25,clearance[q])+failure[q]
                                 +.3*max(0.,slope[q]-.25)**2+side_penalty)
                    value=g+step
                    if value<cost.get(q,float('inf')):
                        cost[q]=value;parent[q]=p;heapq.heappush(heap,(value+math.dist(q,finish),value,q))
            cells=[best]
            while cells[-1] in parent:cells.append(parent[cells[-1]])
            cells.reverse()
            if len(cells)<2:continue
            signature=tuple(cells)
            if any(c['signature']==signature for c in candidates):continue
            route=np.array([point(np.array(p)+origin) for p in cells])
            indices=np.array(cells);cc=clearance[indices[:,0],indices[:,1]]
            ss=slope[indices[:,0],indices[:,1]]
            length=float(np.linalg.norm(np.diff(route,axis=0),axis=1).sum())
            unknown=float(np.mean(~known[indices[:,0],indices[:,1]]))
            failures=float(np.mean(failure[indices[:,0],indices[:,1]]>0))
            features=np.zeros(32,np.float32)
            features[0]=min(1.,norm/max(length,.01));features[1]=1/(1+length/max(norm,.25))
            features[2]=min(1.,float(cc.min())/1.2);features[3]=unknown
            features[4]=max(0.,1-float(cc.min())/RADIUS);features[6]=failures
            features[12]=float(np.mean(slope_known[indices[:,0],indices[:,1]]))
            features[14]=min(1.,float(np.median(ss))/.65)
            features[15]=float((route[min(3,len(route)-1)]-position[:2])@direct/(max(.01,np.linalg.norm(route[min(3,len(route)-1)]-position[:2]))*norm))
            features[26]=min(1.,norm/8)
            lateral=(direct[0]*(route[:,1]-position[1])-direct[1]*(route[:,0]-position[0]))/norm
            features[27]=float(np.clip(np.mean(lateral)/2,-1,1))
            features[28]=float(np.clip(np.max(np.abs(lateral))/3,0,1))
            score=float(self.route_scorer(features)) if self.route_scorer else -length-.3*unknown-2*float(ss.max())
            candidates.append(dict(label=label,cells=cells,route=route,cost=float(cost[best]*CELL),
                                   length=length,clearance=float(cc.min()),slope=float(ss.max()),
                                   unknown=unknown,score=score,expanded=expanded,signature=signature,
                                   reached=best==finish))
        if not candidates:self.path=[];self.reason='no observed exit';return
        chosen=max(candidates,key=lambda c:c['score']);route=chosen['route'];cells=chosen['cells']
        self.route_options=[{k:round(c[k],3) if isinstance(c[k],float) else c[k] for k in ('label','length','clearance','slope','unknown','score')} for c in candidates]
        self.route_choice=chosen['label'];self.path=route.tolist();self.expanded=sum(c['expanded'] for c in candidates)
        self.replans+=1;self.last_plan=tick;self.route_revision+=1;self.route_cost=chosen['cost']
        self.max_slope=float(max((slope[p] for p in cells),default=0));self.locked=len(route)>1
        self.path_length=chosen['length']
        self.reason='model selected route' if chosen['reached'] else 'model selected visible frontier'
        # Report which side the actual route uses relative to the direct goal line.
        if len(route)>2 and distance>.1:
            offsets=np.array(route)-position[:2];cross=delta[0]*offsets[:,1]-delta[1]*offsets[:,0]
            side=float(cross[np.argmax(np.abs(cross))]/distance)
            self.side='left' if side>.3 else 'right' if side<-.3 else 'direct'
    def update(self,position,rotation,goal,tick):
        goal=np.asarray(goal)
        if not self.enabled:self.steering[:]=0;return None
        if not self.cells:
            self.waypoint=None;self.maneuver='scan'
            self.reason='scanning; no sensor map';self.maneuver_reason=self.reason;self.steering=np.array([0.,0.,.4]);return None
        if self.odometry_position is not None and self.waypoint is not None:
            delta=position[:2]-self.odometry_position
            tangent=self.waypoint[:2]-self.odometry_position
            if np.linalg.norm(delta)<.08 and np.linalg.norm(tangent)>.1:
                self.route_progress+=float(delta@tangent/max(1e-8,np.linalg.norm(tangent)))
        self.odometry_position=position[:2].copy()
        if self.last_position is None:self.last_position=position[:2].copy();self.last_move=tick
        if np.linalg.norm(position[:2]-self.last_position)>.12:
            self.last_move=tick;self.last_position=position[:2].copy()
        changed=self.goal is None or np.linalg.norm(goal[:2]-self.goal[:2])>.25
        if changed:self.path=[];self.goal=goal.copy();self.last_move=tick;self.replan_reason='new goal'
        if tick-self.last_move>150 and np.linalg.norm(goal[:2]-position[:2])>.4:
            # Penalize the failed corridor and temporarily reverse to make room to turn.
            ahead=position[:2]+rotation[:2,0]*.45
            for dx in (-1,0,1):
                for dy in (-1,0,1):
                    cell=key(ahead);self.failures[(cell[0]+dx,cell[1]+dy)]=tick
            self.escape_until=tick+60;self.last_move=tick;self.last_plan=-1000
            self.path=[];self.replan_reason='stationary: corridor blocked'
        upcoming=(p for p in self.path if np.linalg.norm(np.asarray(p)-position[:2])<2.)
        blocked_route=any(self.cells.get(key(p),(-3,tick))[0]>.65 for p in upcoming)
        near_end=bool(self.path) and np.linalg.norm(np.asarray(self.path[-1])-position[:2])<.7
        if changed or not self.path or blocked_route or near_end or (not self.locked and tick-self.last_plan>=250):
            self.plan(position,goal,tick)
        if not self.path or len(self.path)<2:
            self.waypoint=None;self.maneuver='scan'
            self.reason='scanning for a route';self.maneuver_reason=self.reason;self.steering=np.array([0.,0.,.5]);return None
        path=np.array(self.path);nearest=int(np.argmin(np.linalg.norm(path-position[:2],axis=1)))
        index=nearest;walk=0.
        while index+1<len(path) and walk<.65:
            candidate=path[index+1];delta=candidate-position[:2]
            if len(self._obstacle_points):
                obs=self._obstacle_points-position[:2]
                along=np.clip(obs@delta/max(1e-8,delta@delta),0,1)
                clearance=np.linalg.norm(obs-along[:,None]*delta,axis=1)
                start_clear=float(np.linalg.norm(obs,axis=1).min())
                if clearance.min()<min(RADIUS,start_clear)-.015:break
            walk+=np.linalg.norm(path[index+1]-path[index]);index+=1
        waypoint=path[index]
        if np.linalg.norm(goal[:2]-position[:2])<.7 and len(path)-nearest<5:waypoint=goal[:2]
        self.waypoint=np.r_[waypoint,goal[2]]
        direction=(self.waypoint-position)@rotation;angle=math.atan2(direction[1],direction[0])
        forward=.8*max(0.,math.cos(angle))**2
        if abs(angle)>1.05:forward=0.
        self.steering=np.array([forward,.28*math.sin(angle),np.clip(angle*1.6,-1,1)])
        if tick<self.escape_until:self.steering=np.array([-.35,0.,.55 if angle>=0 else -.55]);self.reason='backing out; replanning'
        if np.linalg.norm(goal[:2]-position[:2])<.25:self.steering[:]=0
        self.maneuver='backward' if tick<self.escape_until else 'turn' if abs(angle)>1.05 else 'sidestep' if abs(angle)>.6 else 'walk'
        self.maneuver_reason=self.reason
        return self.waypoint
    def select_foot_strategy(self,position,rotation,tick,up,loaded,payload):
        """Use measured height/width to raise swing clearance or straddle low clutter.

        The existing physical push is allowed only as a short, bounded hop after
        a failed low-obstacle attempt and with observed ground beyond it.
        """
        self.step_lift=0.;self.spread=0.;self.hop_request=False
        if not self.enabled or tick<self.escape_until or up<.85:return
        samples=[]
        for cell,(height,seen) in self.surfaces.items():
            if tick-seen>60:continue
            local=(point(cell)-position[:2])@rotation[:2,:2]
            if .05<local[0]<.85 and abs(local[1])<.5:samples.append([*local,height])
        if not samples:return
        p=np.array(samples);height=float(np.quantile(p[:,2],.85));width=float(np.ptp(p[:,0])+CELL)
        lateral=float(np.ptp(p[:,1])+CELL)
        if height<=.14:
            self.step_lift=min(.13,height+.04)
            if lateral<.36 and abs(float(np.mean(p[:,1])))<.15:
                self.spread=.035;self.maneuver='straddle';self.maneuver_reason='narrow low obstacle; widen support'
            else:self.maneuver='step_over';self.maneuver_reason='measured low obstacle; higher swing clearance'
        # Current calibrated push is a small hop, not a jump over large rocks.
        # A normal step remains preferred. Never request it under the extra payload.
        landing=position[:2]+rotation[:2,0]*.45
        observed=sum(key(landing+rotation[:2,1]*y) in self.ground for y in (-.15,0,.15))>=2
        failed=any(tick-t<250 and np.linalg.norm(point(k)-position[:2])<.7 for k,t in self.failures.items())
        # Grid uncertainty and landing margin must fit the measured travel. At
        # the current 20 cm resolution no obstacle is certified for this small
        # push: prefer stepping/detouring rather than inventing jump capability.
        if failed and height<.05 and width+.10<=HOP_TRAVEL_LIMIT and observed and loaded>=4 and up>.95 and payload<=0 and tick-self.last_hop>750:
            self.hop_request=True;self.last_hop=tick;self.maneuver='short_hop';self.maneuver_reason='failed low step; visible landing; bounded physical push'
    def summary(self):
        return dict(enabled=self.enabled,mapped_cells=len(self.cells),obstacles=sum(v[0]>.65 for v in self.cells.values()),
                    replans=self.replans,side=self.side,reason=self.reason,path_length_m=self.path_length,
                    expanded=self.expanded,lidar_obstacle_hits=self.sensor_hits,camera_obstacle_hits=self.camera_hits,
                    maneuver=self.maneuver,maneuver_reason=self.maneuver_reason,step_lift_m=self.step_lift,
                    hop_obstacle_clearance_verified=False,route_locked=self.locked,route_revision=self.route_revision,
                    route_cost=self.route_cost,max_slope_deg=math.degrees(math.atan(self.max_slope)),
                    replan_reason=self.replan_reason,route_choice=self.route_choice,route_options=self.route_options)
    def snapshot(self):
        return dict(**self.summary(),cells=[[int(x),int(y),float(v[0]),int(v[1])] for (x,y),v in self.cells.items()],
                    failures=[[int(x),int(y),int(t)] for (x,y),t in self.failures.items()],path=self.path,
                    waypoint=None if self.waypoint is None else self.waypoint.tolist(),
                    goal=None if self.goal is None else self.goal.tolist(),last_plan=self.last_plan,last_scan=self.last_scan,
                    last_move=self.last_move,last_position=None if self.last_position is None else self.last_position.tolist(),escape_until=self.escape_until,
                    route_progress=self.route_progress,odometry_position=None if self.odometry_position is None else self.odometry_position.tolist(),
                    surfaces=[[int(x),int(y),h,int(t)] for (x,y),(h,t) in self.surfaces.items()],
                    ground=[[int(x),int(y),int(t)] for (x,y),t in self.ground.items()],last_hop=self.last_hop,
                    elevation=[[int(x),int(y),float(z),int(t)] for (x,y),(z,t) in self.elevation.items()],blocked_checks=self.blocked_checks)
    @classmethod
    def restore(cls,data):
        obj=cls();obj.enabled=data.get('enabled',True)
        obj.elevation={(int(x),int(y)):(float(z),int(t)) for x,y,z,t in data.get('elevation',[])}
        for name in ('route_revision','route_cost','blocked_checks','replan_reason','route_choice','route_options'):
            if name in data:setattr(obj,name,data[name])
        obj.locked=data.get('route_locked',False);obj.max_slope=math.tan(math.radians(data.get('max_slope_deg',0)))
        obj.cells={(int(x),int(y)):(float(v),int(t)) for x,y,v,t in data.get('cells',[])}
        obj.failures={(int(x),int(y)):int(t) for x,y,t in data.get('failures',[])}
        obj.surfaces={(int(x),int(y)):(float(h),int(t)) for x,y,h,t in data.get('surfaces',[])}
        obj.ground={(int(x),int(y)):int(t) for x,y,t in data.get('ground',[])};obj.last_hop=data.get('last_hop',-10000)
        obj._obstacle_points=np.array([point(k) for k,v in obj.cells.items() if v[0]>.65]).reshape(-1,2)
        for name in ('path','last_plan','last_scan','last_move','escape_until','replans','side','reason','route_progress'):
            if name in data:setattr(obj,name,data[name])
        for name in ('goal','waypoint','last_position','odometry_position'):
            if data.get(name) is not None:setattr(obj,name,np.array(data[name],float))
        return obj


def map_image(state,position,goal,width=500,height=270):
    from PIL import Image,ImageDraw
    im=Image.new('RGB',(width,height),'#172331');draw=ImageDraw.Draw(im)
    scale=min(width,height-28)/(SPAN*2);center=np.array([width*.5,height*.55])
    def project(p):
        delta=np.asarray(p)[:2]-position[:2]
        return center+np.array([delta[0],-delta[1]])*scale
    radius=max(1,CELL*scale*.5)
    for x,y,value,_ in state.get('cells',[]):
        px,py=project(point((x,y)))
        if 0<=px<width and 25<py<height:
            draw.rectangle((px-radius,py-radius,px+radius,py+radius),fill='#d69569' if value>.65 else '#415669')
    hard={(x,y) for x,y,value,_ in state.get('cells',[]) if value>.65}
    for x,y,height_seen,_ in state.get('surfaces',[]):
        if (x,y) in hard or not .035<height_seen<=.25:continue
        px,py=project(point((x,y)))
        if 0<=px<width and 25<py<height:
            draw.rectangle((px-radius,py-radius,px+radius,py+radius),fill='#b99561')
    path=state.get('path',[])
    if len(path)>1:draw.line([tuple(project(p)) for p in path],fill='#62e5b7',width=3)
    px,py=project(position);draw.ellipse((px-4,py-4,px+4,py+4),fill='#e8f4ff')
    decision=state.get('decision',{})
    if decision.get('heading_point') is not None:
        end=project(decision['heading_point']);draw.line([(px,py),tuple(end)],fill='#70bfff',width=4)
    gx,gy=np.clip(project(goal),[8,30],[width-8,height-8]);draw.ellipse((gx-5,gy-5,gx+5,gy+5),fill='#f4bf57')
    draw.text((8,8),f"ROUTE: {state.get('route_choice','—')} | "+' / '.join(f"{r['label']} {r['score']:.3f} ({r['length']:.1f}m)" for r in state.get('route_options',[])),fill='#e3f3eb')
    draw.text((8,22),f"ACTION: {decision.get('choice','local')} | "+' / '.join(f"{a['action']} {a['score']:.2f}" for a in decision.get('alternatives',[])),fill='#a8d7f2')
    draw.text((8,height-17),'Green: agent-selected route | Blue: movement | Orange: rock | Brown: walkable step',fill='#bbccda')
    return im
