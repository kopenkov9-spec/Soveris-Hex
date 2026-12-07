"""Soft training reference, never an actuator controller or a joint limiter."""
import numpy as np

HEIGHT=.26


def neutral_joints(h):
    # Symmetric, bent-knee stance; retain the robot's existing IK and joint ranges.
    xy=.29*h.LEG_DIRECTIONS
    return h.inverse_kinematics(xy[:,0],xy[:,1],np.full(6,-.235),navigation=True).reshape(6,3)


def support_margin(points):
    """Signed distance of the chassis projection (origin) from the support hull."""
    points=sorted(set(map(tuple,np.asarray(points,dtype=float))))
    if len(points)<3:return -.1
    def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    lower=[];upper=[]
    for chain,ordered in ((lower,points),(upper,reversed(points))):
        for p in ordered:
            while len(chain)>=2 and cross(chain[-2],chain[-1],p)<=0:chain.pop()
            chain.append(p)
    hull=np.asarray(lower[:-1]+upper[:-1])
    if len(hull)<3:return -.1
    edges=np.roll(hull,-1,axis=0)-hull
    distances=(edges[:,0]*(-hull[:,1])-edges[:,1]*(-hull[:,0]))/np.maximum(np.linalg.norm(edges,axis=1),1e-8)
    return float(np.min(distances))


def measure(world,reference):
    up=world.imu.up
    tilt=float(np.degrees(np.arccos(np.clip(up[2]/max(1e-8,np.linalg.norm(up)),-1,1))))
    origin=world.d.qpos[:3]
    down=world.ray(origin,origin+np.array([0,0,-1.5]))
    height=1.5 if down is None else float(origin[2]-down[2])
    loaded=world.foot_load>1e-6
    margin=support_margin(world.feet[loaded,:2]-origin[:2])
    span=world.h.NAV_JOINT_MAX-world.h.NAV_JOINT_MIN
    deviation=np.abs(world.d.qpos[7:].reshape(6,3)-reference)/span
    # A generous comfort zone. A swing leg has no joint-posture penalty.
    joint_cost=float(np.mean(np.clip((deviation[loaded]-.20)/.8,0,1)**2)) if loaded.any() else 0.
    maneuver=bool(world.recovering or world.jump_stage or world.roll_stage or world.edge_active)
    joint_cost=0. if maneuver else joint_cost
    body_cost=(.35*np.clip((tilt-8.)/35.,0,1)**2
               +.20*np.clip((abs(height-HEIGHT)-.04)/.16,0,1)**2
               +.25*np.clip(-margin/.12,0,1)**2)
    if maneuver or not loaded.any():body_cost*=.2
    rate=float(body_cost+.08*joint_cost)
    upright=bool(tilt<=12 and abs(height-HEIGHT)<=.05 and margin>=0 and np.count_nonzero(loaded)>=3)
    return dict(upright=upright,tilt_deg=tilt,height_m=height,support_margin_m=margin,
                joint_deviation_by_leg=np.mean(deviation,axis=1).tolist(),cost_per_second=rate)
