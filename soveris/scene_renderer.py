"""CPU perspective view of real simulation meshes, with optional sensor overlays."""
import math
import numpy as np
from PIL import Image,ImageDraw,ImageFilter


def obstacle_mesh(world):
    from panda3d.core import Vec3
    from open_terrain import rock_mesh
    meshes=[]
    for _,nodes,rocks in world.tiles.values():
        for node,(_,half,_,_) in zip(nodes[1:],rocks):
            q=node.getQuat()
            rotation=np.array([list(q.xform(Vec3(*v))) for v in np.eye(3)])
            meshes.append((rock_mesh()*half)@rotation+np.array(node.getPos()))
    return np.concatenate(meshes) if meshes else np.empty((0,3,3))


def cylinder(a,b,radius,sides=8):
    axis=np.asarray(b)-a;axis/=max(1e-8,np.linalg.norm(axis))
    u=np.cross(axis,[0.,0.,1.] if abs(axis[2])<.9 else [0.,1.,0.]);u/=max(1e-8,np.linalg.norm(u))
    v=np.cross(axis,u);theta=np.arange(sides)*2*np.pi/sides
    ring=radius*(np.cos(theta)[:,None]*u+np.sin(theta)[:,None]*v)
    lo=np.asarray(a)+ring;hi=np.asarray(b)+ring;faces=[]
    for i in range(sides):
        j=(i+1)%sides
        faces.extend(([lo[i],lo[j],hi[j]],[lo[i],hi[j],hi[i]],[a,lo[j],lo[i]],[b,hi[i],hi[j]]))
    return np.array(faces)


def box(center,rotation,half):
    vertices=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])*half
    vertices=vertices@rotation.T+center
    faces=[]
    for a,b,c,d in ((0,4,6,2),(1,3,7,5),(0,1,5,4),(2,6,7,3),(0,2,3,1),(4,5,7,6)):
        faces.extend((vertices[[a,c,b]],vertices[[a,d,c]]))
    return np.array(faces)


def render(frame,width=840,height=480,yaw=32,zoom=1.,show_sensors=False):
    center=frame['center'];angle=math.radians(yaw)
    right=np.array([math.cos(angle),math.sin(angle),0.])
    depth=np.array([-math.sin(angle),math.cos(angle),.95]);depth/=np.linalg.norm(depth)
    up=np.cross(right,depth);scale=min(width/6,height/3.5)*zoom;distance=14.
    sky=np.array([175,192,203]);horizon=np.array([218,219,207])
    gradient=np.linspace(0,1,height)[:,None,None]
    image=Image.fromarray(np.repeat((sky[None,None,:]*(1-gradient)+horizon[None,None,:]*gradient).astype(np.uint8),width,axis=1))
    draw=ImageDraw.Draw(image)
    def project(p):
        p=np.asarray(p)-center
        perspective=distance/np.maximum(2.,distance-p@depth)
        return np.stack((width*.5+scale*(p@right)*perspective,height*.60-scale*(p@up)*perspective),axis=-1)
    light=np.array([-.45,-.35,.82]);light/=np.linalg.norm(light)
    def mesh(triangles,base,ground=False):
        if len(triangles)==0:return
        mid=triangles.mean(axis=1)
        keep=(np.linalg.norm(mid[:,:2]-center[:2],axis=1)<12/max(.65,zoom))&((mid-center)@depth<distance-1)
        triangles=triangles[keep];mid=mid[keep]
        colors=np.broadcast_to(base,(len(keep),3))[keep].astype(float)
        n=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-8)
        if ground:n=np.where(n[:,2,None]<0,-n,n)
        illumination=.58+.42*np.maximum(0,n@light)
        grain=1.+(.012 if ground else .018)*np.sin(mid[:,0]*.7+mid[:,1]*.9)*np.cos(mid[:,1]*.6)
        colors*=illumination[:,None]*grain[:,None]
        fog=np.clip((np.linalg.norm(mid-center,axis=1)-5)/20,0,.4)[:,None]
        colors=np.clip(colors*(1-fog)+horizon*fog,0,255).astype(np.uint8)
        pixels=project(triangles)
        # Far surfaces first, then near surfaces: correct depth order for this camera.
        for i in np.argsort(mid@depth):
            p=pixels[i]
            if p[:,0].max()<0 or p[:,0].min()>width or p[:,1].max()<0 or p[:,1].min()>height:continue
            draw.polygon([tuple(x) for x in p],fill=tuple(colors[i]))
    mesh(frame['terrain'],[153,149,120],True)
    # Subtle contact shadow anchored to measured ground height.
    ground=frame.get('ground_z',center[2]-.26)
    theta=np.linspace(0,2*np.pi,28)
    shadow=np.c_[center[0]+.34*np.cos(theta),center[1]+.24*np.sin(theta),np.full(28,ground+.006)]
    shade=Image.new('RGBA',image.size,(0,0,0,0))
    ImageDraw.Draw(shade).polygon([tuple(x) for x in project(shadow)],fill=(30,33,26,70))
    image=Image.alpha_composite(image.convert('RGBA'),shade.filter(ImageFilter.GaussianBlur(5))).convert('RGB');draw=ImageDraw.Draw(image)
    meshes=[];materials=[]
    def add(triangles,color):
        meshes.append(triangles);materials.append(np.tile(color,(len(triangles),1)))
    add(frame.get('obstacles',np.empty((0,3,3))),[142,137,123])
    for leg in frame['legs']:
        for i,(a,b) in enumerate(zip(leg[:-1],leg[1:])):
            add(cylinder(a,b,(.026,.025,.019)[min(i,2)]),[181,190,192] if i<2 else [79,91,96])
        for p in leg:
            add(box(p,np.eye(3),np.array([.026,.026,.026])),[49,59,65])
    add(box(center,frame['rotation'],np.array([.18,.115,.055])),[93,109,117])
    lid=center+frame['rotation']@np.array([0.,0.,.061])
    add(box(lid,frame['rotation'],np.array([.14,.085,.008])),[188,196,194])
    for guard in frame['guards']:
        for a,b in zip(guard[:-1],guard[1:]):add(cylinder(a,b,.006,6),[156,164,168])
    mesh(np.concatenate(meshes),np.concatenate(materials))
    route=frame.get('route_path',[])
    if len(route)>1:
        route=np.asarray(route);visible=np.c_[route,np.full(len(route),ground+.045)]
        pixels=project(visible);draw.line([tuple(p) for p in pixels],fill='#68e1bb',width=3)
        for p in pixels[::4]:draw.ellipse((p[0]-2,p[1]-2,p[0]+2,p[1]+2),fill='#b5f7c8')
    # A compact marker also indicates targets beyond the viewport.
    goal=project(frame['goal']);point=np.clip(goal,[35,35],[width-85,height-30])
    delta=goal-point
    if np.linalg.norm(delta)>4:
        direction=delta/max(1e-8,np.linalg.norm(delta));side=np.array([-direction[1],direction[0]])
        arrow=np.array([point+direction*10,point-direction*5+side*5,point-direction*5-side*5])
        draw.polygon([tuple(x) for x in arrow],fill='#dfac52')
    else:
        draw.line([tuple(point),tuple(point+[0,-30])],fill='#d3a24d',width=2)
        draw.polygon([tuple(point+[0,-30]),tuple(point+[17,-25]),tuple(point+[0,-20])],fill='#e8bd6c')
    label=f"TARGET  {np.linalg.norm(frame['goal']-center):.1f} m"
    draw.rounded_rectangle((point[0]-7,point[1]+6,point[0]+89,point[1]+24),radius=4,fill='#27343a')
    draw.text(tuple(point+[0,10]),label,fill='#f0d7a4')
    if show_sensors:
        lidar=frame.get('lidar')
        if lidar and lidar['valid']:
            origin=project(lidar['origin'])
            for i in range(0,len(lidar['ranges']),4):
                point=project(lidar['endpoints'][i])
                draw.line([tuple(origin),tuple(point)],fill='#468a87',width=1)
                if lidar['hits'][i]:draw.ellipse((point[0]-2,point[1]-2,point[0]+2,point[1]+2),fill='#9de2c7')
        for i,p in enumerate(project(frame['feet'])):
            draw.ellipse((p[0]-4,p[1]-4,p[0]+4,p[1]+4),outline='#a0e3bf' if frame['contacts'][i]>0 else '#e6ae77',width=1)
    return image
