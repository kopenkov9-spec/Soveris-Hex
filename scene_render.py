"""Lightweight 3D-style canvas renderer. All positions come from Bullet physics."""
import math
import numpy as np


def draw_navigation_software(canvas,world,width,height,camera):
    """CPU fallback: render the same triangle collision mesh without OpenGL."""
    from PIL import Image, ImageDraw, ImageTk
    from foot_geometry import FACES
    from bullet_backend import mat
    yaw=math.radians(camera.yaw); scale=min(width/7,height/4.5)*camera.zoom
    right=np.array([math.cos(yaw),math.sin(yaw),0.])
    depth=np.array([-math.sin(yaw),math.cos(yaw),math.tan(math.radians(camera.pitch))]); depth/=np.linalg.norm(depth)
    up=np.cross(right,depth)
    def project(points):
        p=np.asarray(points)-camera.center
        return np.column_stack((width/2+scale*(p@right),height*.57-scale*(p@up)))
    frame=Image.new('RGB',(width,height),'#819ba5')
    draw=ImageDraw.Draw(frame)
    triangles=np.concatenate([v[0] for v in world.tiles.values()])
    centers=triangles.mean(axis=1); keep=np.linalg.norm(centers[:,:2]-camera.center[:2],axis=1)<7/camera.zoom
    triangles=triangles[keep]; centers=centers[keep]; pixels=project(triangles.reshape(-1,3)).reshape(-1,6)
    xs,ys=pixels[:,::2],pixels[:,1::2]
    visible=(xs.max(axis=1)>=0)&(xs.min(axis=1)<width)&(ys.max(axis=1)>=0)&(ys.min(axis=1)<height)
    triangles,centers,pixels=triangles[visible],centers[visible],pixels[visible]
    normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-9)
    light=.65+.35*np.maximum(0,normals@[-.4,-.4,.82])
    colors=(light[:,None]*[132,143,104]).astype(np.uint8).tolist()
    items=[(z,('poly',xy,tuple(color))) for z,xy,color in zip(centers@depth,pixels.tolist(),colors)]
    for points in (*world.visual_legs(),*world.visual_guards()):
        for p,q in zip(points[:-1],points[1:]):items.append(((np.array(p)+q)@depth/2,('line',project([p,q]).ravel(),'#c4d1d1')))
    pad_radius=scale*world.foot_radius
    for foot,(_,_,tibia) in zip(world.feet,world.legs):
        offset=np.array(tibia.getQuat().getForward())*(world.foot_pad_span/2)
        items.append((foot@depth,('pad',project([foot-offset,foot+offset]),'#30373a')))
        if len(world.foot_studs):
            studs=world.foot_studs@mat(tibia.getQuat()).T+foot
            # Project each shared vertex once and reuse it for all visible facets.
            screen=project(studs.reshape(-1,3)).reshape(-1,8,2)
            faces=studs[:,FACES].reshape(-1,3,3)
            front=np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0])@depth<0
            pixels=screen[:,FACES].reshape(-1,6)[front]
            items.extend((z,('poly',xy,'#a6adb0')) for z,xy in zip(faces[front].mean(axis=1)@depth,pixels.tolist()))
    body=world.d.qpos[:3]; m=world.d.xmat[0].reshape(3,3)
    shell=np.array([[-.18,-.115,.055],[.18,-.115,.055],[.18,.115,.055],[-.18,.115,.055]])@m.T+body
    items.append((body@depth,('poly',project(shell).ravel(),'#206f75')))
    for _,(kind,points,col) in sorted(items,key=lambda item:item[0],reverse=True):
        if kind=='poly':draw.polygon(list(points),fill=col)
        elif kind=='pad':
            draw.line(points.ravel().tolist(),fill=col,width=max(1,round(2*pad_radius)))
            for x,y in points:draw.ellipse((x-pad_radius,y-pad_radius,x+pad_radius,y+pad_radius),fill=col)
        else:draw.line(list(points),fill=col,width=max(2,round(scale*.035)))
    goal=world.target; beam=np.array([goal,goal+[0,0,.8]])
    draw.line(project(beam).ravel().tolist(),fill='#ffd065',width=4)
    canvas.terrain_photo=ImageTk.PhotoImage(frame,master=canvas)
    canvas.create_image(0,0,anchor='nw',image=canvas.terrain_photo,tags='frame')

class FollowCamera:
    """World-space camera with a dead zone; ignores leg and body bobbing."""
    def __init__(self,position,surface=0.):
        p=np.asarray(position,dtype=float)
        self.center=np.array([p[0]+1.0,p[1],.12+max(0.,surface)*.45])
        self.yaw=24.; self.zoom=1.
        self.target_yaw=24.; self.target_zoom=1.
        self.pitch=self.target_pitch=38.

    def update(self,position,surface,dt,follow=True):
        dt=float(np.clip(dt,0.,.10))
        f=1-math.exp(-dt*4.)
        self.yaw+=(self.target_yaw-self.yaw)*f
        self.zoom+=(self.target_zoom-self.zoom)*f
        self.pitch+=(self.target_pitch-self.pitch)*f
        if not follow:return
        p=np.asarray(position,dtype=float)
        desired=np.array([p[0]+1.0,p[1],.12+max(0.,surface)*.45])
        delta=desired-self.center
        # A stationary map inside this region; jumps do not move the camera.
        dead=np.array([.55,.50,.12])/max(.65,self.zoom)
        shift=np.sign(delta)*np.maximum(np.abs(delta)-dead,0.)
        self.center+=np.clip(shift*(1-math.exp(-dt*2.4)),-1.35*dt,1.35*dt)

    def pan(self,dx,dy,scale):
        a=math.radians(self.yaw); c,s=math.cos(a), math.sin(a)
        self.center[:2]-=(np.array([c,-s])*dx+np.array([s,c])*dy/math.sin(math.radians(43)))/max(1.,scale)


def draw_scene(canvas, world, width, height, yaw=24., zoom=1., trail=(), camera_center=None):
    tag = 'frame'
    if width < 20 or height < 20:
        return
    angle = math.radians(yaw)
    right = np.array([math.cos(angle), -math.sin(angle), 0.])
    forward = np.array([math.sin(angle), math.cos(angle), 0.])
    elevation = math.radians(43)
    up = np.array([-forward[0]*math.sin(elevation), -forward[1]*math.sin(elevation), math.cos(elevation)])
    depth = forward*math.cos(elevation)+np.array([0., 0., math.sin(elevation)])
    center = world.d.qpos[:3].copy() if camera_center is None else np.asarray(camera_center,dtype=float)
    adventure=getattr(world,'adventure',False)
    floor=getattr(world,'terrain_base',0.)
    if camera_center is None:center[2]=.12+max(0.,world.height_at(center[None,:2])[0])*.45
    scale = min(width/5.25, height/2.95)*zoom
    origin = np.array([width*.5, height*.54])

    def project(points):
        p = np.asarray(points)-center
        return np.column_stack((origin[0]+scale*(p@right), origin[1]-scale*(p@up))).ravel().tolist()

    def line(points, color, size=1, **kw):
        canvas.create_line(*project(points), fill=color, width=size, tags=tag, **kw)

    def poly(points, color, outline=''):
        canvas.create_polygon(*project(points), fill=color, outline=outline, tags=tag)

    def dot(point, radius, color, outline=''):
        x, y = project([point])
        canvas.create_oval(x-radius, y-radius, x+radius, y+radius, fill=color, outline=outline, tags=tag)

    # Ground grid stays in world coordinates as the camera tracks the body.
    canvas.create_rectangle(0, 0, width, height, fill='#233c42' if adventure else '#101c28', outline='', tags=tag)
    if adventure:
        for i,col in enumerate(('#527b83','#4a727d','#416675','#3d5965','#374e58')):
            canvas.create_rectangle(0,height*i*.08,width,height*(i+1)*.08,fill=col,outline='',tags=tag)
    extent = max(5.0, 4.2/zoom)
    step = .50 if zoom > .75 else 1.
    startx = math.floor((center[0]-extent)/step)*step
    starty = math.floor((center[1]-extent)/step)*step
    endx, endy = center[0]+extent, center[1]+extent
    for x in np.arange(startx, endx, step):
        line([[x,starty,floor],[x,endy,floor]], '#2a4050' if round(x/step)%4==0 else '#1e303e')
    for y in np.arange(starty, endy, step):
        line([[startx,y,floor],[endx,y,floor]], '#2a4050' if round(y/step)%4==0 else '#1e303e')
    if len(trail)>1 and not adventure:
        line([[p[0],p[1],.006] for p in trail], '#3b9e91', 2)
    if not adventure:line([[center[0]-extent,0,.002],[center[0]+extent,0,.002]], '#4e6977', 1, dash=(6,8))

    # Painter order for solid terrain and shell faces.
    faces = [(0,1,2,3),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
    corners = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
    primitives = []

    def box(pos, half, matrix, palette, outline, tessellate=False):
        pts = (corners*np.array(half))@matrix.T+pos
        for face, color in zip(faces,palette):
            p=pts[list(face)]
            # Back faces cannot occlude the robot. Split large nearby faces so
            # painter sorting does not place an entire hill over a nearby foot.
            if np.dot(np.mean(p,axis=0)-pos,depth)<=0:continue
            if tessellate:
                nu=max(1,int(np.ceil(np.linalg.norm(p[1]-p[0])/.40)))
                nv=max(1,int(np.ceil(np.linalg.norm(p[3]-p[0])/.45)))
                # Vectorized subdivision and projection: no per-cell NumPy
                # allocations in the render loop on the older Xeon.
                u=np.linspace(0,1,nu+1)[:,None,None]; v=np.linspace(0,1,nv+1)[None,:,None]
                g=p[0]+u*(p[1]-p[0])+v*(p[3]-p[0])
                cells=np.stack((g[:-1,:-1],g[1:,:-1],g[1:,1:],g[:-1,1:]),axis=2).reshape(-1,4,3)
                order=np.mean(cells@depth,axis=1)
                pixels=np.stack((origin[0]+scale*((cells-center)@right),origin[1]-scale*((cells-center)@up)),axis=-1).reshape(-1,8).tolist()
                for d,q in zip(order,pixels):
                    primitives.append((float(d),lambda q=q,c=color:canvas.create_polygon(*q,fill=c,outline=c,tags=tag)))
            else:primitives.append((float(np.mean(p@depth)), lambda p=p,c=color,o=outline:poly(p,c,o)))

    for x,y,sx,sy,ht,ang in world.blocks:
        if abs(x-center[0])>extent or abs(y-center[1])>extent:
            continue
        c,s=math.cos(ang),math.sin(ang)
        matrix=np.array([[c,0,s],[0,1,0],[-s,0,c]])
        palette=['#293c48','#70828d','#3a4e59','#4c626d','#374b56','#526875']
        if adventure:
            altitude=floor+ht
            tint=int((math.sin(x*7.2+y*5.3)+1)*5)
            topbase=(109,137,84) if altitude<.09 else (128,145,94) if altitude<.32 else (163,159,128)
            top='#%02x%02x%02x'%tuple(min(255,v+tint) for v in topbase)
            palette=['#3e3c37',top,'#695740','#816b4e','#4d453a','#736147']
        box(np.array([x,y,floor+ht/2]),[sx,sy,ht/2],matrix,palette,'#283c47',
            adventure and abs(x-world.d.qpos[0])<sx+.65)
        # Subtle path paint follows the real surface and stops at gaps.
        if adventure and abs(y)<=sy and abs(ang)<.001:
            pts=np.array([[x-sx+.015,0,floor+ht+.003],[x+sx-.015,0,floor+ht+.003]])
            if sx>.02:primitives.append((float(np.mean(pts@depth))+.005,lambda p=pts:line(p,'#bdba89',1,dash=(4,6))))

    legs = world.visual_legs()
    for path in world.visual_guards():
        for p,q in zip(path,path[1:]):
            primitives.append((float(((p+q)/2)@depth),lambda p=p,q=q:line([p,q],'#9baeb5',max(2,scale*.024))))
    body = world.d.qpos[:3]
    matrix = world.d.xmat[0].reshape(3,3)
    # Soft shadow and contact indicators drawn on the floor.
    ground = body.copy(); ground[2]=world.height_at(body[None,:2])[0]+.009 if adventure else .009
    shadow = [ground+np.array([.33*math.cos(a),.23*math.sin(a),0.]) for a in np.linspace(0,2*math.pi,25)]
    if not adventure:poly(shadow,'#0c1721')
    else:
        primitives.append((float(ground@depth),lambda:poly(shadow,'#263c35')))
    box(body,[.18,.115,.055],matrix,
        ['#304551','#42a7a5','#287679','#207075','#2f8f90','#235b65'],'#102b35')
    led = body+matrix@np.array([.095,0,.060])
    primitives.append((float(led@depth),lambda:dot(led,max(2,scale*.014),'#ffb65c' if world.recovering else '#b8fff0','#103a42')))

    def limb(p, q, color, size):
        line([p,q],'#101922',size+3,capstyle='round')
        line([p,q],color,size,capstyle='round')
        line([p,q],'#a7c5ca',max(1,size*.22),capstyle='round')

    for i, points in enumerate(legs):
        pts=np.asarray(points)
        colors=['#3d9198','#60949e','#a5aeb6']
        for j in range(3):
            p,q=pts[j],pts[j+1]
            size=max(3,scale*[.040,.038,.030][j])
            primitives.append((float(((p+q)/2)@depth),lambda p=p,q=q,c=colors[j],s=size:limb(p,q,c,s)))
        for j,p in enumerate(pts):
            radius=max(2.5,scale*(.029 if j<3 else .023))
            contact=world.d.sensordata[i]>0
            color='#d5ffbc' if j==3 and contact else ('#e8ab68' if j==3 else '#56858f')
            primitives.append((float(p@depth)+.001,lambda p=p,r=radius,c=color:dot(p,r,c,'#142832')))

    for _,draw in sorted(primitives,key=lambda item:item[0]):
        draw()
    state='EDGE ESCAPE' if getattr(world,'edge_active',False) else ('RECOVERY' if world.recovering else ('AIRBORNE' if getattr(world,'airborne',False) else ('JUMP' if getattr(world,'jump_stage',0) else ('RETREAT' if getattr(world,'reverse',False) else ('ADVENTURE' if adventure else ('UPRIGHT' if world.recovery_success else 'LOCOMOTION'))))))
    color='#ffbc73' if world.recovering else '#8ce8c8'
    canvas.create_rectangle(12,12,166,59,fill='#10202b',outline='#314652',tags=tag)
    canvas.create_text(23,23,text='SKYRUN  /  HEX-06',font=('Consolas',10,'bold'),fill='#92aebd',anchor='w',tags=tag)
    canvas.create_text(23,43,text=state,font=('Consolas',12,'bold'),fill=color,anchor='w',tags=tag)
    if adventure:
        canvas.create_text(width-12,22,text=f'CHUNK {world.chunk_index}  |  JUMPS {world.jump_count}  |  GAPS {world.gaps_crossed}',font=('Consolas',10,'bold'),fill='#ecf3d5',anchor='e',tags=tag)
        move=getattr(world,'motion',(1.,0.,0.))
        canvas.create_text(23,62,text=f'F {move[0]:+.1f}   S {move[1]:+.1f}   R {move[2]:+.1f}',font=('Consolas',9),fill='#e1eed7',anchor='w',tags=tag)
        if width>500:
            # Fixed top-down navigation strip helps locate the robot among hills.
            mx,my,mw,mh=width-177,39,165,62
            canvas.create_rectangle(mx-4,my-4,mx+mw+4,my+mh+4,fill='#172a28',outline='#7d927f',tags=tag)
            x0=body[0]-1.8; x1=body[0]+4.8; span=x1-x0
            for xx,yy,sx,sy,ht,ang in world.blocks:
                if xx+sx<x0 or xx-sx>x1:continue
                xa=mx+mw*(max(x0,xx-sx)-x0)/span; xb=mx+mw*(min(x1,xx+sx)-x0)/span
                ya=my+mh*(yy-sy+2)/4; yb=my+mh*(yy+sy+2)/4
                col='#839c69' if floor+ht<.22 else '#c2b994'
                canvas.create_rectangle(xa,ya,xb,yb,fill=col,outline='',tags=tag)
            px=mx+mw*(body[0]-x0)/span; py=my+mh*(body[1]+2)/4
            canvas.create_oval(px-3,py-3,px+3,py+3,fill='#fff1a3',outline='#203e43',tags=tag)
    canvas.create_text(width-12,height-12,text='L-DRAG  •  ORBIT    R-DRAG  •  PAN    SCROLL  •  ZOOM',font=('Segoe UI',8),fill='#d8e4d9',anchor='se',tags=tag)
