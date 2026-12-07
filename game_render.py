"""Offline Panda3D renderer. Physics and training never import ShowBase."""
import math
import numpy as np
from PIL import Image, ImageTk
from panda3d.core import (loadPrcFileData, GeomVertexData, GeomVertexFormat,
    GeomVertexWriter, Geom, GeomTriangles, GeomNode, AmbientLight,
    DirectionalLight, Vec4, Fog, Material, Texture, SamplerState)


def mesh_node(name,triangles,colors,normals=None):
    data=GeomVertexData(name,GeomVertexFormat.getV3n3c4t2(),Geom.UHStatic)
    vertex=GeomVertexWriter(data,'vertex'); normal=GeomVertexWriter(data,'normal'); color=GeomVertexWriter(data,'color')
    uv=GeomVertexWriter(data,'texcoord')
    primitives=GeomTriangles(Geom.UHStatic)
    for i,(tri,col) in enumerate(zip(triangles,colors)):
        n=np.cross(tri[1]-tri[0],tri[2]-tri[0]); n/=max(np.linalg.norm(n),1e-9)
        for j,p in enumerate(tri):vertex.addData3f(*map(float,p)); normal.addData3f(*map(float,n if normals is None or n[2]<.6 else normals[i,j])); color.addData4f(*col); uv.addData2f(float(p[0]*2),float(p[1]*2))
        primitives.addVertices(i*3,i*3+1,i*3+2)
    geom=Geom(data); geom.addPrimitive(primitives); node=GeomNode(name); node.addGeom(geom)
    return node


def box_mesh():
    p=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],float)
    faces=((0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7))
    return np.array([p[list(t)] for a,b,c,d in faces for t in ((a,b,c),(a,c,d))])


class GameRenderer:
    def __init__(self,width=768,height=480,shadows=True):
        loadPrcFileData('',f'window-type offscreen\nwin-size {width} {height}\naudio-library-name null\nsync-video false\nshow-frame-rate-meter false\nframebuffer-multisample false\nnotify-level warning\n')
        from direct.showbase.ShowBase import ShowBase
        self.base=ShowBase(windowType='offscreen')
        if not self.base.win:raise RuntimeError('No offscreen graphics context')
        self.base.disableMouse(); self.base.setBackgroundColor(.45,.58,.66,1)
        self.base.camLens.setFov(52); self.base.camLens.setNearFar(.08,90)
        self.root=self.base.render.attachNewNode('scene'); self.tile_nodes={}; self.rock_nodes=[]; self.world_id=None
        ambient=AmbientLight('sky'); ambient.setColor((.38,.43,.48,1)); self.root.setLight(self.root.attachNewNode(ambient))
        sunlight=DirectionalLight('sun'); sunlight.setColor((1.,.91,.74,1))
        if shadows:sunlight.setShadowCaster(True,1024,1024)
        sunlight.getLens().setFilmSize(18,18); sunlight.getLens().setNearFar(1,40)
        self.sun=self.root.attachNewNode(sunlight); self.root.setLight(self.sun)
        self.root.setShaderAuto()
        fog=Fog('distance haze'); fog.setColor(.45,.58,.66); fog.setExpDensity(.035); self.root.setFog(fog)
        self.box=box_mesh(); white=[(1,1,1,1)]*len(self.box)
        self.prototype=mesh_node('machined box',self.box,white)
        from open_terrain import rock_mesh
        rocks=rock_mesh(); self.rock_prototype=mesh_node('weathered stone',rocks,[(1,1,1,1)]*len(rocks))
        rng=np.random.default_rng(761); grain=rng.integers(168,256,(256,256,1),dtype=np.uint8)
        self.gravel=Texture('offline mineral grain'); self.gravel.setup2dTexture(256,256,Texture.TUnsignedByte,Texture.FRgb)
        self.gravel.setRamImage(np.repeat(grain,3,axis=2).tobytes()); self.gravel.setMinfilter(SamplerState.FTLinearMipmapLinear); self.gravel.setMagfilter(SamplerState.FTLinear)
        self.floor=self.root.attachNewNode(self.prototype.makeCopy()); self.floor.setScale(30,30,.05); self.floor.setColor(.12,.11,.10,1)
        metal=Material(); metal.setSpecular(Vec4(.7,.75,.8,1)); metal.setShininess(48)
        self.shell=self.root.attachNewNode(self.prototype.makeCopy()); self.shell.setScale(.18,.115,.055); self.shell.setColor(.08,.35,.37,1); self.shell.setMaterial(metal)
        from bullet_backend import GUARD_PATHS,GUARD_RADIUS
        self.guards=self.root.attachNewNode('roll guards')
        self.guards.setColor(.55,.61,.64,1); self.guards.setMaterial(metal)
        for path in GUARD_PATHS:
            for start,end in zip(path,path[1:]):
                bar=self.guards.attachNewNode(self.prototype.makeCopy())
                bar.setPos(*map(float,(start+end)/2)); bar.lookAt(*map(float,end))
                bar.setScale(GUARD_RADIUS,float(np.linalg.norm(end-start))/2,GUARD_RADIUS)
        self.guards.flattenStrong()
        self.limbs=[]
        for i in range(18):
            part=self.root.attachNewNode(self.prototype.makeCopy()); part.setColor(*((.21,.34,.38,1) if i%3==0 else (.55,.61,.64,1))); part.setMaterial(metal); self.limbs.append(part)
        sphere=self.base.loader.loadModel('models/misc/sphere')
        self.foot_mounts=[self.root.attachNewNode('sole') for _ in range(6)]
        self.foot_pads=[sphere.copyTo(mount) for mount in self.foot_mounts]
        self.stud_meshes=[]
        for pad in self.foot_pads:pad.setColor(.15,.17,.18,1)
        self.marker=self.root.attachNewNode(self.prototype.makeCopy()); self.marker.setScale(.035,.035,.65); self.marker.setColor(1,.56,.08,1); self.marker.setLightOff()
        self.revision=-1

    def terrain(self,world):
        if self.world_id!=id(world):
            for node in self.tile_nodes.values():node.removeNode()
            for node in self.stud_meshes:node.removeNode()
            self.stud_meshes=[]
            if len(world.foot_studs):
                from foot_geometry import FACES
                tris=world.foot_studs[:,FACES].reshape(-1,3,3)
                mesh=mesh_node('traction studs',tris,[(.65,.68,.70,1.)]*len(tris))
                self.stud_meshes=[mount.attachNewNode(mesh.makeCopy()) for mount in self.foot_mounts]
            for pad in self.foot_pads:
                pad.setScale(world.foot_radius,world.foot_radius+world.foot_pad_span/2,world.foot_radius)
            self.tile_nodes={}; self.world_id=id(world); self.revision=-1
        if self.revision==world.tile_revision:return
        for key in list(self.tile_nodes):
            if key not in world.tiles or self.tile_nodes[key].getPythonTag('level')!=world.tile_levels[key]:
                self.tile_nodes.pop(key).removeNode()
        self.rock_nodes=[]
        for key,(triangles,nodes,rocks) in world.tiles.items():
            if key not in self.tile_nodes:
                group=self.root.attachNewNode(f'tile {key}'); self.tile_nodes[key]=group
                level=world.tile_levels[key]; group.setPythonTag('level',level)
                colors=[]
                for tri in triangles:
                    p=tri.mean(axis=0); n=np.cross(tri[1]-tri[0],tri[2]-tri[0]); slope=abs(n[2])/max(np.linalg.norm(n),1e-9)
                    tint=.91+.09*math.sin(p[0]*23+p[1]*19)
                    base=(.40,.43,.28) if slope>.90 else (.40,.37,.32)
                    if p[2]>1.1:base=(.51,.50,.46)
                    colors.append((*[v*tint for v in base],1))
                from open_terrain import elevation
                x,y=triangles[:,:,0],triangles[:,:,1]; delta=.02
                dx=(elevation(x+delta,y,world.seed,level)-elevation(x-delta,y,world.seed,level))/(2*delta)
                dy=(elevation(x,y+delta,world.seed,level)-elevation(x,y-delta,world.seed,level))/(2*delta)
                normals=np.stack((-dx,-dy,np.ones_like(dx)),axis=-1); normals/=np.linalg.norm(normals,axis=-1,keepdims=True)
                ground=group.attachNewNode(mesh_node('eroded terrain',triangles,colors,normals)); ground.setTexture(self.gravel)
                for k,(pos,half,angle,loose) in enumerate(rocks):
                    rock=group.attachNewNode(self.rock_prototype.makeCopy()); rock.setName(f'rock-{k}'); rock.setScale(*map(float,half)); rock.setColor(.45,.41,.34,1); rock.setTexture(self.gravel)
            group=self.tile_nodes[key]
            for k,physics in enumerate(nodes[1:]):self.rock_nodes.append((group.find(f'**/rock-{k}'),physics))
        self.revision=world.tile_revision

    def render(self,world,camera):
        self.terrain(world)
        self.shell.setPos(world.body.getPos()); self.shell.setQuat(world.body.getQuat())
        self.guards.setPos(world.body.getPos()); self.guards.setQuat(world.body.getQuat())
        for i,points in enumerate(world.visual_legs()):
            for j in range(3):
                p,q=np.asarray(points[j]),np.asarray(points[j+1]); part=self.limbs[i*3+j]
                part.setPos(*map(float,(p+q)/2)); part.lookAt(*map(float,q)); part.setScale(.018,float(np.linalg.norm(q-p))/2,.018)
            mount=self.foot_mounts[i]
            mount.setPos(*points[-1]); mount.setQuat(world.legs[i][2].getQuat())
        for visual,physics in self.rock_nodes:visual.setPos(physics.getPos()); visual.setQuat(physics.getQuat())
        goal=world.target.copy(); goal[2]+=.42; self.marker.setPos(*map(float,goal))
        center=camera.center.copy(); center[2]=max(.3,center[2])
        self.floor.setPos(float(center[0]),float(center[1]),-3.05)
        angle=math.radians(camera.yaw); distance=6.8/camera.zoom
        self.base.camera.setPos(float(center[0]+math.sin(angle)*distance),float(center[1]-math.cos(angle)*distance),float(center[2]+distance*math.tan(math.radians(camera.pitch))))
        self.base.camera.lookAt(*map(float,center))
        self.sun.setPos(float(center[0]-6),float(center[1]-8),float(center[2]+12)); self.sun.lookAt(*map(float,center))
        self.base.graphicsEngine.renderFrame()
        texture=self.base.win.getScreenshot()
        return Image.frombytes('RGB',(texture.getXSize(),texture.getYSize()),bytes(texture.getRamImageAs('RGB'))).transpose(Image.Transpose.FLIP_TOP_BOTTOM)

    def close(self):
        self.base.destroy()


def minimap_terrain(world):
    """One pixel per terrain cell, rebuilt only when the loaded tiles change."""
    cached=getattr(world,'_map_cache',None)
    if cached is not None and cached[0]==world.tile_revision:return cached[1:]
    from open_terrain import SIZE,CELLS
    keys=np.array(list(world.tiles))
    lo=keys.min(axis=0); hi=keys.max(axis=0)+1
    nx,ny=(hi-lo)*CELLS
    pixels=np.full((ny,nx,3),(23,40,44),dtype=np.uint8)
    for (ix,iy),(triangles,_,_) in world.tiles.items():
        # Skip vertical fissure walls, keeping holes visible.
        a=triangles[:,1,:2]-triangles[:,0,:2]
        b=triangles[:,2,:2]-triangles[:,0,:2]
        centers=triangles[np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])>1e-8].mean(axis=1)
        cell=np.floor((centers[:,:2]-lo*SIZE)*(CELLS/SIZE)).astype(int)
        pixels[ny-1-cell[:,1],cell[:,0]]=np.where(centers[:,2,None]>.7,(146,144,128),(83,104,76))
    atlas=Image.fromarray(pixels)
    world._map_cache=(world.tile_revision,atlas,lo[0]*SIZE,hi[1]*SIZE,CELLS/SIZE)
    return world._map_cache[1:]


def overlay(canvas,world,width,height):
    """Local 2-D map: the target is visible even when behind the camera."""
    mx,my,size=width-164,14,148; span=12.; p=world.d.qpos[:2]
    def project(xy):return mx+size/2+(xy[0]-p[0])*size/span,my+size/2-(xy[1]-p[1])*size/span
    atlas,left,top,scale=minimap_terrain(world)
    x0=(p[0]-left-span/2)*scale; y0=(top-p[1]-span/2)*scale
    background=atlas.transform((size,size),Image.Transform.EXTENT,
                               (x0,y0,x0+span*scale,y0+span*scale),Image.Resampling.NEAREST)
    canvas.map_photo=ImageTk.PhotoImage(background,master=canvas)
    canvas.create_image(mx,my,image=canvas.map_photo,anchor='nw',tags='frame')
    canvas.create_rectangle(mx,my,mx+size,my+size,outline='#91a8a3',tags='frame')
    tx,ty=project(world.target[:2]); tx=np.clip(tx,mx+6,mx+size-6); ty=np.clip(ty,my+6,my+size-6)
    canvas.create_oval(tx-5,ty-5,tx+5,ty+5,fill='#ffba45',outline='white',tags='frame')
    x,y=project(p); canvas.create_oval(x-3,y-3,x+3,y+3,fill='#5cffe3',outline='',tags='frame')
    canvas.create_text(14,16,anchor='nw',text=f'ЦЕЛ {world.goal_serial} • {np.linalg.norm(world.target-world.d.qpos[:3]):.2f} m\nДостигнати: {world.goals_reached} • {world.total_energy:.1f} J (оценка)',fill='#fff2cd',font=('Segoe UI',10,'bold'),tags='frame')
