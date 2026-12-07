"""Use the project's existing perspective renderer for actual robot execution."""
import numpy as np
from PIL import ImageDraw


def render_execution(data,index,width=400,height=245):
    from soveris.scene_renderer import render
    frame={k:np.array(v) if k not in ('agents',) else v for k,v in data['frames'][index].items()}
    frame['terrain']=np.array(data['terrain']);frame['obstacles']=np.array(data['obstacles'])
    frame['obstacles']=frame['obstacles'].reshape(-1,3,3)
    image=render(frame,width,height,zoom=2.3,show_sensors=False)
    # Same projection as the shared renderer for physical COM/contact markers.
    angle=np.deg2rad(32);right=np.array([np.cos(angle),np.sin(angle),0])
    depth=np.array([-np.sin(angle),np.cos(angle),.95]);depth/=np.linalg.norm(depth);up=np.cross(right,depth)
    def project(p):
        v=np.asarray(p)-frame['center'];scale=min(width/6,height/3.5)*2.3*14/max(2,14-v@depth)
        return width*.5+scale*(v@right),height*.60-scale*(v@up)
    draw=ImageDraw.Draw(image)
    for p,loaded in zip(frame['feet'],frame['loads']):
        if loaded>1e-6:
            x,y=project(p);draw.ellipse((x-3,y-3,x+3,y+3),fill='#38b77d')
    x,y=project(frame['com']);draw.ellipse((x-4,y-4,x+4,y+4),fill='#f5cb4b')
    draw.text((10,10),'Actual Bullet execution / learned controller',fill='#243438')
    return image
