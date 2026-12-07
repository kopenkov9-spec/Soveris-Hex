"""Offline desktop observatory. Physics runs in a worker; UI consumes bounded snapshots."""
import json
import math
import queue
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
from PIL import Image, ImageDraw, ImageTk
from .audit import ROOT
from .hexapod_adapter import HexapodSession
from .neural import Network

BG='#0b111c';PANEL='#111d2d';FG='#d9e8f4';MUTED='#89a1b7';TEAL='#56e0c0';ORANGE='#f5b566'


class Worker(threading.Thread):
    def __init__(self,seed,level,variant,train=False,training_dir=None,world_profile='nursery',restore_path=None):
        super().__init__(daemon=True,name='SOVERIS physics')
        self.seed=seed;self.level=level;self.variant=variant;self.commands=queue.Queue(maxsize=64)
        self.frames=queue.Queue(maxsize=1);self.shutdown=threading.Event();self.paused=False;self.speed=1.
        self.selected='coordination';self.terrain_revision=None;self.terrain=None;self.session=None
        from .joint_training import TrainingProcess,RUN
        self.trainer=TrainingProcess(training_dir or RUN);self.auto_train=train;self.model_stamp=None
        self.world_profile=world_profile
        self.restore_path=restore_path
        try:self.preferences=json.loads((self.trainer.directory/'ui_settings.json').read_text(encoding='utf-8'))
        except (OSError,ValueError):self.preferences={}
        self.speed=float(self.preferences.get('speed',1.))
        self.resets=0;self.reset_reason='';self.motion_reference=None;self.fallen_ticks=0
        self.biology_enabled=False;self.biology_weight=.5;self.biology_error='';self.reset_info={}
        try:self.reset_info=json.loads((self.trainer.directory/'motion_reset.json').read_text(encoding='utf-8'))
        except (OSError,ValueError):pass

    def send(self,name,value=None):self.commands.put_nowait((name,value))

    def publish(self,frame):
        try:self.frames.get_nowait()
        except queue.Empty:pass
        self.frames.put_nowait(frame)

    def run(self):
        try:
            pointer=self.trainer.directory/'continuation/current.json'
            if self.restore_path:self.session=HexapodSession.restore(self.restore_path)
            if self.session is None and pointer.exists():
                context=json.loads(pointer.read_text(encoding='utf-8'))
                saved=pointer.parent/context['slot']
                saved_meta=json.loads((saved/'session.json').read_text(encoding='utf-8'))
                if context['world_profile']==self.world_profile and saved_meta['variant']==self.variant:
                    self.session=HexapodSession.restore(saved)
            if self.session is None:self.session=HexapodSession(self.seed,self.level,self.variant,world_profile=self.world_profile)
            self.session.colony.adaptation=bool(self.preferences.get('adaptation',False))
            self.reload_joint()
            controls=self.trainer.directory/'live_controls.json'
            if controls.exists():
                saved=json.loads(controls.read_text(encoding='utf-8'));c=self.session.colony
                self.session.navigator.enabled=bool(saved.get('autonomous_navigation',True))
                c.blocked={tuple(edge) for edge in saved.get('blocked',[])}
                for name,enabled in saved.get('enabled',{}).items():
                    if name in c.agents:c.set_enabled(name,enabled)
            self.save_controls()
            if self.auto_train:self.trainer.start()
            last_frame=0.
            while not self.shutdown.is_set():
                started=time.monotonic()
                while True:
                    try:name,value=self.commands.get_nowait()
                    except queue.Empty:break
                    try:self.handle(name,value)
                    except Exception as e:self.publish({'error':str(e)})
                s=self.session
                if not self.paused:
                    if not s.advance():self.paused=True
                    self.resets=s.recovery.resets;self.reset_reason=s.recovery.reason
                else:s.safety.last_heartbeat=time.monotonic()  # Explicit human pause is distinct from a stalled active controller.
                if time.monotonic()-last_frame>.15:
                    self.trainer.maintain()
                    self.reload_joint()
                    self.publish(self.snapshot());last_frame=time.monotonic()
                self.shutdown.wait(max(.001,.02/self.speed-(time.monotonic()-started)))
        except Exception:
            self.publish({'error':traceback.format_exc()})
        finally:
            self.trainer.close()
            if self.session:self.session.close()

    def recover(self,reason):
        self.session.enable_continuous();self.session.recovery.recover(self.session,reason);self.terrain_revision=None
        self.motion_reference=None;self.fallen_ticks=0;self.resets+=1;self.reset_reason=reason

    def reload_joint(self):
        path=self.trainer.directory/'latest.npz'
        if not path.exists() or self.variant=='motor':return
        stamp=path.stat().st_mtime_ns
        if stamp==self.model_stamp:return
        from .joint_training import load_checkpoint
        layout,arrays,metadata=load_checkpoint(path)
        layout.apply(self.session,arrays['theta'],preserve_state=True)
        self.session.world.motors.reflexes=bool(metadata['config'].get('reflexes',False))
        self.session.model_iteration=metadata['iteration'];self.model_stamp=stamp
        self.biology_enabled=bool(metadata['config'].get('biological',False));self.biology_weight=float(metadata['config'].get('biology_weight',.5))

    def save_controls(self):
        from .joint_training import atomic_json
        c=self.session.colony
        atomic_json(self.trainer.directory/'live_controls.json',dict(adaptation=c.adaptation,blocked=list(c.blocked),
                    enabled={n:a.enabled for n,a in c.agents.items()},autonomous_navigation=self.session.navigator.enabled))

    def sync_learning_context(self):
        """Explicitly fork this visible simulation, preserving its goal and interactions."""
        running=self.trainer.desired;self.trainer.close();self.save_controls()
        from .joint_training import atomic_json
        path=self.trainer.directory/'continuation'/'live_state'
        self.session.enable_continuous();self.session.save(path)
        atomic_json(path.parent/'current.json',dict(slot='live_state',world_profile=self.world_profile,
                    iteration=self.session.model_iteration,source='visible simulation'))
        if running:self.trainer.start()
        self.reset_reason='Учебното състояние е взето от тази симулация'

    def configure_biology(self,enabled=None,weight=None):
        from .joint_training import JointTrainer
        from dataclasses import replace
        from biological.live import references
        if enabled:
            references('train');references('validation')  # Fail before touching the running trainer.
        running=self.trainer.desired;self.trainer.close()
        trainer=JointTrainer(self.trainer.directory)
        trainer.config=replace(trainer.config,biological=trainer.config.biological if enabled is None else enabled,
            biology_weight=trainer.config.biology_weight if weight is None else float(weight),
            biology_start=trainer.iteration if enabled and not trainer.config.biological else trainer.config.biology_start)
        trainer.save();trainer.status_update(state='stopped',biological=trainer.config.biological,biology_weight=trainer.config.biology_weight)
        self.model_stamp=None;self.reload_joint();self.save_controls()
        if running:self.trainer.start()

    def handle(self,name,value):
        s=self.session;c=s.colony
        if name=='pause':
            if self.paused and (s.done or s.safety.stopped):self.recover('manual resume')
            self.paused=not self.paused
        elif name=='stop':s.safety.stop();self.paused=True;self.trainer.stop()
        elif name=='train':
            if self.trainer.desired:self.trainer.stop()
            else:self.trainer.start()
        elif name=='biology':self.configure_biology(enabled=not self.biology_enabled)
        elif name=='navigation':
            s.navigator.enabled=not s.navigator.enabled;s.navigator.last_plan=-1000;self.save_controls()
        elif name=='biology_weight':self.configure_biology(weight=value)
        elif name=='learn_here':self.sync_learning_context()
        elif name=='world':
            from .learning_world import PROFILES
            if value not in PROFILES:raise ValueError('Unknown world')
            running=self.trainer.running();self.trainer.close()
            from .joint_training import JointTrainer
            from dataclasses import replace
            trainer=JointTrainer(self.trainer.directory);trainer.config=replace(trainer.config,world_profile=value,steps=1500 if value=='routes' else 400,goal_curriculum=value!='routes');trainer.save();trainer.status_update(world_profile=value,state='stopped')
            self.world_profile=value;s.close();self.session=HexapodSession(self.seed,self.level,self.variant,world_profile=value)
            self.terrain_revision=None;self.model_stamp=None;self.paused=False;self.reload_joint()
            if running:self.trainer.start()
        elif name=='speed':self.speed=float(value)
        elif name=='select':self.selected=value
        elif name=='enable':c.set_enabled(value,not c.agents[value].enabled)
        elif name=='cut':
            edge=tuple(value)
            if edge in c.blocked:c.blocked.remove(edge)
            else:c.blocked.add(edge)
        elif name=='adapt':c.adaptation=not c.adaptation
        elif name=='reflex':
            enabled=not s.world.motors.reflexes;running=self.trainer.desired;self.trainer.close()
            from .joint_training import JointTrainer
            from dataclasses import replace
            trainer=JointTrainer(self.trainer.directory);trainer.config=replace(trainer.config,reflexes=enabled);trainer.save()
            trainer.status_update(state='stopped',reflexes=enabled)
            s.world.motors.reflexes=enabled
            if running:self.trainer.start()
        elif name=='save':s.save(value)
        elif name=='restore':
            replacement=HexapodSession.restore(value);s.close();self.session=replacement;self.terrain_revision=None
        elif name=='export':c.agents[self.selected].net.export(value)
        elif name=='import':
            spec=Network.load(value).spec;c.add(spec,replace=spec['name'] in c.agents)
        elif name=='signal':
            signal,values=value;c.publish(signal,values)
        elif name=='test':
            a=c.agents[self.selected];net=Network(a.net.spec)
            result=net(value);self.publish({'notice':json.dumps({'agent':self.selected,'test_input':value,'test_output':result.tolist()})})
        elif name=='goal':s.world.set_goal(value)
        elif name=='reset':
            s.close();self.variant=value;self.session=HexapodSession(self.seed,self.level,value,world_profile=self.world_profile);self.paused=False;self.terrain_revision=None;self.model_stamp=None
        if name in ('adapt','speed'):
            self.preferences.update(adaptation=self.session.colony.adaptation,speed=self.speed)
            from .joint_training import atomic_json
            atomic_json(self.trainer.directory/'ui_settings.json',self.preferences)
        if name in ('world','reset'):
            self.session.colony.adaptation=bool(self.preferences.get('adaptation',False))
            self.motion_reference=None;self.fallen_ticks=0
        if name in ('adapt','enable','cut','world','reset','restore'):self.save_controls()

    def snapshot(self):
        s=self.session;w=s.world;c=s.colony
        if self.terrain_revision!=w.tile_revision:
            self.terrain=np.concatenate([v[0] for v in w.tiles.values()]).copy();self.terrain_revision=w.tile_revision
        from .scene_renderer import obstacle_mesh
        obstacles=obstacle_mesh(w)
        name=self.selected if self.selected in c.agents else next(iter(c.agents))
        frame=w.stereo_frame
        lidar=s.lidar_frame
        return dict(metrics=s.metrics(),paused=self.paused,adaptation=c.adaptation,reflexes=w.motors.reflexes,training=self.trainer.status(),
                    route_map={**s.navigator.snapshot(),'decision':s.navigation_report},route_path=np.array(s.navigator.path),
                    biological=self.biology_enabled,biology_weight=self.biology_weight,motion_reset=self.reset_info,
                    speed=self.speed,training_desired=self.trainer.desired,training_running=self.trainer.running(),
                    resets=self.resets,reset_reason=self.reset_reason,
                    world_profile=s.world_profile,lidar=None if lidar is None else dict(origin=lidar.origin.copy(),endpoints=lidar.endpoints.copy(),
                    ranges=lidar.ranges.copy(),hits=lidar.hits.copy(),valid=lidar.valid,time=lidar.time),
                    center=w.d.qpos[:3].copy(),rotation=w.d.xmat[0].reshape(3,3).copy(),terrain=self.terrain,
                    obstacles=obstacles,ground_z=float(w.height_at(w.d.qpos[None,:2])[0]),
                    legs=np.array(w.visual_legs()),guards=np.array(w.visual_guards()),feet=w.feet.copy(),
                    contacts=w.d.sensordata.copy(),loads=w.foot_load.copy(),goal=w.target.copy(),
                    images=None if frame is None else [frame.left.copy(),frame.right.copy()],
                    objects=[] if frame is None else [o.xyz.tolist() for o in frame.objects],
                    agents={n:dict(enabled=a.enabled,group=a.net.spec['group'],output=a.last_output.tolist(),
                                   calls=a.calls,last_run=a.last_run,parameters=a.net.parameters) for n,a in c.agents.items()},
                    edges=[(src,n) for n,a in c.agents.items() for src,_ in a.ports if src in c.agents and (src,n) not in c.blocked],
                    trace=list(c.trace)[-100:],inspect=c.inspect(name),intent=s.intent.tolist(),
                    peripheral=[c.read(f'leg_{i}',9).tolist() for i in range(6)])


def physical_image(frame,width=840,height=480,yaw=32,zoom=1.,show_sensors=False):
    from .scene_renderer import render
    return render(frame,width,height,yaw,zoom,show_sensors)


def sensor_image(frame):
    image=Image.new('RGB',(690,140),PANEL);draw=ImageDraw.Draw(image)
    if frame.get('images'):
        for i,photo in enumerate(frame['images']):image.paste(Image.fromarray(photo).resize((224,140)),(224*i,0))
    center=np.array([566.,76.]);radius=53
    for r in (radius/2,radius):draw.ellipse((*tuple(center-r),*tuple(center+r)),outline='#375269')
    draw.line([(566,23),(566,129)],fill='#375269');draw.line([(513,76),(619,76)],fill='#375269')
    lidar=frame.get('lidar')
    draw.text((470,3),'LIDAR 360  |  6 m  |  10 Hz',fill=TEAL)
    if lidar and lidar['valid']:
        from .lidar import YAW,RANGE
        distances=lidar['ranges']/RANGE*radius
        points=np.column_stack((center[0]-np.sin(YAW)*distances,center[1]-np.cos(YAW)*distances))
        for point,hit in zip(points,lidar['hits']):
            if hit:draw.ellipse((point[0]-1,point[1]-1,point[0]+1,point[1]+1),fill=TEAL)
        draw.text((627,65),f"{int(lidar['hits'].sum())}\nhits",fill=FG)
    else:draw.text((540,68),'OFFLINE',fill=ORANGE)
    draw.polygon([(566,70),(562,81),(570,81)],fill=ORANGE)
    return image


class Observatory:
    def __init__(self,seed=3001,level=1,variant='full',train=False,training_dir=None,world_profile='nursery',restore_path=None):
        self.root=tk.Tk();self.root.title('SOVERIS | Neural Colony × SKYRUN');self.root.geometry('1480x940');self.root.configure(bg=BG)
        self.frame=None;self.yaw=32;self.zoom=1.;self.photos=[];self.last_inspect=None;self.show_sensors=False
        style=ttk.Style();style.theme_use('clam');style.configure('TFrame',background=BG)
        style.configure('TButton',background=PANEL,foreground=FG,padding=6);style.configure('TCombobox',fieldbackground=PANEL,foreground=FG)
        style.map('TCombobox',fieldbackground=[('readonly',PANEL)],foreground=[('readonly',FG)],
                  selectbackground=[('readonly',PANEL)],selectforeground=[('readonly',FG)])
        top=tk.Frame(self.root,bg=BG);top.pack(fill='x',padx=18,pady=12)
        tk.Label(top,text='SOVERIS',font=('Segoe UI',23,'bold'),fg=TEAL,bg=BG).pack(side='left')
        tk.Label(top,text='  NEURAL COLONY  /  SKYRUN',font=('Segoe UI',11),fg=MUTED,bg=BG).pack(side='left')
        self.status=tk.Label(top,text='Loading joint motor and sensor model…',fg=MUTED,bg=BG);self.status.pack(side='right')
        bar=tk.Frame(self.root,bg=BG);bar.pack(fill='x',padx=18)
        self.state_buttons={}
        def state_button(parent,key,label,command):
            widget=tk.Button(parent,text=label,command=command,bg=PANEL,fg=MUTED,activebackground='#285261',
                             activeforeground=FG,relief='ridge',bd=1,padx=10,pady=7,font=('Segoe UI',9,'bold'),state='disabled')
            widget.pack(side='left',padx=3);self.state_buttons.setdefault(key,[]).append(widget)
            return widget
        def button(label,command):
            widget=ttk.Button(bar,text=label,command=command);widget.pack(side='left',padx=3);return widget
        state_button(bar,'pause','Симулация: …',lambda:self.send('pause'))
        state_button(bar,'train','Обучение: …',lambda:self.send('train'))
        state_button(bar,'adapt','Адаптация: …',lambda:self.send('adapt'))
        state_button(bar,'reflex','Рефлекси: …',lambda:self.send('reflex'))
        state_button(bar,'stop','Стоп',lambda:self.send('stop'));button('Изход',self.close)
        state_button(bar,'slow','0.25×',lambda:self.send('speed',.25));state_button(bar,'normal','1×',lambda:self.send('speed',1))
        state_button(bar,'rays','Лъчи: СКРИТИ',lambda:setattr(self,'show_sensors',not self.show_sensors))
        state_button(bar,'navigation','Навигация: …',lambda:self.send('navigation'))
        bar=tk.Frame(self.root,bg=BG);bar.pack(fill='x',padx=18,pady=(5,0))
        self.variant=tk.StringVar(value=variant)
        ttk.Combobox(bar,textvariable=self.variant,values=['full','colony','peripheral','partial','sensor_loss','changed_body'],width=15,state='readonly').pack(side='left',padx=6)
        self.apply_variant=button('Приложи режим',lambda:self.send('reset',self.variant.get()))
        self.world=tk.StringVar(value=world_profile)
        ttk.Combobox(bar,textvariable=self.world,values=['nursery','practice','routes','wild'],width=9,state='readonly').pack(side='left',padx=3)
        self.apply_world=button('Приложи свят',lambda:self.send('world',self.world.get()))
        button('Запази',self.save);button('Зареди',self.restore)
        self.applied=tk.Label(bar,text='Получаване на текущите настройки…',bg=BG,fg=MUTED,font=('Segoe UI',9));self.applied.pack(side='left',padx=12)
        bar=tk.Frame(self.root,bg=BG);bar.pack(fill='x',padx=18,pady=(5,0))
        state_button(bar,'biology','Биоучене: …',lambda:self.send('biology'))
        tk.Label(bar,text='Влияние:',bg=BG,fg=MUTED).pack(side='left',padx=5)
        self.bio_weight=tk.StringVar(value='0.5')
        ttk.Combobox(bar,textvariable=self.bio_weight,values=['0.25','0.5','1.0','2.0'],width=5,state='readonly').pack(side='left')
        self.bio_apply=button('Приложи влияние',lambda:self.send('biology_weight',float(self.bio_weight.get())))
        button('Учи оттук',lambda:self.send('learn_here'));button('Данни',self.biological_data)
        self.bio_status=tk.Label(bar,text='Биологични записи: …',bg=BG,fg=MUTED);self.bio_status.pack(side='left',padx=10)
        body=tk.PanedWindow(self.root,orient='horizontal',bg=BG,sashwidth=8);body.pack(fill='both',expand=True,padx=18,pady=12)
        left=tk.Frame(body,bg=PANEL);right=tk.Frame(body,bg=PANEL);body.add(left,minsize=700);body.add(right,minsize=470)
        self.left=left
        self.physical=tk.Label(left,bg=PANEL);self.physical.pack(fill='both',expand=True)
        self.physical.bind('<MouseWheel>',lambda e:self.zoom_by(e.delta));self.physical.bind('<Button-1>',lambda e:setattr(self,'yaw',self.yaw+20))
        self.summary=tk.Label(left,text='',bg=PANEL,fg=FG,justify='left',font=('Consolas',10));self.summary.pack(anchor='w',padx=14,pady=8)
        self.stereo=tk.Label(left,bg=PANEL);self.stereo.pack(anchor='w',padx=14)
        self.legs=tk.Canvas(left,height=130,bg=PANEL,highlightthickness=0);self.legs.pack(fill='x',padx=12,pady=8)
        tk.Label(right,text='DISTRIBUTED SIGNAL ACTIVITY',font=('Segoe UI',12,'bold'),bg=PANEL,fg=TEAL).pack(anchor='w',padx=12,pady=10)
        self.graph=tk.Canvas(right,bg=PANEL,height=300,highlightthickness=0);self.graph.pack(fill='x');self.graph.bind('<Button-1>',self.select_node)
        controls=tk.Frame(right,bg=PANEL);controls.pack(fill='x',padx=8)
        self.selected=tk.StringVar(value='coordination');self.selector=ttk.Combobox(controls,textvariable=self.selected,state='readonly',width=22);self.selector.pack(side='left')
        self.selector.bind('<<ComboboxSelected>>',lambda e:self.send('select',self.selected.get()))
        state_button(controls,'agent','Агент: …',lambda:self.send('enable',self.selected.get()))
        tools=tk.Frame(right,bg=PANEL);tools.pack(fill='x',padx=8,pady=8)
        for label,callback in [('Cut link',self.cut),('Test input',self.test_input),('Export',self.export),('Import / replace',self.import_agent),('Trace',self.trace)]:
            ttk.Button(tools,text=label,command=callback).pack(side='left',padx=2)
        more=tk.Frame(right,bg=PANEL);more.pack(fill='x',padx=8)
        for label,callback in [('Save state',self.save),('Restore',self.restore),('Inject signal',self.inject)]:
            ttk.Button(more,text=label,command=callback).pack(side='left',padx=2)
        self.detail_tabs=ttk.Notebook(right);self.detail_tabs.pack(fill='both',expand=True,padx=10,pady=10)
        neural_tab=tk.Frame(self.detail_tabs,bg=PANEL);bio_tab=tk.Frame(self.detail_tabs,bg=PANEL)
        self.detail_tabs.add(neural_tab,text='Неврони / взаимодействия');self.detail_tabs.add(bio_tab,text='Бионаблюдение')
        self.map_tab=tk.Frame(self.detail_tabs,bg=PANEL);self.detail_tabs.add(self.map_tab,text='Карта / маршрут')
        self.map_image=tk.Label(self.map_tab,bg=PANEL);self.map_image.pack(fill='both',expand=True)
        self.bio_tab=bio_tab;self.bio_images=tk.Label(bio_tab,bg=PANEL);self.bio_images.pack(fill='x')
        self.bio_info=tk.Label(bio_tab,bg=PANEL,fg=FG,justify='left',wraplength=460,font=('Segoe UI',10));self.bio_info.pack(anchor='w',padx=10,pady=8)
        self.inspector=tk.Text(neural_tab,bg='#0d1724',fg=FG,insertbackground=FG,font=('Consolas',9),wrap='none',height=25)
        self.inspector.pack(fill='both',expand=True,padx=10,pady=10)
        self.worker=Worker(seed,level,variant,train,training_dir,world_profile,restore_path);self.worker.start();self.node_positions={}
        self.root.protocol('WM_DELETE_WINDOW',self.close);self.root.after(100,self.poll)

    def send(self,name,value=None):
        try:self.worker.send(name,value)
        except queue.Full:messagebox.showerror('Busy','Control queue is full; wait for the current operation.')
    def zoom_by(self,delta):self.zoom=float(np.clip(self.zoom*(1.1 if delta>0 else .9),.5,2.5))
    def biological_data(self):
        from biological.sources import DATA
        info={}
        for name in ('manifest.json','catalogue.json','motions/index.json','live_library/index.json'):
            path=DATA/name
            if path.exists():info[name]=json.loads(path.read_text(encoding='utf-8'))
        if self.frame:info['активно обучение']=self.frame.get('training',{})
        self.show_text('Биологични данни · основна симулация',info)
    def save(self):
        path=filedialog.askdirectory(title='Save session in folder',initialdir=str(ROOT/'soveris_results'))
        if path:self.send('save',path)
    def restore(self):
        path=filedialog.askdirectory(title='Restore SOVERIS session folder',initialdir=str(ROOT/'soveris_results'))
        if path:self.send('restore',path)
    def export(self):
        path=filedialog.asksaveasfilename(defaultextension='.json',initialfile=self.selected.get()+'.json')
        if path:self.send('export',path)
    def import_agent(self):
        path=filedialog.askopenfilename(filetypes=[('Neural module','*.json')])
        if path:self.send('import',path)
    def test_input(self):
        if not self.frame:return
        values=simpledialog.askstring('Independent neural test','JSON numeric input vector:',initialvalue=json.dumps(self.frame['inspect']['input']))
        if values:
            try:self.send('test',json.loads(values))
            except ValueError as e:messagebox.showerror('Input',str(e))
    def cut(self):
        source=simpledialog.askstring('Toggle communication link','Source agent name (destination is selected agent):')
        if source:self.send('cut',[source,self.selected.get()])
    def inject(self):
        value=simpledialog.askstring('Inject a live numerical signal','JSON [source_name, [numeric values]] (live sensors replace their own next sample):',initialvalue='["test", [0.5, 0.2]]')
        if value:
            try:self.send('signal',json.loads(value))
            except ValueError as e:messagebox.showerror('Input',str(e))
    def trace(self):
        if self.frame:self.show_text('Actual signal trace (parent IDs refer to bounded history)',self.frame['trace'])
    def show_text(self,title,value):
        win=tk.Toplevel(self.root);win.title(title);win.geometry('880x600')
        text=tk.Text(win,bg=BG,fg=FG,wrap='none');text.pack(fill='both',expand=True);text.insert('1.0',json.dumps(value,ensure_ascii=False,indent=2))
    def select_node(self,event):
        if not self.node_positions:return
        name=min(self.node_positions,key=lambda n:(event.x-self.node_positions[n][0])**2+(event.y-self.node_positions[n][1])**2)
        self.selected.set(name);self.send('select',name)
    def draw_graph(self,f):
        canvas=self.graph;canvas.delete('all');width=max(470,canvas.winfo_width());names=list(f['agents']);self.node_positions={}
        bio_visible=self.detail_tabs.select() in (str(self.bio_tab),str(self.map_tab))
        row_height=43 if bio_visible else 58
        canvas.configure(height=math.ceil(len(names)/9)*row_height+15)
        for i,name in enumerate(names):
            col=i%9;row=i//9;self.node_positions[name]=(30+col*(width-60)/8,22+row*row_height)
        active={t['source'] for t in f['trace'][-35:]}
        for src,dst in set(tuple(e) for e in f['edges']):
            a=self.node_positions[src];b=self.node_positions[dst]
            canvas.create_line(*a,*b,fill='#285261' if src in active else '#1a3043',arrow='last',width=1)
        for name,(x,y) in self.node_positions.items():
            a=f['agents'][name];mag=min(1.,max(map(abs,a['output']),default=0))
            color=TEAL if a['enabled'] and name in active else MUTED if a['enabled'] else '#3a4351'
            radius=5+mag*6
            canvas.create_oval(x-radius,y-radius,x+radius,y+radius,fill=color,outline=ORANGE if name==self.selected.get() else color,width=2)
            canvas.create_text(x,y+17,text=name[:12],fill=FG,font=('Consolas',7))
    def poll(self):
        try:
            f=self.worker.frames.get_nowait()
            if 'error' in f:messagebox.showerror('SOVERIS',f['error'])
            elif 'notice' in f:messagebox.showinfo('Neural test',f['notice'])
            else:
                self.frame=f;self.render(f)
        except queue.Empty:pass
        self.root.after(100,self.poll)
    def render(self,f):
        m=f['metrics'];c=m['colony']
        if not getattr(self,'controls_initialized',False):
            self.bio_weight.set(f"{f.get('biology_weight',.5):g}");self.controls_initialized=True
        def state(key,label,on=False,pending=False):
            for widget in self.state_buttons[key]:
                widget.configure(text=label,state='normal',bg='#19463d' if on else '#48391e' if pending else PANEL,
                                 fg=TEAL if on else ORANGE if pending else MUTED,relief='sunken' if on else 'ridge')
        stopped=m['stop_reason']=='human stop'
        state('pause','Симулация: '+('СТОП' if stopped else 'ПАУЗА' if f['paused'] else 'ВЪРВИ'),not f['paused'],f['paused'])
        wanted=f['training_desired'];running=f['training_running']
        training_state=f.get('training',{}).get('state')
        learning=wanted and running and training_state=='running'
        state('train','Обучение: '+('ВЪРВИ' if learning else 'СТАРТИРА' if wanted else 'СПИРА…' if running else 'ИЗКЛ.'),learning,wanted!=learning or (running and not wanted))
        state('adapt','Адаптация: '+('ВКЛ.' if f['adaptation'] else 'ИЗКЛ.'),f['adaptation'])
        state('reflex','Рефлекси: '+('ВКЛ.' if f['reflexes'] else 'ИЗКЛ.'),f['reflexes'])
        state('biology','Биоучене: '+('ВКЛ.' if f.get('biological') else 'ИЗКЛ.'),f.get('biological',False))
        nav=f['metrics'].get('navigation',{})
        state('navigation','Навигация: '+('АГЕНТ' if nav.get('enabled') else 'ЛОКАЛНА'),nav.get('enabled',False))
        weight=f.get('biology_weight',.5)
        self.bio_apply.configure(text='Приложи влияние *' if abs(float(self.bio_weight.get())-weight)>1e-8 else f'Прието: {weight:g}')
        train=f.get('training',{});similarity=train.get('biology_similarity')
        self.bio_status.configure(text=f"Общо обучение · влияние {weight:g} · сходство {similarity:.3f}" if similarity is not None else f'Общо обучение · влияние {weight:g}',fg=TEAL if f.get('biological') else MUTED)
        state('stop','СПРЯНО' if stopped else 'Стоп',pending=stopped)
        state('slow','0.25×'+(' ✓' if f['speed']==.25 else ''),f['speed']==.25)
        state('normal','1×'+(' ✓' if f['speed']==1 else ''),f['speed']==1)
        state('rays','Лъчи: '+('ВИДИМИ' if self.show_sensors else 'СКРИТИ'),self.show_sensors)
        agent=f['agents'].get(self.selected.get())
        state('agent','Агент: '+('ВКЛ.' if agent and agent['enabled'] else 'ИЗКЛ.'),bool(agent and agent['enabled']))
        self.applied.configure(text=f"Активно: {m['variant']} · {m['world_profile']} · colony motor · {f['speed']:g}×",fg=TEAL)
        self.apply_variant.configure(text='Приложи режим *' if self.variant.get()!=m['variant'] else 'Режимът е приложен')
        self.apply_world.configure(text='Приложи свят *' if self.world.get()!=m['world_profile'] else 'Светът е приложен')
        self.status.configure(text=f"{'PAUSED' if f['paused'] else 'RUNNING'}  ·  {m['variant']}  ·  {m['steps']} ticks  ·  {c['agents']} agents")
        height=max(240,min(460,self.left.winfo_height()-self.summary.winfo_reqheight()-140-130-48))
        picture=physical_image(f,width=max(700,self.physical.winfo_width()),height=height,yaw=self.yaw,zoom=self.zoom,show_sensors=self.show_sensors)
        photo=ImageTk.PhotoImage(picture);self.physical.configure(image=photo);self.physical.image=photo
        training=f.get('training',{});mode='JOINT LEARNING' if m.get('joint_training') else 'reference'
        self.summary.configure(text=f"Intent [forward / strafe / yaw]  {np.round(f['intent'][:3],3)}\n"
            f"World: {m.get('world_profile','wild')}  |  Lidar {m.get('lidar_rays',0)} rays / {m.get('lidar_hits',0)} hits  |  {mode}\n"
            f"Continuous learning | Round {training.get('iteration',0)} | Accepted {training.get('accepted_updates',0)} | Colony actuator\n"
            f"Training {training.get('state','idle')}: {training.get('stage','')}  |  {training.get('trainable_parameters',0):,} trainable coefficients\n"
            f"Route agent: {nav.get('route_choice','—')} | Movement: {nav.get('decision',{}).get('choice','local')} | Map: {nav.get('mapped_cells',0)} cells\n"
            f"Goals {m['goals']}  Falls {m['falls']}  Progress {m['progress_m']:.3f} m | Goal {m['goal_distance_m']:.2f} / {m['goal_radius_m']:.2f} m\n"
            f"Upright ref: {'YES' if m['posture']['upright'] else 'NO'} | Tilt {m['posture']['tilt_deg']:.1f} deg | Height {m['posture']['height_m']:.2f} m\n"
            f"Resets {f.get('resets',0)}: {m['stop_reason'] or f.get('reset_reason','') or 'Wheel: zoom · Click scene: orbit'}")
        p=ImageTk.PhotoImage(sensor_image(f));self.stereo.configure(image=p);self.stereo.image=p
        self.legs.delete('all')
        for i,values in enumerate(f['peripheral']):
            x=15+i*110;self.legs.create_text(x,12,text=f'LEG {i+1}',fill=TEAL,anchor='w',font=('Segoe UI',9,'bold'))
            for j,(label,index) in enumerate([('support',1),('slip',3),('margin',4),('reflex',8)]):
                y=32+j*23;self.legs.create_text(x,y,text=label,fill=MUTED,anchor='w',font=('Consolas',8))
                self.legs.create_rectangle(x+52,y-5,x+52+40*min(1,abs(values[index])),y+5,fill=ORANGE if index==3 else TEAL,width=0)
        self.selector['values']=list(f['agents']);self.draw_graph(f)
        # Keep scroll position while refreshing actual activations, weights and state.
        info=f['inspect'];position=self.inspector.yview()[0];self.inspector.delete('1.0','end')
        ordered={k:info[k] for k in ('input','output','state','mean_us','allocated_numeric_bytes','calls','enabled','activations','module','history')}
        self.inspector.insert('1.0',json.dumps(ordered,ensure_ascii=False,indent=2));self.inspector.yview_moveto(position)
        if self.detail_tabs.select()==str(self.bio_tab):self.render_biology(f)
        if self.detail_tabs.select()==str(self.map_tab):
            from .route_map import map_image
            picture=map_image(f['route_map'],f['center'],f['goal'],max(470,self.map_tab.winfo_width()-4),max(160,self.map_tab.winfo_height()-4))
            photo=ImageTk.PhotoImage(picture);self.map_image.configure(image=photo);self.map_image.image=photo

    def render_biology(self,f):
        try:
            from biological.live import references
            from biological.viewer import skeleton_image
            import hexapod as h
            bank=references('train');ref=bank[(f['metrics']['steps']//64)%len(bank)]
            i=f['metrics']['steps']%len(ref['toes']);roots=np.c_[h.HIP,np.zeros(6)]
            # Preview of available observations, not a commanded gait or phase lock.
            target=np.stack((roots,roots+ref['toes'][i]),axis=1)
            width=max(470,self.bio_images.winfo_width());half=width//2
            picture=Image.new('RGB',(width,125))
            picture.paste(skeleton_image(ref['source'][i],half,125,'Observed 3D estimate'),(0,0))
            picture.paste(skeleton_image(target,half,125,'Adapted toe trajectories'),(half,0))
            photo=ImageTk.PhotoImage(picture);self.bio_images.configure(image=photo);self.bio_images.image=photo
            training=f.get('training',{});effective=training.get('biology_weight_effective',f['biology_weight'])
            self.bio_info.configure(text=f"Запис: {ref['id']} · {len(bank)} обучителни участъка\n"
                f"Ефективно влияние: {effective:.3f} · прозорци: {training.get('biology_windows',0)}\n"
                "Невронният агент на колонията управлява ставите; изпълнението е вляво.\n"
                "3D оценки на ходене на мухи; оригинално видео липсва.")
        except Exception as exc:self.bio_info.configure(text=str(exc))
    def close(self):
        self.worker.trainer.stop();self.worker.shutdown.set();self.root.destroy()
    def run(self):self.root.mainloop();self.worker.join(timeout=15)


def main(**kwargs):Observatory(**kwargs).run()
