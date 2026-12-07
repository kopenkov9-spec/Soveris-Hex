"""Motion Studio: a single-window training and live simulation dashboard."""
from pathlib import Path
import csv, math, os, queue, subprocess, sys, threading, time, uuid, tkinter as tk
from tkinter import ttk, messagebox
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from PIL import Image, ImageTk
import hexapod as h
if h.BACKEND=='mujoco': import mujoco

BG='#101820'; PANEL='#17232e'; BORDER='#293b48'; FG='#e2edf1'; MUTED='#8ca5b5'; ACCENT='#38dbc1'; GOLD='#f4b768'

class TrainingProcess:
    """Own exactly one training process and its cooperative shutdown signal."""
    STOP_GRACE_SECONDS=8
    def __init__(self):
        self.proc=None; self.stop_path=None; self.messages=queue.Queue(); self.reader=None; self.guard=None
        self.stop_deadline=None; self.forced_stop=False
    def start(self, name, mode, level, rounds, workers, population=16, seconds=12, curriculum=False, motors=None, device='cuda',actions=4,warm_start=None,payload='смесено'):
        if self.proc is not None: raise RuntimeError('Training process still owned by studio')
        out=h.RUN/name; out.mkdir(parents=True,exist_ok=True)
        self.stop_path=out/f'.studio-stop-{uuid.uuid4().hex}'
        command=[sys.executable,'-u',str(h.ROOT/'hexapod.py'),'train','--name',name,'--mode',mode,'--level',str(level),'--rounds',str(rounds),'--workers',str(workers),'--population',str(population),'--stop-file',str(self.stop_path)]
        command+=(['--actions',str(actions)] if mode=='navigation' else ['--seconds',str(seconds)])
        command+=['--device',device]
        if curriculum: command+=['--curriculum','--stage','75']
        latest=out/'latest.npz'
        if latest.exists(): command+=['--resume',str(latest)]
        elif mode=='navigation' and warm_start:command+=['--warm-start',str(warm_start)]
        elif mode=='residual': command+=['--resume',str(h.STARTER)] if h.STARTER.exists() else []
        elif mode=='recovery' and h.RECOVERY_STARTER.exists(): command+=['--resume',str(h.RECOVERY_STARTER)]
        if motors:command+=['--motors',motors.json()]
        if mode in ('recovery','adventure'): command+=['--sigma','.08','--lr','.13']
        env=os.environ.copy(); env['OPENBLAS_NUM_THREADS']='1'; env['OMP_NUM_THREADS']='1'; env['PYTHONUNBUFFERED']='1'; env['PYTHONIOENCODING']='utf-8'; env['SKYRUN_PAYLOAD']=payload
        if os.name=='nt' and sys.executable!=sys._base_executable:
            # Own the interpreter itself. A venv redirector can spawn a child
            # before Windows has assigned the redirector to our Job Object.
            env['__PYVENV_LAUNCHER__']=sys.executable
            command[0]=sys._base_executable
        self.stop_deadline=None; self.forced_stop=False
        self.proc=subprocess.Popen(command,cwd=h.ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        from process_guard import ProcessGuard
        try:self.guard=ProcessGuard(self.proc)
        except OSError as exc:
            self.proc.kill(); self.proc.wait(); self.proc.stdout.close(); self.proc=None
            raise RuntimeError(f'Cannot protect training process tree: {exc}') from exc
        proc=self.proc
        def read():
            with proc.stdout:
                for line in proc.stdout: self.messages.put(line.rstrip())
        self.reader=threading.Thread(target=read,daemon=True); self.reader.start()
    def stop(self):
        if self.proc is not None and self.proc.poll() is None and self.stop_deadline is None:
            self.stop_deadline=time.monotonic()+self.STOP_GRACE_SECONDS
            try:self.stop_path.touch(exist_ok=True)
            except OSError as exc:self.messages.put(f'Грешка при сигнала за спиране: {exc}')
    def poll(self):
        if self.proc is None: return None
        rc=self.proc.poll()
        if rc is None and self.stop_deadline is not None and time.monotonic()>=self.stop_deadline:
            self.forced_stop=True
            if self.guard:self.guard.close(); self.guard=None
            if self.proc.poll() is None:self.proc.kill()
            rc=self.proc.poll()
        if rc is not None:
            if self.reader: self.reader.join(timeout=.2)
            if self.guard:self.guard.close(); self.guard=None
            try:self.stop_path.unlink(missing_ok=True)
            except OSError as exc:self.messages.put(f'Грешка при почистване на сигнала: {exc}')
            self.proc=None; self.stop_path=None; self.reader=None; self.stop_deadline=None
        return rc

class Studio:
    def __init__(self,root,model_override=None,mode='residual',level=3,seed=3001,seconds=None):
        self.root=root; root.title('SKYRUN MOTION STUDIO • HEXAPOD'); root.geometry('1220x820'); root.minsize(960,730); root.configure(bg=BG)
        root.protocol('WM_DELETE_WINDOW',self.request_exit)
        self.trainer=TrainingProcess(); self.closing=False; self.stopping=False; self.world=None; self.renderer=None; self.photo=None; self.checkpoint=None; self.render_failed=False; self.last_tick=time.perf_counter(); self.acc=0.; self.history=[]; self.last_history=0.; self.display_round=0; self.episode=0; self.view_paused=False
        if seconds is None:seconds=20 if mode in ('adventure','navigation') else 8 if mode=='recovery' else 12
        self.model_override=model_override; self.mode=tk.StringVar(value=mode); self.level=tk.IntVar(value=level); self.seed=tk.IntVar(value=seed); self.rounds=tk.IntVar(value=100); self.workers=tk.IntVar(value=min(4,max(1,(os.cpu_count() or 4)//2-1))); self.seconds=tk.DoubleVar(value=seconds); self.curriculum=tk.BooleanVar(value=False); self.payload=tk.StringVar(value='смесено'); self.speed=tk.DoubleVar(value=1.0); self.follow=tk.BooleanVar(value=True); self.camera=None; self.last_render=time.perf_counter(); self.trail=[]; self.hold_until=0.
        self.status=tk.StringVar(value='ГОТОВ'); self.scene_info=tk.StringVar(value=''); self.generation=tk.StringVar(value='–'); self.distance=tk.StringVar(value='–'); self.reward=tk.StringVar(value='–'); self.validation=tk.StringVar(value='–'); self.live=tk.StringVar(value=''); self.progress=tk.StringVar(value='Няма активна тренировка'); self.range_start=0; self.range_end=0
        self.validation_label=tk.StringVar(value='ВАЛ. НАГРАДА')
        self.actions=tk.IntVar(value=4)
        self.stereo_window=None
        self.generation_label=tk.StringVar(value='ПОКОЛЕНИЕ')
        self.saved_generation=tk.StringVar()
        self.active_round=None; self.candidates_per_round=0
        self.live_policy=None
        self.chart_title=tk.StringVar()
        from actuators import MotorConfig
        self.device=tk.StringVar(value='cuda'); self.workers.set(min(2,os.cpu_count() or 1))
        self.motors=MotorConfig(); self.quality=tk.StringVar(value='3D'); self.fps=tk.IntVar(value=15); self.next_frame=time.perf_counter()
        saved=h.RUN/'studio_discovery'/'latest.npz'
        if not saved.exists():saved=h.RUN/'studio_balance'/'latest.npz'
        if not saved.exists():saved=h.RUN/'studio_freelegs'/'latest.npz'
        if not saved.exists():saved=h.RUN/'studio_navigation'/'latest.npz'
        if saved.exists():
            with np.load(saved,allow_pickle=False) as checkpoint:self.motors=MotorConfig.parse(str(checkpoint.get('motor_config',self.motors.json())))
        if mode=='navigation':
            config=h.RUN/self.run_name()/'session_config.json'
            if config.exists():
                import json
                with config.open(encoding='utf8') as stream:settings=json.load(stream)
                self.workers.set(int(settings['workers'])); self.actions.set(int(settings['actions']))
                self.device.set(settings['device']); self.payload.set(settings.get('payload_mode','смесено'))
                self.motors=MotorConfig.parse(settings['motor_config'])
                partial=config.with_name('in_progress.npz')
                if partial.exists():
                    with np.load(partial,allow_pickle=False) as saved:
                        state=json.loads(str(saved['partial_round']))
                        if config.with_name('latest.npz').stat().st_mtime_ns==state['parent']:
                            self.level.set(int(state['contract'][2]))
                            self.curriculum.set(bool(state['contract'][3]))
        self.build(); self.reset_scene(); self.refresh_history(); self.tick()

    def label(self,parent,text=None,var=None,size=10,color=FG,bg=PANEL,bold=False):
        return tk.Label(parent,text=text,textvariable=var,font=('Segoe UI',size,'bold' if bold else 'normal'),fg=color,bg=bg,anchor='w')

    def button(self,parent,text,command,primary=False,danger=False):
        return tk.Button(parent,text=text,command=command,bg=ACCENT if primary else ('#9b3c4b' if danger else '#243743'),fg=BG if primary else FG,activebackground='#68decf' if primary else '#38545d',activeforeground=BG if primary else FG,disabledforeground='#73848d',bd=0,padx=12,pady=10,font=('Segoe UI',10,'bold'),cursor='hand2')

    def build(self):
        style=ttk.Style(self.root); style.theme_use('clam'); style.configure('Studio.TCombobox',fieldbackground='#243743',background='#243743',foreground=FG,arrowcolor=ACCENT); style.map('Studio.TCombobox',fieldbackground=[('readonly','#243743')],foreground=[('readonly',FG)]); style.configure('Studio.Horizontal.TProgressbar',background=ACCENT,troughcolor=BORDER,bordercolor=BORDER,lightcolor=ACCENT,darkcolor=ACCENT)
        top=tk.Frame(self.root,bg=BG); top.pack(fill='x',padx=20,pady=(15,10))
        self.label(top,'SKYRUN  /  MOTION STUDIO',size=19,color=ACCENT,bg=BG,bold=True).pack(side='left')
        self.label(top,var=self.status,size=12,color=GOLD,bg=BG,bold=True).pack(side='right')
        shell=tk.Frame(self.root,bg=BG); shell.pack(fill='both',expand=True,padx=20,pady=(0,14)); shell.columnconfigure(0,weight=1); shell.columnconfigure(1,minsize=320); shell.rowconfigure(0,weight=1)
        left=tk.Frame(shell,bg=PANEL); left.grid(row=0,column=0,sticky='nsew',padx=(0,10)); right=tk.Frame(shell,bg=PANEL); right.grid(row=0,column=1,sticky='nsew')
        self.label(left,'01  /  ФИЗИЧЕСКА СИМУЛАЦИЯ',size=11,color=ACCENT,bold=True).pack(fill='x',padx=12,pady=(12,3))
        scene_header=tk.Frame(left,bg=PANEL); scene_header.pack(fill='x',padx=12)
        self.tilt_status=tk.StringVar()
        self.label(scene_header,var=self.tilt_status,size=9,color=FG).pack(side='right')
        self.label(scene_header,var=self.scene_info,size=9,color=MUTED).pack(side='left')
        self.canvas=tk.Canvas(left,bg='#0a1117',highlightthickness=0,width=680,height=410); self.canvas.pack(fill='both',expand=True,padx=12,pady=8)
        controls=tk.Frame(left,bg=PANEL); controls.pack(fill='x',padx=12,pady=(0,6))
        self.button(controls,'↻ Нов терен',self.new_terrain).pack(side='left',padx=(0,5))
        if h.BACKEND=='bullet':
            turn=tk.Menubutton(controls,text='↻ Претъркулване ▾',bg='#243743',fg=FG,bd=0,padx=9,pady=10)
            self.roll_menu=tk.Menu(turn,tearoff=False)
            self.roll_menu.add_command(label='Наляво',command=lambda:self.teach('left'))
            self.roll_menu.add_command(label='Надясно',command=lambda:self.teach('right'))
            self.roll_menu.add_separator()
            self.roll_menu.add_command(label='Тест · преобърни на място',command=self.flip_robot)
            turn.configure(menu=self.roll_menu); turn.pack(side='left',padx=(0,5))
        if h.BACKEND=='bullet':self.button(controls,'↑ Скок',self.jump_robot).pack(side='left',padx=(0,5))
        self.preview_button=self.button(controls,'Ⅱ Пауза кадър',self.toggle_view); self.preview_button.pack(side='left',padx=5)
        self.label(controls,'Скорост ×',color=MUTED).pack(side='left',padx=(12,0))
        tk.Scale(controls,from_=.25,to=2,resolution=.25,orient='horizontal',variable=self.speed,bg=PANEL,fg=FG,highlightthickness=0,troughcolor=BORDER,length=100,showvalue=True).pack(side='left')
        if h.BACKEND=='bullet':
            camera_controls=tk.Frame(left,bg=PANEL); camera_controls.pack(fill='x',padx=12,pady=(0,4))
            tk.Checkbutton(camera_controls,text='Плавно следване',variable=self.follow,bg=PANEL,fg=FG,activebackground=PANEL,activeforeground=ACCENT,selectcolor='#243743',highlightthickness=0).pack(side='left')
            tk.Button(camera_controls,text='Към робота',command=self.center_camera,bg='#243743',fg=FG,bd=0,padx=8,pady=3).pack(side='left',padx=5)
            tk.Button(camera_controls,text='Цел XYZ',command=self.goal_settings,bg='#243743',fg=FG,bd=0,padx=8,pady=3).pack(side='left',padx=5)
            tk.Button(camera_controls,text='Стереокамери',command=self.show_stereo,bg='#243743',fg=FG,bd=0,padx=8,pady=3).pack(side='left',padx=5)
            self.label(camera_controls,'Десен бутон: местене • колелце: мащаб',size=9,color=MUTED).pack(side='left',padx=8)
        live_label=self.label(left,var=self.live,size=10,color=FG)
        live_label.configure(justify='left')
        live_label.pack(fill='x',padx=12,pady=(0,9))
        self.label(left,var=self.chart_title,size=10,color=ACCENT,bold=True).pack(fill='x',padx=12,pady=(5,2))
        self.chart=tk.Canvas(left,bg='#101a23',height=104,highlightthickness=0); self.chart.pack(fill='x',padx=12,pady=(0,12)); self.chart.bind('<Configure>',lambda e:self.draw_chart())
        training_header=tk.Frame(right,bg=PANEL); training_header.pack(fill='x',padx=14,pady=(13,10))
        self.label(training_header,'03  /  УЧЕБЕН ЦЕНТЪР',size=11,color=ACCENT,bold=True).pack(side='left')
        self.label(training_header,var=self.saved_generation,size=9,color=MUTED).pack(side='right')
        metrics=tk.Frame(right,bg=PANEL); metrics.pack(fill='x',padx=14)
        for i,(name,title_var,var) in enumerate([(None,self.generation_label,self.generation),('ДИСТАНЦИЯ / УСПЕХ',None,self.distance),('НАГРАДА',None,self.reward),(None,self.validation_label,self.validation)]):
            card=tk.Frame(metrics,bg='#111c25',padx=8,pady=7); card.grid(row=i//2,column=i%2,sticky='nsew',padx=3,pady=3); metrics.columnconfigure(i%2,weight=1)
            self.label(card,name,var=title_var,size=8,color=MUTED,bg='#111c25').pack(fill='x'); self.label(card,var=var,size=19,color=FG,bg='#111c25',bold=True).pack(fill='x')
        settings=tk.Frame(right,bg=PANEL); settings.pack(fill='x',padx=14,pady=(11,4)); settings.columnconfigure(1,weight=1)
        self.settings=[]
        for row,(name,var,values) in enumerate([('Режим',self.mode,('navigation','adventure','residual','scratch','recovery') if h.BACKEND=='bullet' else ('residual','scratch')),('Терен 0–4',self.level,tuple(range(5))),('Поколения',self.rounds,(25,50,100,200,400,1000)),('CPU процеси',self.workers,tuple(range(1,min(16,os.cpu_count() or 4)+1))),('Секунди / опит',self.seconds,(8,12,20,30,45,60)) ]):
            label=self.label(settings,name,color=MUTED)
            label.grid(row=row,column=0,sticky='w',pady=4,padx=(0,8))
            combo=ttk.Combobox(settings,textvariable=var,values=values,state='readonly',style='Studio.TCombobox',width=14); combo.grid(row=row,column=1,sticky='ew',pady=4); self.settings.append(combo)
            if var is self.seconds:self.horizon_label,self.horizon=label,combo
            if row in (0,1): combo.bind('<<ComboboxSelected>>',lambda e:self.change_scene())
        self.curriculum_box=tk.Checkbutton(right,text='Постепенно повишаване на терена',variable=self.curriculum,anchor='w',bg=PANEL,fg=FG,activebackground=PANEL,activeforeground=ACCENT,selectcolor='#243743',highlightthickness=0); self.curriculum_box.pack(fill='x',padx=14)
        self.label(settings,'Обучение',color=MUTED).grid(row=5,column=0,sticky='w',pady=4)
        device_box=ttk.Combobox(settings,textvariable=self.device,values=('cuda','cpu'),state='readonly',style='Studio.TCombobox',width=14)
        device_box.grid(row=5,column=1,sticky='ew',pady=4); self.settings.append(device_box)
        self.label(settings,'Товар (кг)',color=MUTED).grid(row=6,column=0,sticky='w',pady=4)
        self.payload_box=ttk.Combobox(settings,textvariable=self.payload,values=('смесено','0','0.4','0.8'),
                                      state='readonly',style='Studio.TCombobox',width=14)
        self.payload_box.grid(row=6,column=1,sticky='ew',pady=4); self.settings.append(self.payload_box)
        self.payload_box.bind('<<ComboboxSelected>>',lambda e:self.change_scene())
        extra=tk.Frame(right,bg=PANEL); extra.pack(fill='x',padx=14)
        self.motor_button=tk.Button(extra,text='Мотори / мощност',command=self.motor_settings,bg='#243743',fg=FG,bd=0); self.motor_button.pack(side='left')
        quality=ttk.Combobox(extra,textvariable=self.quality,values=('3D','3D low','Software'),width=10,state='readonly'); quality.pack(side='right'); quality.bind('<<ComboboxSelected>>',lambda e:self.reset_renderer())
        fps_box=ttk.Combobox(extra,textvariable=self.fps,values=(5,10,15,20,30),width=3,state='readonly')
        fps_box.pack(side='right',padx=3)
        self.label(extra,'FPS',size=9,color=MUTED).pack(side='right')
        fps_box.bind('<<ComboboxSelected>>',lambda e:setattr(self,'next_frame',time.perf_counter()))
        self.start_button=self.button(right,'▶  СТАРТ / ПРОДЪЛЖИ',self.start,primary=True); self.start_button.pack(fill='x',padx=14,pady=(10,5))
        self.stop_button=self.button(right,'Ⅱ  ЗАПАЗИ И СПРИ',self.stop); self.stop_button.pack(fill='x',padx=14,pady=4); self.stop_button.configure(state='disabled')
        self.bar=ttk.Progressbar(right,style='Studio.Horizontal.TProgressbar',maximum=100); self.bar.pack(fill='x',padx=14,pady=(8,3)); self.label(right,var=self.progress,size=9,color=MUTED).pack(fill='x',padx=14)
        self.label(right,'04  /  ДНЕВНИК',size=10,color=ACCENT,bold=True).pack(fill='x',padx=14,pady=(13,4))
        self.log=tk.Text(right,height=5,width=32,bg='#101a23',fg=MUTED,insertbackground=FG,font=('Consolas',9),wrap='word',bd=0,padx=7,pady=6,state='disabled'); self.log.pack(fill='both',expand=True,padx=14,pady=(0,8))
        self.exit_button=self.button(right,'⏻  ИЗХОД • СПРИ ВСИЧКО',self.request_exit,danger=True); self.exit_button.pack(fill='x',padx=14,pady=(0,14))
        self.write(f'{h.PARAMS} параметъра на модел • 18 стави • {h.BACKEND.upper()}')
        self.write('Навигация · Скок и Претъркулване записват успешни ръчни примери.')
        self.write('adventure — безкраен терен, дупки и скокове. Скок — ръчен физически тест.')
        self.write('Визуализация: последният записан модел, на независим терен.')
        self.canvas.bind('<MouseWheel>',lambda e:self.zoom_camera(1 if e.delta>0 else -1)); self.canvas.bind('<Button-4>',lambda e:self.zoom_camera(1)); self.canvas.bind('<Button-5>',lambda e:self.zoom_camera(-1)); self.canvas.bind('<ButtonPress-1>',lambda e:setattr(self,'orbit_last',(e.x,e.y))); self.canvas.bind('<B1-Motion>',self.drag_camera)
        self.canvas.bind('<Shift-MouseWheel>',self.raise_camera)
        self.canvas.bind('<ButtonPress-3>',lambda e:setattr(self,'pan_last',(e.x,e.y))); self.canvas.bind('<B3-Motion>',self.pan_camera)

    def write(self,line):
        self.log.configure(state='normal'); self.log.insert('end',line+'\n'); self.log.see('end'); self.log.configure(state='disabled')

    def run_name(self): return 'studio_discovery' if self.mode.get()=='navigation' else 'studio_'+self.mode.get()

    def motor_settings(self):
        if self.trainer.proc is not None:return
        from actuators import MotorConfig
        from dataclasses import asdict
        dialog=tk.Toplevel(self.root); dialog.title('Виртуални сервомотори • navigation'); dialog.transient(self.root)
        values={}
        labels=('Момент при блокиране, Nm','Скорост без товар, rad/s','Мощност на става, W','Обща мех. мощност, W','Позиционен коефициент','Затихване')
        for row,((name,value),label) in enumerate(zip(asdict(self.motors).items(),labels)):
            tk.Label(dialog,text=label).grid(row=row,column=0,padx=10,pady=5,sticky='w')
            values[name]=tk.StringVar(value=str(value)); ttk.Entry(dialog,textvariable=values[name]).grid(row=row,column=1,padx=10)
        def apply():
            try:self.motors=MotorConfig(**{k:float(v.get()) for k,v in values.items()})
            except ValueError as exc:messagebox.showerror('Невалидни стойности',str(exc),parent=dialog); return
            if getattr(self.world,'navigation',False):self.world.motors=self.motors
            self.write('Моторите са обновени за наблюдението и следващото обучение.'); dialog.destroy()
        ttk.Button(dialog,text='Приложи',command=apply).grid(row=6,columnspan=2,pady=12)

    def reset_renderer(self):
        if self.renderer is not None:self.renderer.close(); self.renderer=None
        self.render_failed=False

    def show_stereo(self):
        if not getattr(self.world,'navigation',False):return
        if self.stereo_window is not None:
            self.stereo_window.lift()
            return
        window=self.stereo_window=tk.Toplevel(self.root)
        window.title('Стереокамери • навигация'); window.configure(bg=PANEL)
        self.stereo_images=[]
        for col,name in enumerate(('Лява камера','Дясна камера')):
            self.label(window,name).grid(row=0,column=col,padx=6,sticky='w')
            view=tk.Label(window,bg=BG)
            view.grid(row=1,column=col,padx=6)
            self.stereo_images.append(view)
        self.stereo_status=tk.StringVar(value='Изчаква се първата двойка кадри')
        self.label(window,var=self.stereo_status).grid(row=2,columnspan=2,padx=6,pady=5,sticky='w')
        self.last_stereo_frame=None
        window.protocol('WM_DELETE_WINDOW',self.close_stereo)
        self.update_stereo()

    def close_stereo(self):
        self.stereo_window.destroy()
        self.stereo_window=None; self.last_stereo_frame=None; self.stereo_images=[]

    def update_stereo(self):
        if not getattr(self.world,'navigation',False):
            self.close_stereo()
            return
        frame=self.world.stereo_frame
        if frame is self.last_stereo_frame:return
        self.last_stereo_frame=frame
        if frame is None:
            for view in self.stereo_images:view.configure(image=''); view.photo=None
            self.stereo_status.set('Изчаква се първата двойка кадри')
            return
        for view,rgb in zip(self.stereo_images,(frame.left,frame.right)):
            image=Image.fromarray(rgb).resize((256,160),Image.Resampling.NEAREST)
            view.photo=ImageTk.PhotoImage(image,master=view); view.configure(image=view.photo)
        if frame.objects:
            obj=frame.objects[0]
            name='Камък' if obj.kind==1 else 'Маркер'
            x,y,z=obj.xyz
            status=f'{name} · {np.linalg.norm(obj.xyz):.2f} m · X {x:+.2f}  Y {y:+.2f}  Z {z:+.2f} m'
            if self.world.rock_risk:
                side='отляво' if self.world.rock_risk>0 else 'отдясно'
                status+=f'\nПриближаващ камък {side} · риск от сблъсък'
            self.stereo_status.set(status)
        else:self.stereo_status.set('Няма потвърден обект в двете изображения')

    def goal_settings(self):
        if not getattr(self.world,'navigation',False):return
        dialog=tk.Toplevel(self.root); dialog.title('Цел на живата симулация (метри)'); dialog.transient(self.root)
        values=[]
        for i,axis in enumerate('XYZ'):
            tk.Label(dialog,text=axis).grid(row=i,column=0,padx=12,pady=5)
            value=tk.StringVar(value=f'{self.world.target[i]:.3f}'); values.append(value)
            ttk.Entry(dialog,textvariable=value).grid(row=i,column=1,padx=12)
        def apply():
            try:self.world.set_goal([float(v.get()) for v in values])
            except ValueError as exc:messagebox.showerror('Невалидна цел',str(exc),parent=dialog); return
            self.demo=None
            dialog.destroy()
        ttk.Button(dialog,text='Задай координата',command=apply).grid(row=3,columnspan=2,pady=10)
    def current_path(self):
        if self.model_override:
            if self.model_override.exists(): return self.model_override
            if self.mode.get()=='scratch': return None
        latest=h.RUN/self.run_name()/'latest.npz'
        if latest.exists(): return latest
        if self.mode.get()=='navigation':
            for folder in ('studio_balance','studio_freelegs','studio_navigation'):
                legacy=h.RUN/folder/'latest.npz'
                if legacy.exists():return legacy
        if self.mode.get()=='residual' and h.STARTER.exists(): return h.STARTER
        if self.mode.get()=='recovery' and h.RECOVERY_STARTER.exists(): return h.RECOVERY_STARTER
        return None

    def reset_scene(self):
        nav=self.mode.get()=='navigation'
        self.demo=None
        if hasattr(self,'roll_menu'):
            for index in (0,1):self.roll_menu.entryconfigure(index,state='normal' if nav else 'disabled')
        self.horizon_label.configure(text='Успехи / валидация' if nav else 'Секунди / опит')
        self.horizon.configure(textvariable=self.actions if nav else self.seconds,values=(1,2,4,8,16) if nav else (8,12,20,30,45,60))
        reuse_renderer=(getattr(self.world,'navigation',False) and self.mode.get()=='navigation')
        if self.renderer is not None and not reuse_renderer:self.renderer.close(); self.renderer=None
        if self.world is not None and hasattr(self.world,'close'):self.world.close()
        p=self.current_path(); mode=self.mode.get(); self.weights=h.init_policy(mode=mode); self.display_round=0; cklevel=self.level.get()
        if p:
            try: self.weights,mode,self.display_round,cklevel=h.load(p)
            except (OSError,ValueError) as e: self.write(f'Checkpoint: {e}')
        if self.mode.get()=='navigation' and mode!='navigation':
            self.weights=h.with_navigation_decisions(self.weights)
            mode='navigation'; self.display_round=0
        level=self.level.get()
        if self.curriculum.get() and self.trainer.proc is not None: level=min(level,cklevel)
        seed=self.seed.get()+self.episode if mode=='recovery' else self.seed.get()
        os.environ['SKYRUN_MOTORS']=self.motors.json()
        os.environ['SKYRUN_PAYLOAD']=self.payload.get()
        self.world=h.World(seed,level,mode); self.episode+=1; self.trail=[]; self.hold_until=0.
        self.course=None
        if mode=='navigation':
            from navigation_course import NavigationCourse
            self.course=NavigationCourse(self.world)
        from scene_render import FollowCamera
        old_camera=self.camera; self.camera=FollowCamera(self.world.d.qpos[:3],self.world.height_at(self.world.d.qpos[None,:2])[0] if h.BACKEND=='bullet' else 0.)
        if old_camera is not None:
            self.camera.yaw=self.camera.target_yaw=old_camera.target_yaw
            self.camera.zoom=self.camera.target_zoom=old_camera.target_zoom
            self.camera.pitch=self.camera.target_pitch=old_camera.target_pitch
        if h.BACKEND=='mujoco':
            self.cam=mujoco.MjvCamera(); mujoco.mjv_defaultCamera(self.cam); self.cam.distance=1.65; self.cam.azimuth=135; self.cam.elevation=-27
        if h.BACKEND=='mujoco' and not self.render_failed:
            try: self.renderer=mujoco.Renderer(self.world.model,height=420,width=680)
            except Exception as e: self.render_failed=True; self.write(f'OpenGL fallback: {e}')
        self.scene_info.set(f'Преглед на модел #{self.display_round}  •  терен {level}/4  •  seed {seed}  •  {mode}')
        self.checkpoint=p
        self.checkpoint_stamp=p.stat().st_mtime_ns if p and p.exists() else 0
        self.acc=0.
        self.last_tick=self.next_frame=time.perf_counter()

    def new_terrain(self):
        self.seed.set(self.seed.get()+1); self.reset_scene()
    def flip_robot(self):
        if self.world and hasattr(self.world,'flip'):
            self.demo=None
            self.world.flip(np.pi); self.hold_until=0.; self.write('Тест: пълно преобръщане на робота. Само ставните мотори могат да го изправят.')
    def jump_robot(self):
        if self.course is not None:
            self.teach('jump')
            return
        if self.world and getattr(self.world,'adventure',False):
            if self.world.request_jump():self.write('Ръчен тест на скок (не участва в обучението).')
        else:self.write('Избери режим adventure за скокове.')

    def teach(self,action):
        from demonstrations import Demonstration,NAMES
        if self.course is None:return
        w=self.world
        ready=(not w.recovering and not w.jump_stage and not w.roll_stage and w.handoff_tick>=28
               and w.jump_cooldown==0 and w.imu.up[2]>.85 and np.count_nonzero(w.d.sensordata)>=3
               if action=='jump' else w.can_roll())
        if not ready:
            self.write(f'{NAMES[action]} · маневрата още се изпълнява или липсва подходяща опора.')
            return
        self.demo=Demonstration(action,self.course,self.display_round)
        self.write('Ръчна команда · '+NAMES[action]+' · наблюдавам резултата.')

    def navigation_tick(self):
        from demonstrations import NAMES
        demo=self.demo
        command=demo.command(self.world,self.weights) if demo else None
        rolled_back=self.course.step(self.weights,command=command)
        if demo:
            result=demo.outcome(self.world,rolled_back)
            if result is not None:
                self.demo=None
                if result:
                    try:
                        demo.save(h.RUN/self.run_name()/'manual_examples')
                        self.write('Записан пример за обучение · '+NAMES[demo.action])
                    except OSError as exc:self.write(f'Грешка при запис на демонстрацията · {exc}')
                else:self.write('Опитът приключи без потвърдено измъкване или напредък.')
        return rolled_back
    def zoom_camera(self,direction):
        if self.camera:self.camera.target_zoom=float(np.clip(self.camera.target_zoom*(1.12 if direction>0 else .89),.60,2.5))
    def drag_camera(self,e):
        if self.camera:
            x,y=getattr(self,'orbit_last',(e.x,e.y))
            self.camera.target_yaw+=(e.x-x)*.35
            self.camera.target_pitch=float(np.clip(self.camera.target_pitch+(e.y-y)*.25,15,75))
        self.orbit_last=(e.x,e.y)
    def raise_camera(self,e):
        if self.camera:self.follow.set(False); self.camera.center[2]+=.2 if e.delta>0 else -.2
        return 'break'
    def pan_camera(self,e):
        if not self.camera:return
        x,y=getattr(self,'pan_last',(e.x,e.y)); self.pan_last=(e.x,e.y)
        self.follow.set(False)
        scale=min(max(1,self.canvas.winfo_width())/5.25,max(1,self.canvas.winfo_height())/2.95)*self.camera.zoom
        self.camera.pan(e.x-x,e.y-y,scale)
    def center_camera(self):
        from scene_render import FollowCamera
        if self.world is not None and h.BACKEND=='bullet':
            self.camera=FollowCamera(self.world.d.qpos[:3],self.world.height_at(self.world.d.qpos[None,:2])[0]); self.follow.set(True)
    def change_scene(self):
        if self.trainer.proc is None:
            if self.world and self.world.mode!=self.mode.get():
                self.model_override=None
                self.bar['value']=0
                self.progress.set('Няма активна тренировка')
            self.reset_scene(); self.refresh_history()
    def toggle_view(self):
        self.view_paused=not self.view_paused; self.preview_button.configure(text='▶ Пусни кадър' if self.view_paused else 'Ⅱ Пауза кадър')
        self.last_tick=time.perf_counter()
        self.acc=0.

    def render(self):
        now=time.perf_counter()
        w=max(1,self.canvas.winfo_width()); height=max(1,self.canvas.winfo_height()); self.canvas.delete('frame')
        if getattr(self.world,'navigation',False):
            from game_render import GameRenderer,overlay
            from scene_render import draw_navigation_software
            dt=now-self.last_render; self.last_render=now
            self.camera.update(self.world.d.qpos[:3],self.world.height_at(self.world.d.qpos[None,:2])[0],dt,self.follow.get())
            if self.quality.get()!='Software' and not self.render_failed:
                try:
                    if self.renderer is None:self.renderer=GameRenderer(768 if self.quality.get()=='3D' else 512,480 if self.quality.get()=='3D' else 320,self.quality.get()=='3D')
                    img=self.renderer.render(self.world,self.camera); img=img.resize((w,height),Image.Resampling.BILINEAR); self.photo=ImageTk.PhotoImage(img)
                    self.canvas.create_image(0,0,anchor='nw',image=self.photo,tags='frame')
                except Exception as exc:
                    if self.renderer:self.renderer.close(); self.renderer=None
                    self.render_failed=True; self.write(f'3D fallback: {exc}')
            if self.quality.get()=='Software' or self.render_failed:draw_navigation_software(self.canvas,self.world,w,height,self.camera)
            overlay(self.canvas,self.world,w,height); return
        if self.renderer:
            try:
                self.cam.lookat[:]=self.world.d.qpos[:3]; self.renderer.update_scene(self.world.d,camera=self.cam)
                img=Image.fromarray(self.renderer.render()); img.thumbnail((w,height),Image.Resampling.BILINEAR); self.photo=ImageTk.PhotoImage(img)
                self.canvas.create_image(w//2,height//2,image=self.photo,tags='frame'); return
            except Exception as e:
                self.renderer.close(); self.renderer=None; self.render_failed=True; self.write(f'OpenGL fallback: {e}')
        from scene_render import draw_scene
        if h.BACKEND=='bullet':
            if self.world.n%5==0 and (not self.trail or np.linalg.norm(self.trail[-1]-self.world.d.qpos[:3])>.005): self.trail.append(self.world.d.qpos[:3].copy()); self.trail=self.trail[-150:]
            now=time.perf_counter(); dt=now-self.last_render; self.last_render=now
            surface=self.world.height_at(self.world.d.qpos[None,:2])[0]
            self.camera.update(self.world.d.qpos[:3],surface,dt,self.follow.get())
            draw_scene(self.canvas,self.world,w,height,self.camera.yaw,self.camera.zoom,self.trail,self.camera.center)
        else:
            self.canvas.create_text(w/2,height/2,text='OpenGL недостъпен • използвай Bullet',fill=MUTED,tags='frame')

    def refresh_history(self):
        mode=self.mode.get(); folder=h.RUN/self.run_name()
        current=folder/h.history_filename(mode)
        reward_key='mean_reward' if mode=='navigation' else 'selected_reward'
        older={'navigation':[folder/name for name in ('history_navigation_actions_v3.csv','history_navigation_actions_v2.csv','history_navigation_actions_v1.csv','history_navigation_ppo_v2.csv','history_navigation_ppo_v1.csv')],
               'adventure':[folder/'history_reward_v2.csv',folder/'history.csv'],
               'recovery':[folder/'history.csv',h.ROOT/'recovery_training_history.csv'],
               'residual':[h.STARTER_HISTORY]}
        self.history=[]
        for path in [current,*older.get(mode,[])]:
            try:
                with path.open(newline='',encoding='utf-8') as f:
                    for row in csv.DictReader(f):
                        try:
                            int(row['round'])
                            if None in row.values() or not all(math.isfinite(float(row[k])) for k in ('validation_distance_m',reward_key,'validation_reward')):continue
                        except (KeyError,TypeError,ValueError):continue
                        self.history.append(row)
            except OSError:continue
            if self.history:break
        archived=bool(self.history) and path!=current
        self.validation_label.set('ВАЛ. НАГРАДА · АРХИВ' if archived else 'ВАЛ. НАГРАДА')
        self.chart_title.set('02  /  ВАЛИДАЦИЯ • НАГРАДА ПО ПОКОЛЕНИЯ'+(' • АРХИВ' if archived else ''))
        if self.history:
            r=self.history[-1]; completed=int(r['round'])
            self.distance.set(f"{float(r['validation_distance_m']):.0%}" if mode=='recovery' else f"{float(r['validation_distance_m']):.2f} m")
            self.reward.set(f"{float(r[reward_key]):.1f}"); self.validation.set(f"{float(r['validation_reward']):.2f}")
        else:
            completed=self.display_round
            for v in (self.distance,self.reward,self.validation): v.set('–')
        self.saved_generation.set(f'Запазено #{completed}')
        if self.active_round is None:
            self.generation.set(str(completed))
        if self.trainer.proc is not None and not self.stopping and not self.closing:
            done=self.session_completed(completed)
            self.status.set(f'●  ОБУЧАВА СЕ  •  записани {done}/{self.range_end-self.range_start} поколения')
        self.draw_chart()
        return completed

    def session_completed(self,round_no):
        return max(0,min(round_no,self.range_end)-self.range_start)

    def training_message(self,line):
        if line.startswith('TRAIN_POLICY '):
            _,generation,updates=line.split()
            self.live_policy=(int(generation),int(updates))
            return
        if line.startswith('TRAIN_PROGRESS '):
            _,round_no,phase,done,total=line.split()
            self.active_round=int(round_no)
            self.generation_label.set('В ОБУЧЕНИЕ')
            self.generation.set(round_no)
            done,total=int(done),int(total)
            if phase in ('actions','check'):
                self.progress.set(f'Успешни действия {done}/{total}' if phase=='actions' else
                                  ('Валидация · очаква се успешно действие' if done==0 else f'Успешна валидация · запис на #{round_no}'))
                self.bar['value']=min(85,85*done/total) if phase=='actions' else 85+15*done
                return
            per_candidate,validation=h.evaluation_counts(self.mode.get())
            if self.mode.get()=='navigation':per_candidate=1
            if phase in ('candidates','rollouts'):
                self.candidates_per_round=total
                episodes=done*per_candidate
                detail=f'PPO опити {done}/{total}' if phase=='rollouts' else f'Кандидати {done}/{total}'
            else:
                validation=total
                episodes=self.candidates_per_round*per_candidate+done
                detail=f'Валидация {done}/{total}' if done<total else f'Запис на #{round_no}'
            episode_total=self.candidates_per_round*per_candidate+validation
            self.bar['value']=100*episodes/episode_total
            self.progress.set(f'{detail} • отчетени опити {episodes}/{episode_total}')
        else:
            self.write(line)
            if line.startswith('Round '):self.refresh_history()

    def draw_chart(self):
        self.chart.delete('all'); w=self.chart.winfo_width(); height=self.chart.winfo_height(); hist=self.history[-100:]
        if w<30 or height<30:return
        if not hist: self.chart.create_text(w/2,height/2,text='Очаква се първо поколение',fill=MUTED,font=('Segoe UI',10)); return
        vals=np.array([float(r['validation_reward']) for r in hist]); lo=float(vals.min()); hi=float(vals.max()); spread=max(1,hi-lo); xs=np.linspace(36,w-12,len(vals)); ys=height-15-(vals-lo)/spread*(height-31)
        for y in (16,height-15): self.chart.create_line(34,y,w-10,y,fill=BORDER)
        self.chart.create_text(4,16,text=f'{hi:.0f}',fill=MUTED,anchor='w'); self.chart.create_text(4,height-15,text=f'{lo:.0f}',fill=MUTED,anchor='w')
        if len(vals)>1: self.chart.create_line(*np.column_stack([xs,ys]).ravel(),fill=ACCENT,width=2)
        for x,y in zip(xs,ys): self.chart.create_oval(x-1.5,y-1.5,x+1.5,y+1.5,fill=ACCENT,outline='')

    def start(self):
        if self.closing or self.trainer.proc is not None:return
        try:
            self.model_override=None; self.live_policy=None
            p=self.current_path(); self.range_start=h.load(p)[2] if p and p.parent.name==self.run_name() else 0; self.range_end=self.range_start+self.rounds.get()
            if self.mode.get()=='navigation' and p and h.load(p)[1]!='navigation':self.range_start=0; self.range_end=self.rounds.get()
            self.trainer.start(self.run_name(),self.mode.get(),self.level.get(),self.rounds.get(),self.workers.get(),seconds=self.seconds.get(),actions=self.actions.get(),curriculum=self.curriculum.get(),motors=self.motors,device=self.device.get(),payload=self.payload.get(),warm_start=(p if self.mode.get()=='navigation' and p and p.parent.name!=self.run_name() else None)); self.stopping=False; self.set_running(True); self.bar['value']=0; self.progress.set('Стартиране...'); self.status.set('●  ОБУЧАВА СЕ'); self.write('Стартирано обучение. Запис след всяко поколение.')
        except Exception as e: messagebox.showerror('Неуспешен старт',str(e),parent=self.root)

    def set_running(self,running):
        self.start_button.configure(state='disabled' if running else 'normal'); self.stop_button.configure(state='normal' if running else 'disabled')
        for s in self.settings: s.configure(state='disabled' if running else 'readonly')
        self.curriculum_box.configure(state='disabled' if running else 'normal')
        self.motor_button.configure(state='disabled' if running else 'normal')

    def stop(self):
        if self.trainer.proc is not None:
            self.trainer.stop(); self.stopping=True; self.stop_button.configure(state='disabled'); self.status.set('◌  ЗАПИС И СПИРАНЕ...'); self.write('Спиране на симулациите. Навигацията може да продължи от последния междинен запис със същите настройки.')

    def request_exit(self):
        if self.closing:return
        self.closing=True; self.start_button.configure(state='disabled'); self.exit_button.configure(state='disabled'); self.stop()
        if self.trainer.proc is None:self.finish_exit()
        else:self.status.set('◌  ИЗХОД: ИЗЧАКВАМ ЗАПИС...')

    def finish_exit(self):
        try:
            if self.world is not None and hasattr(self.world,'close'):self.world.close()
            if self.renderer is not None:self.renderer.close(); self.renderer=None
        finally: self.root.destroy()

    def refresh_adventure_model(self):
        if self.demo or not getattr(self.world,'adventure',False) or self.world.recovering or self.world.airborne or self.world.jump_stage:return
        p=self.current_path()
        if not p:return
        try:
            live=False
            if not self.model_override and self.world.mode=='navigation' and p.name=='latest.npz':
                partial=p.with_name('in_progress.npz')
                if partial.exists() and partial.stat().st_mtime_ns>p.stat().st_mtime_ns:
                    stamp=partial.stat().st_mtime_ns
                    if partial==self.checkpoint and stamp==self.checkpoint_stamp:return
                    import json
                    with np.load(partial,allow_pickle=False) as saved:
                        if json.loads(str(saved['partial_round']))['parent']==p.stat().st_mtime_ns:
                            p=partial; live=True; updates=int(saved['ppo_updates'])
            stamp=p.stat().st_mtime_ns
            if p==self.checkpoint and stamp==self.checkpoint_stamp:return
            w,mode,rnd,level=h.load(p)
            if mode!=self.world.mode:return
            if self.curriculum.get() and self.trainer.proc is not None and level!=self.world.level:
                if self.course is None:self.reset_scene(); return
                self.world.level=level
            self.weights=w; self.display_round=rnd; self.checkpoint=p; self.checkpoint_stamp=stamp
            label=f'Междинен модел #{rnd+1} · PPO обновяване {updates}' if live else f'Преглед на модел #{rnd}'
            self.scene_info.set(f'{label}  •  терен {self.world.level}/4  •  seed {self.world.seed}  •  {mode}')
        except (OSError,ValueError):pass

    def tick(self):
        rc=self.trainer.poll()
        while True:
            try: self.training_message(self.trainer.messages.get_nowait())
            except queue.Empty: break
        if rc is not None:
            self.active_round=None; self.candidates_per_round=0
            self.generation_label.set('ПОКОЛЕНИЕ')
            completed=self.session_completed(self.refresh_history()); total=self.range_end-self.range_start
            self.bar['value']=100 if completed==total else 0
            self.set_running(False); self.stopping=False
            self.status.set('СПРЯН БЛОКИРАЛ ТРЕНЬОР' if self.trainer.forced_stop else 'ГОТОВ • ЗАПАЗЕНО' if rc==0 else 'ГРЕШКА ПРИ ОБУЧЕНИЕ')
            self.progress.set(f'Запазени {completed}/{total} поколения' if rc==0 or self.trainer.forced_stop else f'Код на грешка: {rc} • запазени {completed}/{total}')
            if self.closing: self.finish_exit(); return
        if self.closing:
            self.root.after(100,self.tick); return
        now=time.perf_counter()
        elapsed=now-self.last_tick
        self.last_tick=now
        seconds=self.seconds.get()
        limit=max(1,int(seconds/h.DT))
        speed=self.speed.get()
        if not self.view_paused:
            if self.hold_until:
                if now>=self.hold_until:self.reset_scene()
            elif self.course is None and self.world.n>=limit:
                self.reset_scene()  # The operator shortened an ongoing attempt.
            else:
                self.acc=min(8*h.DT,self.acc+elapsed*speed)
                for _ in range(int(self.acc/h.DT)):
                    self.acc-=h.DT
                    if self.course is not None:
                        if self.navigation_tick():
                            self.trail=[]; self.write('Преглед · връщане до най-близката успешна точка')
                        done=False
                    else:done=self.world.step(self.weights)
                    if done or (self.course is None and self.world.n>=limit):
                        if self.world.mode=='recovery' and self.world.recovery_success:
                            self.hold_until=time.perf_counter()+1.2
                            self.acc=0.
                        else:self.reset_scene()
                        break
                    if time.perf_counter()-now>=.020:break
        recovery_state='  •  ИЗПРАВЯ СЕ' if getattr(self.world,'recovering',False) else ('  •  ИЗПРАВЕН ✓' if getattr(self.world,'recovery_success',False) else '')
        detail=f'  •  скокове {self.world.jump_count}  •  измъквания {self.world.edge_escapes}'+('  •  НА РЪБА' if self.world.edge_active else ('  •  НАЗАД' if self.world.reverse else '')) if getattr(self.world,'adventure',False) else ''
        frame_start=time.perf_counter()
        if frame_start>=self.next_frame:
            world=self.world
            if getattr(world,'navigation',False):
                roll,pitch=world.imu.tilt_degrees()
                self.tilt_status.set(f'IMU · крен {roll:+.0f}° · тангаж {pitch:+.0f}° '
                                     f'· общ {world.posture_tilt_deg:.0f}° · товар {world.payload_kg:g} kg')
                earned=world.reward_earned
                spent=earned-world.reward
                metrics=f'към целта {world.net_goal_progress:+.2f} m  •  точки +{earned:.1f} −{spent:.1f} = {world.reward:+.1f}  •  цели {world.goals_reached}'
                if world.jump_count:metrics+=f'  •  скокове {world.jump_count}'
                if world.edge_escapes:metrics+=f'  •  измъквания {world.edge_escapes}'
                if world.edge_active:metrics+='  •  НА РЪБА'
                elif world.reverse:metrics+='  •  НАЗАД'
            else:
                self.tilt_status.set('')
                metrics=f'{world.d.qpos[0]-world.start:.2f} m  •  награда {world.reward:.1f}{detail}'
            clock=(f'успехи {self.course.successes}  •  без напредък {self.course.idle_ticks*h.DT:.0f}/60 s  •  връщания {self.course.rollbacks}'
                   if self.course is not None else f'епизод {self.episode}  •  {world.n*h.DT:.1f} / {seconds:g} s')
            live=f'Преглед · {clock}  •  {metrics}{recovery_state}'
            if getattr(world,'navigation',False):
                scores=[f'{score:+.2f}' for score in world.footwork.total]
                live+='\nТочки по крака (преден, среден, заден)    Ляво  '+'  '.join(scores[:3])+'    Дясно  '+'  '.join(scores[3:])
                loaded=world.foot_load>1e-6
                skid=float(np.average(world.foot_slip[loaded],weights=world.foot_load[loaded])) if np.any(loaded) else 0.
                locked=int(np.count_nonzero(world.foot_plant.locked))
                live+=f'\nСтъпала: {locked}/6 опорни цели  •  плъзгане {skid*100:.1f} cm/s  •  Free Legs V2'
                discoveries=int(world.footwork.discoveries.sum())
                footholds=int(world.footwork.footholds.sum())
                live+=f'\nОткрити движения {discoveries}  •  нови стабилни опори {footholds}  •  опора с напредък носи точки'
                live+=(f'\nБаланс: {world.posture_tilt_deg:.1f}° / 15° цел'
                       + (' · товар: над 30° = неуспех/връщане'
                          if world.payload_kg>0 else ' · празен: без твърд лимит')
                       + f' · цена {world.posture_cost_total:.1f}')
            self.live.set(live)
            period=1/self.fps.get()
            self.next_frame+=period*(1+int((frame_start-self.next_frame)/period))
            self.render()
        if now-self.last_history>1:
            self.last_history=now; self.refresh_history(); self.refresh_adventure_model()
        if self.stereo_window is not None:self.update_stereo()
        # Sleep only until the next physics step or frame. Rendering and
        # simulation work already consumed part (or all) of that interval.
        wake=self.next_frame
        if not self.view_paused:
            physics_due=self.hold_until or self.last_tick+max(0.,h.DT-self.acc)/speed
            wake=min(wake,physics_due)
        self.root.after(max(1,math.ceil((wake-time.perf_counter())*1000)),self.tick)

def main(model_override=None,mode='residual',level=3,seed=3001,seconds=None,autostart=False):
    root=tk.Tk(); studio=Studio(root,model_override,mode,level,seed,seconds)
    def failed_callback(exc_type,exc,tb):
        import traceback
        traceback.print_exception(exc_type,exc,tb)
        studio.write(f'UI error: {exc}')
        studio.closing=True; studio.trainer.stop(); studio.status.set('ГРЕШКА • БЕЗОПАСНО СПИРАНЕ')
        def wait_for_stop():
            studio.trainer.poll()
            if studio.trainer.proc is None: studio.finish_exit()
            else: root.after(100,wait_for_stop)
        root.after(100,wait_for_stop)
    root.report_callback_exception=failed_callback
    if autostart:root.after_idle(studio.start)
    try: root.mainloop()
    finally:
        # Ctrl-C or unexpected mainloop termination also releases the trainer.
        studio.trainer.stop()
        while studio.trainer.proc is not None:
            studio.trainer.poll(); time.sleep(.1)
        if studio.renderer is not None: studio.renderer.close()

if __name__=='__main__':
    if h.BACKEND=='bullet':
        path=h.RUN/'studio_discovery'/'latest.npz'
        autostart='--train' in sys.argv
        level=h.load(path)[3] if autostart and path.exists() else 1
        main(mode='navigation',level=level,autostart=autostart)
    else:main()
