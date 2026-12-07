"""Local Tk inspection and experiment controls; no browser, network or live-model writes."""
import json
import queue
import threading
import tkinter as tk
from tkinter import ttk
import numpy as np
from PIL import Image,ImageDraw,ImageTk
from .sources import ROOT,DATA


def skeleton_image(points,width=400,height=245,title='',confidence=None):
    im=Image.new('RGB',(width,height),'#e7e6dd');d=ImageDraw.Draw(im)
    p=np.asarray(points,float);flat=p.reshape(-1,3)
    flat=flat-flat.mean(axis=0);span=max(float(np.ptp(flat,axis=0).max()),.01)
    # One common oblique camera for source and normalized skeletal panels.
    projected=np.c_[flat[:,0]-.35*flat[:,1],-.8*flat[:,2]-.30*flat[:,1]]
    projected=projected/span*min(width*.7,height*.68)+[width/2,height*.58]
    projected=projected.reshape(p.shape[:-1]+(2,))
    colors=('#256988','#33819b','#61a0b0','#a55738','#bf7957','#cf9b7d')
    if p.ndim==3:
        for leg,line in enumerate(projected):
            d.line([tuple(x) for x in line],fill=colors[leg%6],width=3)
            for x,y in line:d.ellipse((x-3,y-3,x+3,y+3),fill=colors[leg%6])
    d.text((12,10),title,fill='#25343b')
    if confidence is not None:d.text((12,height-22),f'Estimated quality: {np.mean(confidence):.2f}',fill='#45545a')
    return im


class Viewer:
    def __init__(self):
        self.root=tk.Tk();self.root.title('SKYRUN | Biological Observation Lab');self.root.geometry('1250x900')
        self.events=queue.Queue();self.cancel_event=threading.Event();self.worker=None
        self.data=None;self.frame=0;self.playing=False;self.photos=[];self.directory=None
        self.status=tk.StringVar(value='Offline biological observation experiment — live training remains independent')
        bar=ttk.Frame(self.root);bar.pack(fill='x',padx=12,pady=8)
        self.run_button=ttk.Button(bar,text='Кратък A/B/C експеримент',command=self.start);self.run_button.pack(side='left',padx=4)
        self.stop_button=ttk.Button(bar,text='Стоп експеримент',command=self.stop,state='disabled');self.stop_button.pack(side='left',padx=4)
        ttk.Button(bar,text='Изход',command=self.close).pack(side='right')
        self.play_button=ttk.Button(bar,text='▶ Възпроизвеждане',command=self.toggle);self.play_button.pack(side='left',padx=10)
        self.mode=tk.StringVar(value='B');combo=ttk.Combobox(bar,textvariable=self.mode,values=['A','B','C'],width=4,state='readonly');combo.pack(side='left');combo.bind('<<ComboboxSelected>>',lambda _:self.load_mode())
        ttk.Label(self.root,textvariable=self.status,wraplength=1200).pack(fill='x',padx=15)
        tabs=ttk.Notebook(self.root);tabs.pack(fill='both',expand=True,padx=10,pady=8)
        view=ttk.Frame(tabs);tabs.add(view,text='Наблюдение / изпълнение')
        self.results=tk.Text(tabs,wrap='word',font=('Consolas',10));tabs.add(self.results,text='Резултати / ограничения')
        self.sources=tk.Text(tabs,wrap='word',font=('Consolas',10));tabs.add(self.sources,text='Източници / покритие')
        self.labels=[]
        for i in range(4):
            label=ttk.Label(view);label.grid(row=i//2,column=i%2,sticky='nsew',padx=3,pady=3);self.labels.append(label)
        for i in range(2):view.columnconfigure(i,weight=1);view.rowconfigure(i,weight=1)
        self.agent_canvas=tk.Canvas(view,height=105,bg='#203039',highlightthickness=0);self.agent_canvas.grid(row=2,column=0,columnspan=2,sticky='ew')
        self.slider=ttk.Scale(view,from_=0,to=1,command=self.seek);self.slider.grid(row=3,column=0,columnspan=2,sticky='ew')
        for path in [DATA/'manifest.json',DATA/'motions/index.json',DATA/'catalogue.json']:
            if path.exists():self.sources.insert('end',path.name+'\n'+path.read_text(encoding='utf-8')+'\n\n')
        latest=ROOT/'runs_biological/latest.json'
        if latest.exists():
            from pathlib import Path
            directory=Path(json.loads(latest.read_text())['directory'])
            report=directory/'report.json'
            if not report.exists() or json.loads(report.read_text()).get('status')!='complete':
                completed=[p for p in (ROOT/'runs_biological').glob('*/report.json') if json.loads(p.read_text()).get('status')=='complete']
                if completed:directory=sorted(completed)[-1].parent
            if (directory/'B/viewer.json').exists():self.load(directory)
        self.root.protocol('WM_DELETE_WINDOW',self.close);self.root.after(100,self.poll)
    def start(self):
        if self.worker and self.worker.is_alive():return
        self.cancel_event.clear();self.run_button.configure(state='disabled');self.stop_button.configure(state='normal')
        def work():
            try:
                from .experiment import run
                directory,_=run(cancel_event=self.cancel_event,progress=lambda x:self.events.put(('status',x)))
                self.events.put(('done',str(directory)))
            except Exception as exc:
                from soveris.joint_training import InterruptedRollout
                self.events.put(('cancelled','Експериментът е спрян. Последният завършен checkpoint е запазен.') if isinstance(exc,InterruptedRollout) else ('error',str(exc)))
        self.worker=threading.Thread(target=work,daemon=False);self.worker.start()
    def stop(self):
        self.cancel_event.set();self.status.set('Спиране на отделния експеримент…');self.stop_button.configure(state='disabled')
    def close(self):
        self.cancel_event.set()
        if self.worker and self.worker.is_alive():
            self.status.set('Запазване и изход…');self.root.after(100,self.close)
        else:self.root.destroy()
    def toggle(self):
        self.playing=not self.playing;self.play_button.configure(text='⏸ Пауза' if self.playing else '▶ Възпроизвеждане')
    def load(self,directory):
        from pathlib import Path
        self.directory=Path(directory);report=json.loads((self.directory/'report.json').read_text(encoding='utf-8'))
        self.results.delete('1.0','end');self.results.insert('end',
            'Кратък smoke test, не доказателство за научени умения.\n'
            'A: съществуващо обучение; B: + наблюдение; C: наблюдение → RL.\n'
            'Еднакви начални тегла, seeds и бюджет от физични стъпки.\n'
            'Оригинално видео липсва; показват се публикуваните 3D оценки.\n\n'+json.dumps(report,indent=2,ensure_ascii=False))
        self.load_mode()
    def load_mode(self):
        if self.directory is None:return
        path=self.directory/self.mode.get()/'viewer.json'
        if not path.exists():self.status.set('Няма завършен запис за този режим.');return
        self.data=json.loads(path.read_text(encoding='utf-8'));self.frame=0
        self.slider.configure(to=max(1,len(self.data['frames'])-1));self.draw()
    def seek(self,value):
        if self.data:self.frame=min(len(self.data['frames'])-1,int(float(value)));self.draw()
    def draw(self):
        if not self.data:return
        from .scene import render_execution
        from .retarget import forward
        import hexapod as h
        data=self.data;i=self.frame;ai=min(i,len(data['q'])-1);si=data['source_frame'][ai]
        q=np.array(data['q'][ai]);tips=np.array(data['adapted'][ai]);roots=np.c_[h.HIP,np.zeros(6)]
        # Full robot link geometry from its actual 3-DOF kinematics.
        yaw=h.ANGLES+q[:,0];coxa=roots+np.c_[h.COXA*np.cos(yaw),h.COXA*np.sin(yaw),np.zeros(6)]
        femur=coxa+np.c_[h.L1*np.cos(q[:,1])*np.cos(yaw),h.L1*np.cos(q[:,1])*np.sin(yaw),-h.L1*np.sin(q[:,1])]
        legs=np.stack((roots,coxa,femur,roots+tips),axis=1)
        images=[skeleton_image(data['source'][si],title='Published source 3D estimates (no raw video)'),
                skeleton_image(data['skeleton'][si],title='Extracted body-frame skeleton',confidence=data['confidence'][ai]),
                skeleton_image(legs,title='Retargeted trajectory (estimated / slowed)'),render_execution(data,i)]
        self.photos=[ImageTk.PhotoImage(im) for im in images]
        for label,photo in zip(self.labels,self.photos):label.configure(image=photo)
        frame=data['frames'][i];canvas=self.agent_canvas;canvas.delete('all')
        width=max(800,canvas.winfo_width());names=list(frame['agents']);cell=width/max(1,len(names))
        for j,name in enumerate(names):
            activity=frame['agents'][name];height=50*min(1,activity/3)
            canvas.create_rectangle(j*cell+2,65-height,(j+1)*cell-2,65,fill='#65bfa4',outline='')
            canvas.create_text(j*cell+cell/2,80,text=str(j+1),fill='#e8f0ed',font=('Segoe UI',7))
        actual=np.array(frame['feet']);center=np.array(frame['center']);rot=np.array(frame['rotation'])
        actual=(actual-center)@rot-roots;error=np.sqrt(np.mean((actual-tips)**2))
        canvas.create_text(10,10,anchor='w',text=f'{len(names)} existing agents | RMS foot difference: {error:.3f} m | green = physical contacts, gold = simulated COM',fill='white')
        self.status.set(f'Режим {self.mode.get()} | кадър {i+1}/{len(data["frames"])} | offline | original video unavailable')
    def poll(self):
        try:
            while True:
                kind,value=self.events.get_nowait()
                if kind in ('done','error','cancelled'):
                    self.run_button.configure(state='normal');self.stop_button.configure(state='disabled')
                    if kind=='done':self.load(value)
                self.status.set(value)
        except queue.Empty:pass
        if self.playing and self.data:
            self.frame=(self.frame+1)%len(self.data['frames']);self.slider.set(self.frame)
        self.root.after(80,self.poll)
    def mainloop(self):self.root.mainloop()
