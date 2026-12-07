"""Bounded passive signal store and multi-rate transport. No task solver lives here."""
from collections import deque
from dataclasses import dataclass
import json
import time
from pathlib import Path
import numpy as np
from .neural import Network
from .library import build_library, reception_spec


@dataclass
class Signal:
    value: np.ndarray
    time: float
    confidence: float = 1.
    uncertainty: float = 0.
    priority: float = .5
    ttl: float = .5
    sequence: int = 0


class Agent:
    def __init__(self, spec):
        self.net=Network(spec); self.name=spec['name']
        self.ports=[tuple(p) for p in spec['ports']]
        if len(self.ports)!=self.net.nin: raise ValueError('Port count mismatch')
        self.period=int(spec['period']); self.ttl=float(spec['ttl'])
        if not 1<=self.period<=1000 or not .001<=self.ttl<=60: raise ValueError('Invalid scheduling metadata')
        if any(not isinstance(i,int) or i<0 or i>511 or not isinstance(n,str) or len(n)>80 for n,i in self.ports):
            raise ValueError('Invalid port')
        self.enabled=True; self.calls=0; self.elapsed_ns=0
        self.last_input=np.zeros(self.net.nin,np.float32); self.last_output=np.zeros(len(spec['outputs']),np.float32)
        self.history=deque(maxlen=80); self.last_run=-1


class Colony:
    def __init__(self, specs=None, *, temporal=True, recurrence=True, memory=True, max_agents=128):
        self.max_agents=max_agents; self.agents={}; self.signals={}; self.blocked=set()
        self.tick=0; self.time=0.; self.serial=0
        self.temporal=temporal; self.recurrence=recurrence; self.memory=memory
        self.reception=Network(reception_spec()); self.trace=deque(maxlen=2048)
        self.messages=0; self.bytes_sent=0; self.compute_ms=0.; self.adaptation=False
        self.load_override=None  # Reproducible experiments can fix this external resource observation.
        self.plasticity={}; self.errors=deque(maxlen=32)
        for spec in (build_library() if specs is None else specs): self.add(spec)

    def add(self,spec,replace=False):
        proposed=sum(len(n['weights'])+1 for n in spec['nodes'])
        remaining=sum(a.net.parameters for n,a in self.agents.items() if n!=spec['name'])
        if proposed>16384 or remaining+proposed>65536:raise ValueError('Neural coefficient budget exceeded')
        agent=Agent(spec)
        if not agent.name.replace('_','').isalnum() or len(agent.name)>80: raise ValueError('Invalid module name')
        if agent.name in self.agents and not replace: raise ValueError('Agent exists')
        if agent.name in self.agents and len(agent.last_output)!=len(self.agents[agent.name].last_output):
            raise ValueError('Replacement must preserve output port dimensions')
        if agent.name not in self.agents and len(self.agents)>=self.max_agents: raise ValueError('Agent budget exceeded')
        if agent.name in {'sensor','clock','load'} or agent.name.startswith('limb_'): raise ValueError('Reserved signal name')
        self.agents[agent.name]=agent
        self.signals.pop(agent.name,None)

    def publish(self,name,value,confidence=1.,ttl=.5):
        x=np.asarray(value,np.float32)
        if x.ndim!=1 or not 1<=len(x)<=512 or not np.isfinite(x).all(): raise ValueError('Invalid signal')
        if not np.isfinite(confidence) or not 0<=confidence<=1 or not np.isfinite(ttl) or not .001<=ttl<=60:
            raise ValueError('Invalid signal metadata')
        if name not in self.signals and len(self.signals)>=self.max_agents+32: raise ValueError('Signal budget exceeded')
        self.serial+=1
        self.signals[name]=Signal(x.copy(),self.time,confidence,1-confidence,.5,ttl,self.serial)

    def set_enabled(self,name,enabled):
        self.agents[name].enabled=bool(enabled)
        if not enabled:self.signals.pop(name,None)

    def run_sensor(self,name,values):
        """Clocked sensor networks consume calibrated samples without amplitude-decaying SI units."""
        agent=self.agents[name]
        if not agent.net.spec.get('external_clock'):raise ValueError('Not an externally clocked sensor')
        if not agent.enabled:return np.zeros(len(agent.last_output),np.float32)
        started=time.perf_counter_ns()
        try:
            output=agent.net(values)
            if name=='colony_navigation':
                # Route logits are relative preferences, not actuator amplitudes.
                output=np.clip(output,-16.,16.)
            if np.max(abs(output),initial=0)>32:raise ValueError('Sensor network amplitude budget exceeded')
        except (ValueError,FloatingPointError) as exc:
            self.errors.append({'agent':name,'error':str(exc),'tick':self.tick});self.set_enabled(name,False)
            return np.zeros(len(agent.last_output),np.float32)
        agent.last_input[:]=values;agent.last_output=output;agent.calls+=1;agent.last_run=self.tick
        agent.elapsed_ns+=time.perf_counter_ns()-started
        agent.history.append([self.time,float(np.linalg.norm(output))])
        parents=[[source,self.signals[source].sequence,index] for source,index in agent.ports if source in self.signals]
        self.publish(name,output,ttl=agent.ttl)
        self.trace.append({'id':self.serial,'tick':self.tick,'time':self.time,'source':name,'parents':parents,'value':output.tolist()})
        self.messages+=1;self.bytes_sent+=output.nbytes+32
        return output

    def step(self,dt=.02):
        if not np.isfinite(dt) or not 0<dt<=1: raise ValueError('dt outside clock domain')
        started=time.perf_counter_ns()
        self.publish('clock',[dt],ttl=max(.1,2*dt))
        load=min(1.,self.compute_ms/(dt*1000)) if self.load_override is None else self.load_override
        self.publish('load',[load])
        snapshot=self.signals.copy()  # All agents see the same logical instant, independent of registration order.
        updates=[]
        gains={}
        for name,signal in snapshot.items():
            age=max(0.,self.time-signal.time)
            if age>=signal.ttl: continue
            gain=float(self.reception([signal.confidence,signal.uncertainty,age/signal.ttl])[0]) if self.temporal else signal.confidence
            gains[name]=gain
        for name,agent in self.agents.items():
            if not agent.enabled or agent.net.spec.get('external_clock'): continue
            period=agent.period if self.temporal else 1
            # A neural resource signal can request the higher configured rate.
            resource=snapshot.get('resources')
            if resource is not None and resource.value[0]>.7: period=max(1,period//2)
            if self.tick%period: continue
            available=[s for s,_ in agent.ports if s in gains and (s,name) not in self.blocked]
            if not available: continue  # Event-driven sleep when no subscribed source is alive.
            values=[]; conf=[]; parents=[]
            for source,index in agent.ports:
                signal=snapshot.get(source)
                if source not in gains or (source,name) in self.blocked or index>=len(signal.value):
                    values.append(0.); conf.append(0.); continue
                # Reception is a neural gate on a numeric synapse, not task-specific routing code.
                gain=gains[source]*self.plasticity.get((source,name),1.)
                values.append(float(signal.value[index])*gain); conf.append(signal.confidence)
                parents.append([source,signal.sequence,index])
            t=time.perf_counter_ns()
            try:
                recurrent=self.recurrence and (self.memory or name not in {'short_memory','associative','long_term'})
                output=agent.net(values,recurrent=recurrent)
                if np.max(abs(output),initial=0)>32 or np.max(abs(agent.net.state),initial=0)>32:
                    raise ValueError('Neural amplitude/state budget exceeded')
            except (ValueError,FloatingPointError) as exc:
                self.errors.append({'agent':name,'error':str(exc),'tick':self.tick})
                self.signals.pop(name,None);agent.enabled=False;continue
            agent.elapsed_ns+=time.perf_counter_ns()-t; agent.calls+=1; agent.last_run=self.tick
            agent.last_input[:]=values; agent.last_output=output
            agent.history.append([self.time,float(np.linalg.norm(output))])
            reliability=float(np.mean(conf))
            # Optional, bounded synaptic transport plasticity, separated from immutable module weights.
            if self.adaptation:
                for source in set(available):
                    key=(source,name)
                    agreement=float(np.tanh(np.mean(output)*np.mean(snapshot[source].value)))
                    self.plasticity[key]=float(np.clip(self.plasticity.get(key,1.)+.001*agreement,.75,1.))
            updates.append((name,output,reliability,agent.ttl,parents))
        for name,output,reliability,ttl,parents in updates:
            self.publish(name,output,reliability,ttl)
            self.trace.append({'id':self.serial,'tick':self.tick,'time':self.time,'source':name,'parents':parents,'value':output.tolist()})
            self.messages+=1; self.bytes_sent+=output.nbytes+32
        self.tick+=1; self.time+=dt
        self.compute_ms=(time.perf_counter_ns()-started)/1e6

    def read(self,name,size):
        signal=self.signals.get(name)
        if signal is None or self.time-signal.time>=signal.ttl:return np.zeros(size,np.float32)
        return signal.value.copy()

    def inspect(self,name):
        a=self.agents[name]
        return {'module':a.net.spec,'enabled':a.enabled,'input':a.last_input.tolist(),
                'output':a.last_output.tolist(),'state':a.net.state.tolist(),'activations':a.net.values.tolist(),
                'history':list(a.history),'calls':a.calls,'mean_us':a.elapsed_ns/max(1,a.calls)/1000,
                'allocated_numeric_bytes':a.net.allocated_bytes}

    def save(self,path):
        data={'version':1,'tick':self.tick,'time':self.time,'serial':self.serial,
              'flags':[self.temporal,self.recurrence,self.memory,self.adaptation],'load_override':self.load_override,'reception':self.reception.spec,
              'agents':[{**a.net.spec,'saved_state':a.net.state.tolist(),'enabled':a.enabled} for a in self.agents.values()],
              'signals':{n:{**vars(s),'value':s.value.tolist()} for n,s in self.signals.items()},
              'blocked':[list(e) for e in sorted(self.blocked)],'plasticity':[[*k,v] for k,v in self.plasticity.items()]}
        target=Path(path); target.parent.mkdir(parents=True,exist_ok=True)
        temp=target.with_suffix('.tmp'); temp.write_text(json.dumps(data),encoding='utf-8'); temp.replace(target)

    @classmethod
    def restore(cls,path):
        path=Path(path)
        if path.stat().st_size>16_000_000: raise ValueError('Snapshot budget exceeded')
        data=json.loads(path.read_text(encoding='utf-8'))
        if data.get('version')!=1: raise ValueError('Unsupported snapshot')
        obj=cls(data['agents'])
        tick=data['tick']; now=data['time']
        if not isinstance(tick,int) or tick<0 or not np.isfinite(now) or now<0: raise ValueError('Invalid clock')
        obj.tick=tick; obj.time=now; obj.serial=data['serial']
        obj.temporal,obj.recurrence,obj.memory,obj.adaptation=data['flags']
        obj.load_override=data.get('load_override')
        if 'reception' in data:obj.reception=Network(data['reception'])
        for spec in data['agents']:
            a=obj.agents[spec['name']]; state=np.asarray(spec['saved_state'],np.float32)
            if state.shape!=a.net.state.shape or not np.isfinite(state).all(): raise ValueError('Invalid state')
            a.net.state[:]=state; a.enabled=bool(spec['enabled'])
        for name,s in data['signals'].items():
            obj.publish(name,s['value'],s['confidence'],s['ttl'])
            if not np.isfinite(s['time']) or not 0<=s['time']<=now: raise ValueError('Invalid signal time')
            obj.signals[name]=Signal(np.asarray(s['value'],np.float32),s['time'],s['confidence'],s['uncertainty'],s['priority'],s['ttl'],s['sequence'])
        obj.serial=data['serial']; obj.blocked={tuple(e) for e in data['blocked']}
        for source,target,v in data['plasticity']:
            if not np.isfinite(v) or not .75<=v<=1.: raise ValueError('Invalid plastic synapse')
            obj.plasticity[(source,target)]=v
        return obj

    def metrics(self):
        return dict(agents=len(self.agents),parameters=sum(a.net.parameters for a in self.agents.values()),
                    weight_bytes_fp32=4*sum(a.net.parameters for a in self.agents.values()),
                    allocated_numeric_bytes=sum(a.net.allocated_bytes for a in self.agents.values()),
                    state_bytes=sum(a.net.state.nbytes for a in self.agents.values()),
                    communication_bytes=self.bytes_sent,messages=self.messages,compute_ms=self.compute_ms,
                    faults=list(self.errors),trace_records=len(self.trace))
