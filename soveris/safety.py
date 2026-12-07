"""Independent physical bounds. This module has no adaptive parameters."""
from dataclasses import dataclass
import time
import numpy as np


@dataclass(frozen=True)
class Limits:
    watchdog_seconds: float = 2.
    temperature_c: float = 80.
    reflex_radians: float = .025
    max_tick_ms: float = 2000.


class SafetyCore:
    def __init__(self,limits=Limits()):
        self.limits=limits; self.stopped=False; self.reason=''; self.last_heartbeat=time.monotonic()
        self.temperature=np.full(18,25.,np.float32)

    def stop(self,reason='human stop'):
        self.stopped=True; self.reason=reason

    def check(self,observation,command):
        if time.monotonic()-self.last_heartbeat>self.limits.watchdog_seconds:self.stop('watchdog timeout')
        if np.asarray(observation).shape!=(65,) or not np.isfinite(observation).all():self.stop('invalid sensor data')
        if np.asarray(command).shape!=(21,) or not np.isfinite(command).all():self.stop('invalid motor intent')
        if not np.isfinite(self.temperature).all() or np.max(self.temperature)>=self.limits.temperature_c:self.stop('temperature limit')
        self.last_heartbeat=time.monotonic()
        if self.stopped:return None
        return np.clip(command,-1.,1.)

    def thermal_step(self,power,dt):
        # Explicit uncalibrated first-order thermal proxy; never called a real temperature sensor.
        self.temperature+=dt*(.03*np.asarray(power)-.015*(self.temperature-25.))


class GuardedMotors:
    def __init__(self,base,safety,colony,minimum,maximum,reflexes=True):
        self.base=base; self.safety=safety; self.colony=colony
        self.minimum=np.tile(minimum,6); self.maximum=np.tile(maximum,6)
        self.reflexes=reflexes; self.reflex_calls=0

    def __getattr__(self,name):return getattr(self.base,name)

    def envelope(self,target,q,omega):
        if not np.isfinite(target).all() or not np.isfinite(q).all() or not np.isfinite(omega).all():
            self.safety.stop('invalid actuator state')
        if self.safety.stopped:return np.zeros(18),np.zeros(18)
        corrected=np.array(target,dtype=float)
        if self.reflexes:
            for leg in range(6):
                agent=self.colony.agents.get(f'reflex_{leg}')
                if agent is None or not agent.enabled:continue
                x=self.colony.read(f'leg_{leg}',9)
                t=time.perf_counter_ns()
                correction=agent.net([x[6],x[3],x[4],x[1]])
                agent.last_input[:]=[x[6],x[3],x[4],x[1]]; agent.last_output=correction
                agent.calls+=1; agent.elapsed_ns+=time.perf_counter_ns()-t
                self.colony.publish(agent.name,correction)
                delta=float(np.clip(correction[0],-1,1))*self.safety.limits.reflex_radians
                corrected[leg*3+1]+=delta; corrected[leg*3+2]-=delta
                self.reflex_calls+=1
        corrected=np.clip(corrected,self.minimum,self.maximum)
        velocity,torque=self.base.envelope(corrected,q,omega)
        self.safety.thermal_step(torque*np.maximum(abs(velocity),abs(omega)),.0025)
        if np.max(self.safety.temperature)>=self.safety.limits.temperature_c:
            self.safety.stop('thermal proxy limit');return np.zeros(18),np.zeros(18)
        return velocity,torque
