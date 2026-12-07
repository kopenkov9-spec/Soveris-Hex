"""SI-unit servo envelope. No hardware drivers or firmware dependencies."""
from dataclasses import dataclass, asdict
import json
import numpy as np


@dataclass(frozen=True)
class MotorConfig:
    stall_nm: float = 8.0
    speed_rad_s: float = 24.0
    joint_w: float = 38.0
    bus_w: float = 260.0
    kp: float = 22.0
    damping: float = .35

    def __post_init__(self):
        bounds = ((.5,20), (2,45), (2,150), (20,1200), (1,60), (0,3))
        for (name,value),(lo,hi) in zip(asdict(self).items(),bounds):
            if not np.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f'{name} must be in [{lo}, {hi}]')

    def json(self):
        return json.dumps(asdict(self),sort_keys=True)

    @classmethod
    def parse(cls, value):
        return cls(**json.loads(value)) if value else cls()

    def envelope(self, target, q, omega):
        # Bullet closes the inner velocity loop. Solve v = kp*error - d*v
        # implicitly: feeding the last substep's speed back with d > 1
        # reverses the velocity target on alternating solver steps.
        velocity = np.clip(self.kp*(target-q)/(1.+self.damping),
                           -self.speed_rad_s,self.speed_rad_s)
        # Conservative power reservation uses both measured and commanded speed.
        rate = np.maximum(np.abs(omega),np.abs(velocity))
        accelerating=(velocity-omega)*omega>0
        drive_limit=np.where(accelerating,np.maximum(0.,1.-np.abs(omega)/self.speed_rad_s),1.)
        torque = np.minimum(self.stall_nm*drive_limit,
                            self.joint_w/np.maximum(rate,1e-6))
        power = float(np.sum(torque*rate))
        torque *= min(1.,self.bus_w/max(power,1e-6))
        return velocity,torque
