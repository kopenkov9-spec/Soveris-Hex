"""Trainable colony actuator: joint targets and six leg clocks."""
import numpy as np
from .neural import Circuit


INPUTS = 65 + 17 + 6 * 9 + 3 + 6 * 3 + 6 + 1


def motor_spec():
    c = Circuit(INPUTS)
    rng = np.random.default_rng(4137)
    hidden = [c.affine(*[(j, float(w)) for j, w in enumerate(rng.normal(0, .018, INPUTS))],
                       activation='tanh') for _ in range(64)]
    outputs = [c.affine(*[(node, 0.) for node in hidden], bias=0., activation='signed')
               for _ in range(24)]
    # Keep zero output coefficients in the graph so the optimizer can learn them.
    for node in c.nodes[-24:]:
        node['indices'] = hidden.copy()
        node['weights'] = [0.] * len(hidden)
    spec = c.pack('colony_motor', outputs,
                  description='Colony joint and leg-clock actuator',
                  formula='Learned sensor/limb features to 18 bounded joint targets and six phase-rate adjustments')
    spec.update(ports=[['motor_input', i] for i in range(INPUTS)], period=1, ttl=.12,
                group='motor', external_clock=True)
    return spec


def motor_input(obs, sensors, legs, motion, phases, contacts, blend):
    phases=np.asarray(phases)
    phase_features=np.column_stack((phases,np.sin(2*np.pi*phases),np.cos(2*np.pi*phases))).ravel()
    x=np.r_[obs,sensors,*legs,motion,phase_features,contacts,blend].astype(np.float32)
    if x.shape!=(INPUTS,):raise ValueError('Motor input size mismatch')
    return x
