"""Trainable local approach adapter: measured goal vector and visible clearance only."""
from .neural import Circuit


def alignment_spec():
    # Existing motor navigation, measured goal x/y (/8 m), front/left/right clearance.
    c=Circuit(8)
    distance=c.add(c.abs(3),c.abs(4))
    near=c.unit(c.affine((distance,-8),bias=1.5))
    space=c.unit(c.minimum(5,c.maximum(6,7)))
    blend=c.mul(near,c.unit(space,.95))
    remaining=c.affine((blend,-1),bias=1)
    turning=c.unit(c.affine((c.abs(4),16),(c.abs(3),-8)))
    forward=c.mul(c.signed(3,8),c.affine((turning,-1),bias=1))
    direct=[forward,c.signed(4,2),c.signed(4,24)]
    outputs=[c.signed(c.add(c.mul(i,remaining),c.mul(direct[i],blend))) for i in range(3)]
    return c.pack('goal_alignment',outputs,formula='near-goal continuous measured-direction blend in visible clear space; otherwise preserve colony/motor proposal',domain=[[-1,1]]*5+[[0,1]]*3)
