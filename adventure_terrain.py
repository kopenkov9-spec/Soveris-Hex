"""Deterministic, bounded-memory procedural obstacle course for Bullet."""
import numpy as np

CHUNK = 4.0
FLOOR = -.85
HALF_WIDTH = 2.0


def chunk_geometry(seed, level, index):
    """Rows: x, y, half-width x/y, height above pit floor, pitch.

    Gaps have no upper collider at all; the deep floor catches the robot.
    Each chunk meets its neighbours at zero elevation.
    """
    start = index * CHUNK
    rng = np.random.default_rng(np.random.SeedSequence([int(seed) & 0xffffffff, index & 0xffffffff, level]))
    if index < 0:
        return np.array([[start+CHUNK/2, 0, CHUNK/2, HALF_WIDTH, -FLOOR, 0]], float), []
    gap_width = (.13, .22, .30, .40, .48)[level] * rng.uniform(.9, 1.1)
    gap_center = start + (1.45 if index == 0 else .9) + rng.uniform(-.06,.06)
    gap = (gap_center-gap_width/2, gap_center+gap_width/2)
    rows = []
    # Flat approach and take-off/landing areas.
    def slab(a,b,y,sy,z):
        if b>a+.00001: rows.append(((a+b)/2,y,(b-a)/2,sy,z-FLOOR,0))
    slab(start,gap[0],0,HALF_WIDTH,0)
    # Some chasms have a genuine side bypass, not just a scripted jump.
    if level>=2 and index%3!=1:
        side=1 if rng.random()<.5 else -1
        slab(gap[0],gap[1],side*(HALF_WIDTH-.50),.50,0)
    hill_start=gap[1]+.28
    slab(gap[1],hill_start,0,HALF_WIDTH,0)
    # Terraced mountain, with individually walkable steps. Width and summit
    # increase by difficulty; all slabs have exact, gap-free boundaries.
    amplitude = (.08,.18,.28,.40,.55)[level] * rng.uniform(.82,1.12)
    n=12
    edges=np.linspace(hill_start,start+CHUNK,n+1)
    for i in range(n):
        p=i/(n-1)
        z=amplitude*np.sin(np.pi*p)**1.25
        a,b=edges[i:i+2]
        if level>=2 and i in (4,7) and rng.random()<.7:
            # A side hole forces a choice of footholds; the other lane remains.
            side=1 if rng.random()<.5 else -1
            slab(a,b,-side*.45,HALF_WIDTH-.45,z)
        else: slab(a,b,0,HALF_WIDTH,z)
    return np.array(rows, float).reshape(-1,6), [gap]
