"""Headless RGB image formation. Geometry and ray depths stay inside this renderer."""
import numpy as np
from panda3d.core import BitMask32, Point3
from stereo_vision import LEFT, RIGHT_EYE, HEIGHT, WIDTH, FAR, perceive

# Sample smooth patches sparsely. At a silhouette or abrupt depth change,
# trace each pixel instead. Interpolate inverse optical depth on planar patches.
_Y = np.unique(np.r_[np.arange(0, HEIGHT, 3), HEIGHT-1])
_X = np.unique(np.r_[np.arange(0, WIDTH, 3), WIDTH-1])
_GRID = (_Y[:, None]*WIDTH+_X).ravel()
_UNSAMPLED = ~np.isin(np.arange(HEIGHT*WIDTH), _GRID)
_V, _U = np.indices((HEIGHT, WIDTH))
_I = np.clip(np.searchsorted(_X, _U, side='right')-1, 0, len(_X)-2)
_J = np.clip(np.searchsorted(_Y, _V, side='right')-1, 0, len(_Y)-2)
_DU = (_U-_X[_I])/(_X[_I+1]-_X[_I])
_DV = (_V-_Y[_J])/(_Y[_J+1]-_Y[_J])
_CORNERS = np.array([_Y[_J]*WIDTH+_X[_I], _Y[_J]*WIDTH+_X[_I+1],
                     _Y[_J+1]*WIDTH+_X[_I], _Y[_J+1]*WIDTH+_X[_I+1]]).reshape(4,-1)
_WEIGHTS = np.stack(((1-_DU)*(1-_DV), _DU*(1-_DV), (1-_DU)*_DV, _DU*_DV)).reshape(4,-1)


def photograph(world, eye, body, rotation):
    origin = body + rotation @ eye.origin
    rays = eye.rays @ rotation.T
    start = Point3(*origin)
    far = FAR+.6  # cover the far corners of the rectified view
    distance = np.full(len(rays), far)
    # Sky, earth, rock, chassis. These are surface paints for light synthesis.
    paint = np.zeros(len(rays), dtype=np.uint8)
    light = np.ones(len(rays))
    materials = {}
    cast = world.world.rayTestClosest
    visible = BitMask32.bit(0)  # includes self-occlusion by the legs
    ends = origin+far*rays
    def trace(indices):
        for i, end in zip(indices, ends[indices].tolist()):
            hit = cast(start, Point3(*end), visible)
            if hit.hasHit():
                name = hit.getNode().getName()
                if name not in materials:
                    materials[name] = 2 if name.startswith(('rock','loose')) else 1 if name.startswith(('land','ground')) else 3
                paint[i] = materials[name]
                distance[i] = max(.001, far*hit.getHitFraction())
                n = hit.getHitNormal()
                light[i] = .72+.28*max(0., -.4*n.x-.3*n.y+.86*n.z)
    trace(_GRID)
    depths = distance[_CORNERS]
    paints = paint[_CORNERS]
    smooth = (paints==paints[0]).all(axis=0) & (np.ptp(depths,axis=0)<.32*depths.min(axis=0))
    trace(np.flatnonzero(~smooth & _UNSAMPLED))
    light[smooth] = (_WEIGHTS*light[_CORNERS]).sum(axis=0)[smooth]
    distance[smooth] = 1/(_WEIGHTS/depths).sum(axis=0)[smooth]
    paint[smooth] = paints[0,smooth]
    p = origin + rays*distance[:, None]
    x,y,z = p.T
    # Continuous surface grain registers in both cameras at the same physical point.
    grain = 1+.13*np.sin(39*x+23*y+11*z)*np.sin(19*y-27*x)+.11*np.cos(15*x-22*y+31*z)
    palette = np.array([[150,175,200],[109,119,83],[126,113,94],[47,81,86]])
    rgb = palette[paint]*np.where(paint==0, 1., grain*light)[:, None]
    # The visible goal post has the same box and pose as the Studio marker.
    centre = world.target+[0.,0.,.42]
    half = np.array([.035,.035,.65])
    direction = np.where(abs(rays)<1e-10, 1e-10, rays)
    a, b = (centre-half-origin)/direction, (centre+half-origin)/direction
    entry = np.maximum(np.minimum(a,b).max(axis=1), 0.)
    exit_depth = np.maximum(a,b).min(axis=1)
    seen = (exit_depth>entry) & (entry<distance)
    rgb[seen] = [247,147,29]
    return np.clip(rgb,0,255).astype(np.uint8).reshape(HEIGHT, WIDTH, 3)


def capture(world):
    rotation = world.d.xmat[0].reshape(3,3)
    body = world.d.qpos[:3]
    return perceive(photograph(world, LEFT, body, rotation),
                    photograph(world, RIGHT_EYE, body, rotation), world.imu.up)
