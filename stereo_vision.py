"""Calibrated stereo geometry and image-only perception, in body coordinates."""
from dataclasses import dataclass
import numpy as np


WIDTH, HEIGHT = 64, 40
FOCAL = (WIDTH / 2) / np.tan(np.deg2rad(78 / 2))
BASELINE = .12
CENTRE = np.array([.19, 0., .065])
PITCH = np.deg2rad(14.)
FORWARD = np.array([np.cos(PITCH), 0., -np.sin(PITCH)])
RIGHT = np.array([0., -1., 0.])
DOWN = np.cross(FORWARD, RIGHT)
CX, CY = (WIDTH - 1) / 2, (HEIGHT - 1) / 2
V, U = np.indices((HEIGHT, WIDTH))
RECT_RAYS = FORWARD + ((U-CX)/FOCAL)[..., None]*RIGHT + ((V-CY)/FOCAL)[..., None]*DOWN
NEAR, FAR = .28, 4.
CAPTURE_INTERVAL = 10  # 5 synchronous pairs per simulated second at 50 Hz.


class Eye:
    def __init__(self, side):
        # side = -1 for the left eye. The views converge around their shared down axis.
        yaw = np.deg2rad(-side * 5.)
        f = np.cos(yaw)*FORWARD + np.sin(yaw)*RIGHT
        r = np.cos(yaw)*RIGHT - np.sin(yaw)*FORWARD
        self.origin = CENTRE + side*BASELINE/2*RIGHT
        self.rays = (f + ((U-CX)/FOCAL)[..., None]*r + ((V-CY)/FOCAL)[..., None]*DOWN).reshape(-1, 3)
        # Inverse warp: for each rectified pixel, project its ray into the native camera.
        x = CX + FOCAL*(RECT_RAYS @ r)/(RECT_RAYS @ f)
        y = CY + FOCAL*(RECT_RAYS @ DOWN)/(RECT_RAYS @ f)
        self.valid = (x >= 0) & (x < WIDTH-1) & (y >= 0) & (y < HEIGHT-1)
        self.x = np.clip(np.floor(x).astype(int), 0, WIDTH-2)
        self.y = np.clip(np.floor(y).astype(int), 0, HEIGHT-2)
        self.dx = (x-self.x)[..., None]
        self.dy = (y-self.y)[..., None]

    def rectify(self, rgb):
        x, y, dx, dy = self.x, self.y, self.dx, self.dy
        top = (1-dx)*rgb[y, x] + dx*rgb[y, x+1]
        bottom = (1-dx)*rgb[y+1, x] + dx*rgb[y+1, x+1]
        return np.where(self.valid[..., None], (1-dy)*top+dy*bottom, 0).astype(np.uint8)


LEFT, RIGHT_EYE = Eye(-1), Eye(1)


def window_sum(a):
    # Integral image, 5x5 sum. Only the interior has a complete matching window.
    integral = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    out = np.zeros(a.shape, dtype=np.float32)
    out[2:-2, 2:-2] = integral[5:, 5:] - integral[:-5, 5:] - integral[5:, :-5] + integral[:-5, :-5]
    return out


def match_disparity(left, right):
    """Horizontal block matching on rectified RGB. Zero means no trustworthy match."""
    weights = np.array([.30, .59, .11], dtype=np.float32)
    a, b = left @ weights, right @ weights
    max_d = int(np.ceil(FOCAL*BASELINE/NEAR))+1
    costs = np.full((max_d+1, HEIGHT, WIDTH), 1e5, dtype=np.float32)
    reverse = np.full_like(costs, 1e5)
    for d in range(max_d+1):
        end = WIDTH-d
        valid = np.zeros((HEIGHT, WIDTH), dtype=bool)
        valid[:, d:] = LEFT.valid[:, d:] & RIGHT_EYE.valid[:, :end]
        diff = np.zeros_like(a)
        diff[:, d:] = np.abs(a[:, d:]-b[:, :end])
        costs[d] = np.where(window_sum(valid)==25, window_sum(diff)/25, 1e5)
        reverse[d, :, :end] = costs[d, :, d:]
    best = costs.argmin(axis=0)
    error = costs[best, V, U]
    competitor = np.min(np.where(abs(np.arange(max_d+1)[:, None, None]-best)>1, costs, 1e5), axis=0)
    back = reverse.argmin(axis=0)[V, np.maximum(0, U-best)]
    before = costs[np.maximum(0, best-1), V, U]
    after = costs[np.minimum(max_d, best+1), V, U]
    offset = np.clip(.5*(before-after)/np.maximum(before+after-2*error, .001), -.5, .5)
    disparity = best+offset
    variance = window_sum(a*a)/25 - (window_sum(a)/25)**2
    valid = ((best>0) & (best<max_d) & (variance>7) & (error<22) &
             (competitor>error*1.12+.8) & (abs(best-back)<=1) &
             (disparity>=FOCAL*BASELINE/FAR) & (disparity<=FOCAL*BASELINE/NEAR))
    return np.where(valid, disparity, 0.)


def appearance(rgb):
    # Colour/contrast cues for the visible orange beacon and warm grey stone.
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    marker = (r>100) & (r>1.35*g) & (g>1.65*b)
    stone = (r>45) & (r-g>=5) & (g-b>=6) & (r<1.23*g) & ~marker
    return np.where(marker, 2, np.where(stone, 1, 0))


def components(mask):
    """Connected image regions, without an external vision runtime."""
    pending = set(zip(*np.nonzero(mask)))
    while pending:
        pixels = [pending.pop()]
        for y, x in pixels:
            for neighbour in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                if neighbour in pending:
                    pending.remove(neighbour)
                    pixels.append(neighbour)
        if len(pixels)>=3:
            yield np.asarray(pixels).T


@dataclass
class Detection:
    kind: int  # 1 = stone-like obstacle, 2 = orange goal beacon
    xyz: np.ndarray  # visible surface, metres from the robot body origin


@dataclass
class StereoFrame:
    left: np.ndarray
    right: np.ndarray
    features: np.ndarray
    objects: list


class RockMotion:
    """Estimate a crossing or approaching rock from consecutive stereo detections."""
    def __init__(self):
        self.previous = np.empty((0, 3))
        self.position = None

    def update(self, objects, position, rotation, dt):
        rocks = np.asarray([obj.xyz for obj in objects if obj.kind == 1]).reshape(-1, 3)
        # Register camera measurements using the same body localization as the goal.
        previous, old_position = self.previous, self.position
        self.previous = rocks @ rotation.T + position
        self.position = position.copy()
        if not len(rocks) or not len(previous) or not 0 < dt <= .30:
            return 0.

        previous_body = (previous - position) @ rotation
        offsets = rocks[:, None, :] - previous_body
        errors = np.linalg.norm(offsets, axis=2)
        ego_velocity = ((position - old_position) @ rotation)[:2] / dt
        strongest = 0.
        for i, j in enumerate(np.argmin(errors, axis=1)):
            # Require reciprocal matches and reject large frame-to-frame jumps.
            if errors[:, j].argmin() != i or errors[i, j] > 3.5 * dt:
                continue
            velocity = offsets[i, j, :2] / dt
            if np.linalg.norm(velocity) < .30:
                continue
            relative = velocity - ego_velocity
            xy = rocks[i, :2]
            t = -np.dot(xy, relative) / max(.01, np.dot(relative, relative))
            if not 0 < t < 1.30:
                continue
            closest = xy + t * relative
            miss = np.linalg.norm(closest)
            if miss >= .55:
                continue
            risk = min(1., (.55 - miss) / .25, (1.30 - t) / .55)
            side = closest[1] if abs(closest[1]) > .07 else xy[1]
            if risk > abs(strongest):
                strongest = risk if side >= 0 else -risk
        return strongest


def perceive(left_rgb, right_rgb, up):
    """All policy evidence comes from the two native images and the IMU up vector."""
    left, right = LEFT.rectify(left_rgb), RIGHT_EYE.rectify(right_rgb)
    d = match_disparity(left, right)
    valid = d>0
    xyz = LEFT.origin + RECT_RAYS*(FOCAL*BASELINE/np.where(valid, d, 1.))[..., None]
    labels, other_labels = appearance(left), appearance(right)
    other_x = np.clip(np.rint(U-d).astype(int), 0, WIDTH-1)
    verified = valid & (labels==other_labels[V, other_x])
    objects = []
    for kind in (1, 2):
        for ys, xs in components(labels==kind):
            points = xyz[ys, xs][verified[ys, xs]]
            if len(points)>=2:
                objects.append(Detection(kind, np.median(points, axis=0)))
    objects.sort(key=lambda obj: np.linalg.norm(obj.xyz))
    features = np.zeros(7, dtype=np.float32)
    features[:3] = -4
    # Sector order as seen by the robot: left, centre, right.
    # The blue sky and blue-green limbs have different visible colours from the ground.
    terrain = valid & (V>=CY) & (xyz[..., 0]<=1.6) & (labels!=2) & (left[...,1]>left[...,2])
    heights = xyz @ up
    for sector, cols in enumerate(np.array_split(np.arange(WIDTH), 3)):
        values = heights[:, cols][terrain[:, cols]]
        if len(values)>=3:
            features[sector] = 6*np.percentile(values, 70)
    if objects:
        features[3:6] = objects[0].xyz
        features[6] = objects[0].kind
    return StereoFrame(left, right, np.clip(features, -4, 4), objects)
