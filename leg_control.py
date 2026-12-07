"""Free-joint, contact-aware leg commands. NumPy only; no physics-engine dependency.

No contacts are pinned/welded. A planted foot is held by ordinary, torque-limited
joint servos trying to maintain its measured world-space touchdown coordinate.
"""
import numpy as np


CONTROL_CONTRACT = 'free_legs_contact_v1'
HIP_OFFSETS=np.array([[.15,.105],[0,.125],[-.15,.105],[.15,-.105],[0,-.125],[-.15,-.105]])


def expand_joint_targets(neutral, action, low, high):
    """An action of -1/+1 reaches the joint's actual configured minimum/maximum.

    Unlike a fixed residual, the action cannot be silently reduced to a few degrees.
    """
    neutral = np.asarray(neutral, dtype=float).reshape(6, 3)
    action = np.clip(np.asarray(action, dtype=float).reshape(6, 3), -1., 1.)
    low = np.asarray(low, dtype=float).reshape(3)
    high = np.asarray(high, dtype=float).reshape(3)
    delta = np.where(action >= 0, high - neutral, neutral - low)
    return np.clip(neutral + action * delta, low, high)


class FootPlant:
    """Support-foot stabilization with an explicit release for voluntary lifting.

    A foot is considered planted ONLY when the physical contact switch agrees and
    the leg is in support. An action can release any planted foot independently.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        # Unlocked anchors carry no positional information. Use finite placeholders
        # because continuous navigation checkpoints serialize the whole physical
        # world as strict JSON (allow_nan=False). NaN here crashes training when
        # the first in-progress checkpoint is written.
        self.anchors = np.zeros((6, 3), dtype=float)
        self.locked = np.zeros(6, dtype=bool)
        self.touch_action=np.zeros((6,3))
        self.release_ticks = np.zeros(6, dtype=np.int32)

    def checkpoint_state(self):
        """JSON-safe snapshot; only locked contact anchors are meaningful."""
        locked = np.asarray(self.locked, dtype=bool)
        anchors = np.asarray(self.anchors, dtype=float)
        if anchors.shape != (6, 3) or locked.shape != (6,):
            raise ValueError('Invalid foot contact anchor dimensions')
        if not np.isfinite(anchors[locked]).all():
            raise FloatingPointError('Non-finite LOCKED foot contact anchor: physics/controller problem')
        # Ignore stale/undefined positions for *unlocked* feet.
        safe_anchors = np.where(locked[:, None], anchors, 0.0)
        return {'anchors': safe_anchors.tolist(),
                'locked': locked.tolist(),
                'touch_action': self.touch_action.tolist(),
                'release_ticks': np.asarray(self.release_ticks, dtype=np.int32).tolist()}

    def targets(self, body_xyz, body_rotation, feet_xyz, contact, phases, action,
                base, ik, low, high, *, enabled=True, standing=False):
        action = np.clip(np.asarray(action, dtype=float).reshape(6, 3), -1, 1)
        base = np.asarray(base, dtype=float).reshape(6, 3)
        result = expand_joint_targets(base,action,low,high)
        if not enabled:
            self.reset()
            return result.ravel()

        body_xyz = np.asarray(body_xyz, dtype=float)
        rotation = np.asarray(body_rotation, dtype=float).reshape(3, 3)
        feet_xyz = np.asarray(feet_xyz, dtype=float).reshape(6, 3)
        support = np.asarray(contact, dtype=bool) & (standing | (np.asarray(phases) < .58))
        for leg in range(6):
            # A learned intentional lift can override the contact anchor. It is
            # not necessary to wait for the clock to schedule the next swing.
            lift = action[leg, 1] > .48 or action[leg, 2] < -.48
            if lift:
                self.release_ticks[leg] = 8
            if self.release_ticks[leg] > 0:
                self.release_ticks[leg] -= 1
                self.locked[leg] = False
            if not support[leg] or lift or self.release_ticks[leg]:
                self.locked[leg] = False
                continue
            if not self.locked[leg]:
                self.anchors[leg] = feet_xyz[leg]
                self.touch_action[leg] = action[leg]
                self.locked[leg] = True
        if self.locked.any():
            local=(self.anchors-body_xyz)@rotation
            local[:,:2]-=HIP_OFFSETS
            anchor_q=ik(local[:,0],local[:,1],local[:,2],navigation=True).reshape(6,3)
            # Touchdown already includes the actor's pose. Apply only subsequent
            # changes, so a constant joint command cannot drag a planted sole.
            change=expand_joint_targets(anchor_q,action,low,high)-expand_joint_targets(anchor_q,self.touch_action,low,high)
            # With no travel command the neutral pose also centres the chassis
            # above its support polygon. A pure world anchor permits body drift.
            feedforward=.8 if standing else .35
            planted=(1.-feedforward)*(anchor_q+change)+feedforward*result
            result[self.locked]=planted[self.locked]
        return np.clip(result,low,high).ravel()
