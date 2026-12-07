"""Learnable local navigation branch packed into the existing three command columns."""
import numpy as np
from demonstrations import KNEES, PATTERNS

# Read four maneuver preferences from the existing knee decisions. A matching
# six-knee pattern gives its maneuver a high logit without adding actor weights.
MANEUVERS=('walk','jump','left','right')
MANEUVER_READOUT=np.vstack((np.zeros(6),*[np.sign(PATTERNS[k]) for k in MANEUVERS[1:]])).astype(np.float32)/3.


def maneuver_probabilities(xp,knees,bias):
    logits=knees@xp.asarray(MANEUVER_READOUT).T+bias
    odds=xp.exp(logits-logits.max(axis=-1,keepdims=True))
    return odds/odds.sum(axis=-1,keepdims=True)

VERSION = 'local_intent_v3'
JOINT_SCALE=3.
ROWS = 24  # 8 x 6 inputs, 6 biases, 6 x 3 outputs = 72 parameters
GAIT_VERSION = 'free_legs_contact_v1'
TIMING_ROWS = slice(ROWS, ROWS + 18)  # three rows x three navigation columns per leg


def timing_features(phases, contacts, radial_tilt, joints):
    angles = 2*np.pi*phases
    other_contacts = (contacts.sum()-contacts)/5.
    return np.column_stack((np.ones(6), contacts, other_contacts, np.sin(angles),
                            np.cos(angles), radial_tilt, joints.reshape(6,3)))


def leg_phase_rates(weights, phases, contacts, radial_tilt, joints):
    features = timing_features(phases, contacts, radial_tilt, joints)
    # A linear output with saturation allows an exact hold, including under noisy input.
    return np.clip(1. + 4.*np.sum(weights*features, axis=1), 0., 2.)


def features(obs):
    """Goal, measured closing velocity and local stereo evidence, all in body axes."""
    goal = obs[61:63]  # displacement / 8 m, body +X forward, +Y left
    gx, gy = goal / max(.14, np.hypot(*goal))
    bearing = np.arctan2(gy,gx)/np.pi
    closing = np.clip(obs[3]*gx + obs[4]*gy, -1., 1.)
    x, y = obs[57:59]
    rock = obs[60] == 1 and 0 < x < 1.25 and abs(y) < .5
    near = np.clip((1.25-x)/.5, 0., 1.) if rock else 0.
    side = near*y/max(.20, np.hypot(x,y)) if rock else 0.
    moving = float(np.clip(obs[64]-1., -1., 1.))
    side = (1.-abs(moving))*side + moving
    left, centre, right = obs[54:57]
    expected = -2*obs[9]  # downward clearance and sector heights on the same scale
    flank_errors = [abs(v-expected) for v in (left,right) if v> -3.99]
    relief = 0.
    if flank_errors:
        # A missing central return with a visible flank can be a drop. Reject
        # uniformly missing views and continuous surfaces at the same height.
        relief = .8 if centre<=-3.99 else np.clip((abs(centre-expected)-min(flank_errors)-.55)/.6,0.,1.)
    return np.array([gx,bearing,closing,max(near,relief,abs(moving)),side,left/4,centre/4,right/4],dtype=np.float32)


def initialise(skip, deep, bias):
    """Initialise only the navigation columns; joints and both main layers are preserved."""
    skip *= .035
    deep *= .035
    bias *= .035
    first = np.zeros((8,6),dtype=np.float32)
    first[0,0] = first[1,1] = 2.2
    first[2,2] = first[3,3] = first[4,4] = 1.
    first[5,5],first[7,5] = 1.,-1.
    params = skip[:ROWS]
    params[:16] = first.reshape(16,3)
    params[16:18] = 0.
    params[16,0] = -1.
    bias[0] += .85
    params[18:] = 0.
    params[18,0] = 1.0  # forward when facing the goal
    params[19,2] = 2.5  # yaw towards a goal to either side or behind
    params[19,1] = .35
    params[21,0] = -.8  # shorten forward stride while evading a threat
    params[22,1] = -1.8  # step away from the threatened side


def activations(xp, shared, hidden, skip, deep, bias, inputs):
    """The three navigation outputs sum shared context and six trainable decisions."""
    nav = skip[:, -3:]
    params = nav[:ROWS]
    local = xp.tanh(inputs @ params[:16].reshape(8,6) + params[16:18].reshape(6))
    out = shared @ skip + hidden @ deep + bias
    # The two branches learn at very different scales (896 vs six inputs).
    # Keep body context from drowning out the goal and stereo branch.
    context = (shared[..., ROWS:] @ nav[ROWS:] + hidden @ deep[..., -3:]) / 3.
    residual = xp.tanh(context)
    authority = .35 + inputs[..., 3:4]
    out[..., -3:] = local @ params[18:] + bias[-3:] + authority * residual
    result=xp.tanh(out)
    joints=out[..., :-3]
    result[..., :-3]=joints/(JOINT_SCALE+xp.abs(joints))
    return result, local, authority * (1. - residual**2) / 3.


def commands(xp, shared, hidden, skip, deep, bias, inputs):
    out,_,_=activations(xp,shared,hidden,skip,deep,bias,inputs)
    # Strafe stays available even when the camera detects no rock.
    return out
