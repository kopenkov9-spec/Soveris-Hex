"""Analytical capability library. Every function below constructs weights once.

Domains and formulae intentionally describe bounded engineering primitives, not
general reasoning, causal discovery or emergent intelligence.
"""
from pathlib import Path
import json
from .neural import Circuit, Network

SENSOR_NAMES = ['goal_x', 'goal_y', 'velocity_x', 'velocity_y', 'clearance_front',
                'clearance_left', 'clearance_right', 'upright', 'support', 'slip',
                'effort', 'vision_confidence', 'cue', 'outcome', 'payload', 'joint_margin', 'cue_valid']


def build_library():
    result = []

    def add(name, c, out, ports, formula, *, state=(), period=1, group='cognitive', domain=None):
        spec = c.pack(name, out, state, description=name.replace('_', ' '), formula=formula, domain=domain)
        spec.update(ports=[list(p) for p in ports], period=period, ttl=max(.3, period*.06), group=group)
        result.append(spec)

    def obs(*indices): return [('sensor', i) for i in indices]
    c=Circuit(2, 2)
    add('change', c, [c.affine((c.abs(c.sub(0,2)), .5), (c.abs(c.sub(1,3)), .5))],
        obs(2,3), '(|vx-vx_prev|+|vy-vy_prev|)/2', state=[0,1])
    c=Circuit(4)
    error=c.affine((c.abs(c.sub(0,2)), .5), (c.abs(c.sub(1,3)), .5))
    add('similarity', c, [c.unit(error,-1,1)], obs(2,3)+[('prediction',0),('prediction',1)], 'clip(1-L1(observed-predicted)/2,0,1)')
    c=Circuit(2)
    add('difference', c, [c.sub(0,1),c.abs(c.sub(0,1))],obs(5,6),'left-right; |left-right|')
    c=Circuit(2)
    add('spatial',c,[c.signed(0,2),c.signed(1,2)],obs(0,1),'componentwise clip(2*body_frame_goal,-1,1)')
    c=Circuit(2)
    add('distance',c,[c.add(c.abs(0),c.abs(1))],obs(0,1),'L1 distance in normalized goal coordinates; not Euclidean range')
    c=Circuit(2)
    add('direction',c,[c.signed(0,4),c.signed(1,4)], [('spatial',0),('spatial',1)],'saturating body-frame goal direction')
    c=Circuit(2,2)
    v=[c.affine((i,.4),(2+i,.6)) for i in range(2)]
    add('motion',c,v,obs(2,3),'v_t=.4*v_measured+.6*v_previous',state=v)
    c=Circuit(1,1)
    high=c.step(0,.5); pulse=c.unit(c.sub(1,high))
    add('sequence',c,[pulse],obs(12),'falling edge of cue >= .5; recurrent two-state recognizer',state=[high])
    c=Circuit(2,1)
    gate=c.unit(1); mem=c.add(c.mul(gate,0),c.mul(c.affine((gate,-1),bias=1),2))
    add('short_memory',c,[mem],obs(12,16),'m = gate*cue+(1-gate)*m; externally gated sample/hold',state=[mem])
    c=Circuit(2,2)
    keyp=c.unit(0); keyn=c.unit(0,-1)
    mp=c.affine((2,.95),(c.mul(keyp,1),.05)); mn=c.affine((3,.95),(c.mul(keyn,1),.05))
    add('associative',c,[c.sub(mp,mn)],obs(12,13),'two-key exponentially decayed cue/outcome association; no semantic memory',state=[mp,mn])
    c=Circuit(1,1)
    acc=c.add(0,1); reset=c.step(acc,1); clock=c.sub(acc,reset)
    add('temporal',c,[clock,reset],[('clock',0)],'phase=(previous+dt) mod 1 for dt in [0,1]',state=[clock],domain=[[0,1]])
    c=Circuit(2,1)
    corr=c.affine((2,.9),(c.mul(0,1),.1))
    add('correlation',c,[corr],obs(2)+[('coordination',0)],'exponential uncentered cross-moment E[vx*command]; not Pearson coefficient',state=[corr])
    c=Circuit(2,2)
    hypothesis=c.affine((3,.9),(c.mul(2,1),.1))
    add('causal_hypothesis',c,[hypothesis],[('coordination',0)]+obs(13),'lagged intervention/outcome association only; confounding is not resolved',state=[0,hypothesis],period=2)
    c=Circuit(2,2)
    pred=[c.signed(c.affine((i,1.5),(2+i,-.5))) for i in range(2)]
    add('prediction',c,pred,[('motion',0),('motion',1)],'one-step constant-acceleration extrapolation clip(1.5*v-.5*v_prev)',state=[0,1])
    c=Circuit(2)
    add('anomaly',c,[c.unit(c.affine((0,2),(1,1),bias=-.25))],[('change',0),('prediction_error',0)],'clip(2*change+forecast_error-.25,0,1)')
    c=Circuit(3)
    add('uncertainty',c,[c.unit(c.affine((0,-.6),(1,.2),(2,.2),bias=.6))],obs(11)+[('anomaly',0),('conflict',0)],'clip(.6*(1-vision_confidence)+.2*anomaly+.2*conflict)')
    c=Circuit(5)
    add('curiosity',c,[c.unit(c.affine((0,.6),(1,.4),(2,-.8),(3,.1),(4,.05)))],[('change',0),('uncertainty',0),('risk',0),('sequence',0),('temporal',0)],'clip(.6*novelty+.4*uncertainty-.8*risk+.1*cue_transition+.05*clock_phase)')
    c=Circuit(4)
    add('risk',c,[c.unit(c.affine((0,-.5),(1,-.3),(2,-.2),(3,.4),bias=1))],obs(4,7,8,9),'clip(.5*(1-front)+.3*(1-up)+.2*(1-support)+.4*slip)')
    c=Circuit(2)
    add('benefit',c,[c.signed(c.affine((0,.7),(1,.3)))],obs(13)+[('correlation',0)],'.7*measured_outcome+.3*command_motion_crossmoment')
    c=Circuit(3)
    add('efficiency',c,[c.signed(c.affine((c.abs(0),.5),(c.abs(1),.5),(2,-.3)))],obs(2,3,10),'(|vx|+|vy|)/2-.3*normalized_effort; engineering proxy, no energy budget')
    c=Circuit(3)
    add('resources',c,[c.unit(c.affine((0,-.4),(1,.4),(2,.2),bias=.4))], [('load',0),('risk',0),('anomaly',0)],'neural activation priority clip(.4-.4*compute_load+.4*risk+.2*anomaly)',period=2)
    c=Circuit(2)
    add('conflict',c,[c.unit(c.mul(c.unit(0),c.unit(1)))],[('risk',0),('benefit',0)],'positive benefit and risk coactivation')
    c=Circuit(3)
    add('priority',c,[c.unit(c.affine((0,.6),(1,.2),(2,.2)))],[('risk',0),('resources',0),('curiosity',0)],'.6*risk+.2*resource_priority+.2*curiosity')
    c=Circuit(3)
    wins=[]
    for i in range(3):
        # Stable ties prefer the first proposal. This is encoded in biases.
        gates=[c.step(c.affine((i,1),(j,-1),bias=(j-i)*1e-5)) for j in range(3) if j!=i]
        wins.append(c.mul(gates[0],gates[1]))
    add('alternatives',c,wins,[('planning',i) for i in range(3)],'pairwise threshold competition; one-hot maximum with deterministic tie biases',period=2)
    c=Circuit(6)
    add('actions',c,[c.signed(0),c.const(1),c.const(-1),c.unit(c.affine((3,-.6),(4,.2),(5,.1),bias=.9)),
                     c.abs(0),c.signed(c.affine((1,1),(2,.2))),c.signed(c.affine((1,-1),(2,-.2)))],
        [('direction',0),('direction',1),('difference',0),('risk',0),('curiosity',0),('priority',0)],
        'cardinal proposals forward/backward, left, right; alignment is the goal-direction projection, independent of signed actuator value')
    c=Circuit(9)
    scores=[c.affine((0,1),(3,.4),(c.mul(6,3),.2),(7,-1.6)),
            c.affine((1,.6),(4,.6),(c.mul(6,4),.2),(8,.25),bias=-.15),
            c.affine((2,.6),(5,.6),(c.mul(6,5),.2),(8,-.25),bias=-.15)]
    add('planning',c,scores,[('actions',4),('actions',5),('actions',6)]+obs(4,5,6)+[('long_term',0),('risk',0),('short_memory',0)],
        'depth-1 action scores from goal projection, visible clearance and discounted outcome trace; no hidden map search',period=3)
    c=Circuit(3,1)
    value=c.signed(c.affine((3,.9),(0,.06),(1,.02),(2,.02)))
    add('long_term',c,[value],[('benefit',0),('associative',0),('causal_hypothesis',0)],'discounted outcome/association trace, time constant depends on activation rate',state=[value],period=5)
    c=Circuit(3)
    add('suppression',c,[c.unit(c.affine((0,-.4),(1,-.3),(2,-.2),bias=1))],[('prediction_error',0),('conflict',0),('anomaly',0)],'clip(1-.4*error-.3*conflict-.2*anomaly)')
    c=Circuit(9,2)
    gain=c.mul(c.mul(6,7),8)
    x=c.mul(c.mul(0,3),gain)
    y=c.mul(c.add(c.mul(1,4),c.mul(2,5)),gain)
    v=[c.signed(c.affine((x,.65),(9,.35))),c.signed(c.affine((y,.65),(10,.35)))]
    add('coordination',c,v,[('alternatives',0),('alternatives',1),('alternatives',2),('actions',0),('actions',1),('actions',2),('actions',3),('suppression',0),('metacognition',0)],
        'distributed proposal readout; u=.65*selected_proposal*stride*suppression*reliability+.35*u_prev',state=v)
    c=Circuit(2)
    add('outcome',c,[c.signed(c.affine((0,.8),(1,.2)))],obs(13)+[('efficiency',0)],'.8*measured_outcome+.2*efficiency')
    c=Circuit(4,2)
    e=c.affine((c.abs(c.sub(0,4)),.5),(c.abs(c.sub(1,5)),.5))
    add('prediction_error',c,[e],obs(2,3)+[('prediction',0),('prediction',1)],'L1 error against forecast stored at previous activation',state=[2,3])
    c=Circuit(4)
    add('metacognition',c,[c.unit(c.affine((0,.5),(1,-.25),(2,.25),(3,.1),bias=.25))],
        obs(11)+[('uncertainty',0),('similarity',0),('outcome',0)],'bounded signal reliability score; not self-awareness')

    # Replaceable body-specific layer. It does not contaminate the generic sensor protocol.
    c=Circuit(4)
    add('body_model',c,[c.unit(c.affine((0,.4),(1,.35),(2,.25),(3,-.25)))],obs(7,8,15,14),
        '.4*upright+.35*support+.25*joint_margin-.25*payload; local feasibility proxy',group='body')
    for leg in range(6):
        c=Circuit(9,1)
        contact=c.step(0,.5); support=c.mul(contact,c.unit(1))
        slip=c.mul(contact,c.unit(2,3)); loss=c.unit(c.sub(9,support))
        margin=c.unit(3); neighbor=c.affine((4,.5),(5,.5))
        correction=c.signed(c.affine((loss,1),(slip,.5),(neighbor,-.2)))
        outs=[contact,support,c.unit(1),slip,margin,c.signed(6),loss,c.unit(c.affine((loss,1),(7,1),(margin,-1),bias=.25)),correction]
        add(f'leg_{leg}',c,outs,[(f'limb_{leg}',i) for i in range(4)]+[(f'leg_{(leg-1)%6}',1),(f'leg_{(leg+1)%6}',1)]+[(f'limb_{leg}',i) for i in range(4,7)],
            'contact, loaded support, load, slip, joint margin, local tilt, support loss, reposition demand, correction; neighbor support inhibits unnecessary correction',state=[support],group='peripheral')
        c=Circuit(4)
        reflex=c.signed(c.affine((0,-.2),(1,-.3),(2,.3),(3,.2)))
        add(f'reflex_{leg}',c,[reflex],[(f'leg_{leg}',6),(f'leg_{leg}',3),(f'leg_{leg}',4),(f'leg_{leg}',1)],
            'bounded phase correction -.2*support_loss-.3*slip+.3*joint_margin+.2*support; added to learned phase rate',group='reflex')
    return result


def reception_spec():
    c=Circuit(3)
    gain=c.unit(c.affine((0,1),(1,-.25),(2,-1)))
    return c.pack('reception', [gain], formula='clip(confidence-.25*uncertainty-age/TTL,0,1)',domain=[[0,1]]*3)


def export_library(directory):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    specs=build_library()
    for spec in specs: Network(spec).export(directory/(spec['name']+'.json'))
    Network(reception_spec()).export(directory/'reception.json')
    (directory/'manifest.json').write_text(json.dumps({'version':1,'modules':[s['name'] for s in specs]},indent=2),encoding='utf-8')
    return specs


def load_library(directory):
    directory=Path(directory)
    names=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))['modules']
    if len(names)>128 or any(not name.replace('_','').isalnum() for name in names): raise ValueError('Invalid module manifest')
    return [Network.load(directory/(name+'.json')).spec for name in names]
