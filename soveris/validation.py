"""Independent numerical oracles and falsification experiments (never imported by control)."""
import copy
import json
import time
import zlib
from pathlib import Path
import numpy as np
from .library import build_library, export_library, reception_spec
from .neural import Network


def reference(name,x,s):
    """Ordinary arithmetic reference, intentionally independent of the neural graph authoring DSL."""
    u=lambda v:np.clip(v,0,1)
    b=lambda v:np.clip(v,-1,1)
    out=None;state=[]
    if name=='change':out=[np.abs(x-s).mean()];state=x
    elif name=='similarity':out=[u(1-np.abs(x[:2]-x[2:]).mean())]
    elif name=='difference':out=[x[0]-x[1],abs(x[0]-x[1])]
    elif name=='spatial':out=b(2*x)
    elif name=='distance':out=[np.abs(x).sum()]
    elif name=='direction':out=b(4*x)
    elif name=='motion':out=.4*x+.6*s;state=out
    elif name=='sequence':out=[u(s[0]-float(x[0]>=.5))];state=[float(x[0]>=.5)]
    elif name=='short_memory':out=[u(x[1])*x[0]+(1-u(x[1]))*s[0]];state=out
    elif name=='associative':
        state=[.95*s[0]+.05*u(x[0])*x[1],.95*s[1]+.05*u(-x[0])*x[1]];out=[state[0]-state[1]]
    elif name=='temporal':
        t=x[0]+s[0];r=float(t>=1);out=[t-r,r];state=[t-r]
    elif name=='correlation':out=[.9*s[0]+.1*x[0]*x[1]];state=out
    elif name=='causal_hypothesis':out=[.9*s[1]+.1*s[0]*x[1]];state=[x[0],out[0]]
    elif name=='prediction':out=b(1.5*x-.5*s);state=x
    elif name=='anomaly':out=[u(2*x[0]+x[1]-.25)]
    elif name=='uncertainty':out=[u(.6-.6*x[0]+.2*x[1]+.2*x[2])]
    elif name=='curiosity':out=[u(.6*x[0]+.4*x[1]-.8*x[2]+.1*x[3]+.05*x[4])]
    elif name=='risk':out=[u(1-.5*x[0]-.3*x[1]-.2*x[2]+.4*x[3])]
    elif name=='benefit':out=[b(.7*x[0]+.3*x[1])]
    elif name=='efficiency':out=[b(.5*abs(x[0])+.5*abs(x[1])-.3*x[2])]
    elif name=='resources':out=[u(.4-.4*x[0]+.4*x[1]+.2*x[2])]
    elif name=='conflict':out=[u(x[0])*u(x[1])]
    elif name=='priority':out=[u(.6*x[0]+.2*x[1]+.2*x[2])]
    elif name=='alternatives':
        scores=x+np.array([3,2,1])*1e-5
        out=np.zeros(3);out[np.argmax(scores)]=1
    elif name=='actions':out=[b(x[0]),1,-1,u(.9-.6*x[3]+.2*x[4]+.1*x[5]),abs(x[0]),b(x[1]+.2*x[2]),b(-x[1]-.2*x[2])]
    elif name=='planning':out=[x[0]+.4*x[3]+.2*x[6]*x[3]-1.6*x[7],.6*x[1]+.6*x[4]+.2*x[6]*x[4]+.25*x[8]-.15,.6*x[2]+.6*x[5]+.2*x[6]*x[5]-.25*x[8]-.15]
    elif name=='long_term':out=[b(.9*s[0]+.06*x[0]+.02*x[1]+.02*x[2])];state=out
    elif name=='suppression':out=[u(1-.4*x[0]-.3*x[1]-.2*x[2])]
    elif name=='coordination':
        out=b(.65*np.array([x[0]*x[3],x[1]*x[4]+x[2]*x[5]])*np.prod(x[6:9])+.35*s);state=out
    elif name=='outcome':out=[b(.8*x[0]+.2*x[1])]
    elif name=='prediction_error':out=[np.abs(x[:2]-s).mean()];state=x[2:4]
    elif name=='metacognition':out=[u(.25+.5*x[0]-.25*x[1]+.25*x[2]+.1*x[3])]
    elif name=='body_model':out=[u(.4*x[0]+.35*x[1]+.25*x[2]-.25*x[3])]
    elif name.startswith('leg_'):
        contact=float(x[0]>=.5);support=contact*u(x[1]);slip=contact*u(3*x[2]);loss=u(s[0]-support)
        margin=u(x[3]);neighbor=(x[4]+x[5])/2
        out=[contact,support,u(x[1]),slip,margin,b(x[6]),loss,u(loss+x[7]-margin+.25),b(loss+.5*slip-.2*neighbor)]
        state=[support]
    elif name.startswith('reflex_'):out=[b(-.2*x[0]-.3*x[1]+.3*x[2]+.2*x[3])]
    elif name=='reception':out=[u(x[0]-.25*x[1]-x[2])]
    else:raise KeyError(name)
    return np.asarray(out,float),np.asarray(state,float)


def cases(spec,seed=421,count=36):
    rng=np.random.default_rng(seed);bounds=np.asarray(spec['domain'])
    tests=[bounds[:,0],bounds[:,1],bounds.mean(axis=1),np.zeros(spec['inputs'])]
    tests+=list(rng.uniform(bounds[:,0],bounds[:,1],(count,spec['inputs'])))
    return tests


def verify_agents(export_to=None):
    report=[]
    for spec in [*build_library(),reception_spec()]:
        net=Network(spec);state=np.zeros(net.nstate);max_error=0.;fixtures=[]
        for x in cases(spec):
            expected,next_state=reference(spec['name'],np.asarray(x),state)
            actual=net(x)
            error=max(float(np.max(abs(actual-expected))),float(np.max(abs(net.state-next_state),initial=0)))
            if error>2e-5:raise AssertionError(f"{spec['name']}: {error}; {actual} != {expected}")
            if len(fixtures)<4:fixtures.append({'input':x.tolist(),'initial_state':state.tolist(),'output':expected.tolist(),'next_state':next_state.tolist(),'atol':2e-5})
            max_error=max(max_error,error);state=next_state
        spec['tests']=fixtures
        if export_to:Network(spec).export(Path(export_to)/(spec['name']+'.json'))
        controls={}
        for kind in ('zero','random','shuffle'):
            control=net.altered(kind);state=np.zeros(net.nstate);failures=0;worst=0.
            for x in cases(spec):
                expected,state=reference(spec['name'],np.asarray(x),state)
                try:error=float(np.max(abs(control(x)-expected)))
                except (ValueError,FloatingPointError):error=1e30
                failures+=error>2e-5;worst=max(worst,error)
            controls[kind]={'failed_vectors':int(failures),'tested_vectors':len(cases(spec)),'max_error':worst}
        report.append({'agent':spec['name'],'parameters':net.parameters,'max_error':max_error,'vectors':len(cases(spec)),'controls':controls})
    return report


def quantization_report():
    reports={}
    specs=build_library()
    for format in ('fp32','fp16','int8','int4','binary','ternary'):
        total=0;max_error=0.;failures=0;flat_bytes=bytearray()
        for spec in specs:
            changed=copy.deepcopy(spec)
            flat=np.array([v for n in spec['nodes'] for v in [*n['weights'],n['bias']]],np.float32)
            if format=='fp32':values=flat;encoded=flat.tobytes()
            elif format=='fp16':values=flat.astype(np.float16).astype(np.float32);encoded=flat.astype(np.float16).tobytes()
            else:
                scale=max(float(np.max(abs(flat))),1e-9)
                levels={'int8':127,'int4':7,'binary':1,'ternary':1}[format]
                q=np.round(flat/scale*levels)
                if format=='binary':q=np.where(flat>=0,1,-1)
                values=q*scale/levels
                # Size estimates include one FP32 scale per module; packed INT4/binary are not firmware artifacts.
                size=int(np.ceil(len(flat)*{'int8':8,'int4':4,'binary':1,'ternary':2}[format]/8))+4
                encoded=q.astype(np.int8).tobytes();total+=size
            if format in ('fp32','fp16'):total+=len(encoded)
            flat_bytes.extend(encoded)
            offset=0
            for node in changed['nodes']:
                n=len(node['weights']);node['weights']=values[offset:offset+n].tolist();node['bias']=float(values[offset+n]);offset+=n+1
            original=Network(spec);quantized=Network(changed)
            for x in cases(spec,count=12):
                try:error=float(np.max(abs(original(x)-quantized(x))))
                except (FloatingPointError,ValueError):error=1e30
                max_error=max(error,max_error);failures+=error>2e-5
        reports[format]={'estimated_coefficient_bytes':total,'max_output_error':max_error,'vectors_changed_beyond_2e5':int(failures),
                         'zlib_storage_bytes':len(zlib.compress(flat_bytes,9)),'firmware_validated':False}
    return reports


def run(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    directory=Path(__file__).parent/'agents';export_library(directory)
    report={'agents':verify_agents(directory),'quantization':quantization_report(),'adapters':verify_adapters()}
    (output/'agent_validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def verify_adapters():
    from .hexapod_adapter import sensory_spec,intent_spec
    adapters=Path(__file__).parent/'adapters';adapters.mkdir(exist_ok=True)
    net=Network(sensory_spec());fixtures=[]
    rng=np.random.default_rng(814)
    worst=0.
    for i in range(80):
        x=rng.uniform(-1,1,69);x[54:57]=rng.uniform(-4,1,3)
        if i%4==0:x[54:57]=-4
        x[60]=i%3
        valid=x[54:57]>=-3.9
        free=np.clip(1-.5*np.abs(x[54:57]+2*x[9]),0,1)*valid
        risk=float(.5<=x[60]<=1.5 and .05<=x[57]<=1.25 and abs(x[58])<=.45)*np.clip(1-.8*x[57],0,1)
        expected=[np.clip(2*x[61],-1,1),np.clip(2*x[62],-1,1),np.clip(x[3],-1,1),np.clip(x[4],-1,1),
                  min(free[1],1-risk),free[0],free[2],np.clip(x[2],0,1),np.clip(np.sum(x[48:54])/(6*.635148952),0,1),
                  np.clip(x[65],0,1),np.clip(x[66],0,1),np.mean(valid),0,np.clip(x[67],-1,1),np.clip(x[68],0,1),1,0]
        error=float(np.max(abs(net(x)-expected)));worst=max(worst,error)
        if error>2e-5:raise AssertionError(('sensory',error))
        if i<4:fixtures.append({'input':x.tolist(),'initial_state':[],'output':list(map(float,expected)),'next_state':[],'atol':2e-5})
    net.spec['tests']=fixtures;net.export(adapters/'stereo_interpretation.json')
    result={'stereo_interpretation':{'vectors':80,'max_error':worst,'parameters':net.parameters}}
    net=Network(intent_spec());worst=0.;fixtures=[]
    for i in range(80):
        x=np.r_[rng.uniform(-1,1,2),rng.uniform(0,1,2)]
        if i==0:x*=0
        forward=x[0]*x[2];strafe=x[1]*x[2];speed=max(abs(forward),abs(strafe))
        expected=[forward,strafe,np.clip(1.5*strafe,-1,1),speed,0,0,0,float(speed<=.02),1,x[3],0,0,0,0,0,0]
        error=float(np.max(abs(net(x)-expected)));worst=max(worst,error)
        if error>2e-5:raise AssertionError(('intent',error))
        if i<4:fixtures.append({'input':x.tolist(),'initial_state':[],'output':list(map(float,expected)),'next_state':[],'atol':2e-5})
    net.spec['tests']=fixtures;net.export(adapters/'motor_intent.json')
    result['motor_intent']={'vectors':80,'max_error':worst,'parameters':net.parameters}
    return result
