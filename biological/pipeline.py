"""Bounded per-record pose conversion. Unknown measurements stay unknown."""
import json
import pickle
import numpy as np
from numpy._core import multiarray
from .sources import DATA, sha256


class NumpyOnlyUnpickler(pickle.Unpickler):
    def find_class(self,module,name):
        allowed={('numpy','ndarray'):np.ndarray,('numpy','dtype'):np.dtype,
                 ('numpy.core.multiarray','_reconstruct'):multiarray._reconstruct,
                 ('numpy.core.multiarray','scalar'):multiarray.scalar,
                 ('numpy._core.multiarray','_reconstruct'):multiarray._reconstruct,
                 ('numpy._core.multiarray','scalar'):multiarray.scalar}
        if (module,name) not in allowed: raise pickle.UnpicklingError(f'Unsupported object: {module}.{name}')
        return allowed[module,name]


def load_numpy_pickle(path):
    if path.stat().st_size>32*1024*1024: raise ValueError('Record exceeds memory budget')
    with path.open('rb') as f: return NumpyOnlyUnpickler(f).load()


LEGS=('LF','LM','LH','RF','RM','RH')
# DeepFly3D skeleton_fly.py: right legs 0..14, left legs 19..33.
INDICES=np.array([np.arange(i,i+5) for i in (19,24,29,0,5,10)])
CATEGORIES=('walking','slow','fast','crawling','backward','sideways','turning',
            'slopes','obstacles','gaps','probing','jump_landing','self_righting',
            'balance_recovery','damaged_limb','load_sharing','extra_support')


def unit(v): return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)


def extract(points,fps=100.):
    """Image-derived observations, no invented forces, world speed or COM."""
    points=np.asarray(points,dtype=np.float64)
    if points.ndim!=3 or points.shape[1:]!=(38,3) or len(points)<8 or not np.isfinite(points).all():
        raise ValueError('Expected finite DeepFly3D [time,38,3]')
    skeleton=points[:,INDICES]; roots=skeleton[:,:,0]
    center=roots.mean(axis=1)
    x=unit(roots[:,[0,3]].mean(axis=1)-roots[:,[2,5]].mean(axis=1))
    y0=roots[:,:3].mean(axis=1)-roots[:,3:].mean(axis=1)
    y=unit(y0-np.sum(y0*x,axis=1)[:,None]*x);z=unit(np.cross(x,y))
    basis=np.stack((x,y,z),axis=-1)
    body=np.einsum('tljc,tcd->tljd',skeleton-center[:,None,None,:],basis)
    lengths=np.linalg.norm(np.diff(body,axis=2),axis=-1)
    nominal=np.median(lengths,axis=0);reach=nominal.sum(axis=1)
    if np.min(reach)<1e-6: raise ValueError('Degenerate leg geometry')
    normalized=(body-body[:,:,:1])/reach[None,:,None,None]
    toes=normalized[:,:,-1]
    # Confidence is explicitly a geometry-consistency heuristic, not a detector probability.
    error=np.mean(np.abs(lengths-nominal[None])/np.maximum(nominal[None],1e-6),axis=2)
    confidence=np.exp(-3*error)*.75
    floor=np.quantile(body[:,:,-1,2],.25,axis=0)
    contact=(body[:,:,-1,2]<floor[None]+.07*reach[None]).astype(float)
    # Relative flexion angles are observations; NOT servo targets.
    segments=np.diff(body,axis=2)
    flexion=np.arccos(np.clip(np.sum(unit(segments[:,:,:-1])*unit(segments[:,:,1:]),axis=-1),-1,1))
    return dict(time=np.arange(len(points))/fps,source_skeleton=skeleton,body_skeleton=body,
                normalized_skeleton=normalized,toes=toes,confidence=confidence,
                contact=contact,contact_confidence=confidence*.4,observed_flexion=flexion,
                toe_velocity=np.gradient(toes,1/fps,axis=0),body_center=center,body_basis=basis)


def build(chunk_frames=256):
    manifest=json.loads((DATA/'manifest.json').read_text(encoding='utf-8'))
    index=[];summaries={}
    for fly,split in manifest['individuals'].items():
        source=next(r for r in manifest['files'] if f'/{fly}/' in r['source_path'] and '/pose_result' in r['source_path'])
        path=DATA/source['path']
        if sha256(path)!=source['sha256']: raise ValueError('Source digest changed')
        record=load_numpy_pickle(path); arrays=extract(record['points3d']);del record
        contact=arrays['contact'];durations={}
        for leg,name in enumerate(LEGS):
            sequence=contact[:,leg].astype(bool);edges=np.flatnonzero(np.diff(np.r_[False,sequence,False]))
            # First/last intervals may be censored by the recording boundary.
            durations[name]=[float((b-a)/100) for a,b in zip(edges[::2],edges[1::2]) if a>0 and b<len(sequence)]
        centered=contact-contact.mean(axis=0);cross=centered.T@centered
        scale=np.sqrt(np.maximum(np.diag(cross),1e-12));correlation=cross/(scale[:,None]*scale[None,:])
        summaries[fly]=dict(estimated_contact_duration_s=durations,
                            estimated_contact_correlation=correlation.tolist(),
                            note='Derived from low-confidence contact estimates, not measured forces or prescribed phases')
        folder=DATA/'motions'/fly;folder.mkdir(parents=True,exist_ok=True)
        for start in range(0,len(arrays['time']),chunk_frames):
            end=min(start+chunk_frames,len(arrays['time']))
            if end-start<8:continue
            target=folder/f'{start:06d}.npz'
            np.savez_compressed(target,**{k:v[start:end].astype(np.float32) for k,v in arrays.items()})
            index.append(dict(id=f'{fly}_{start:06d}',individual=fly,split=split,path=str(target.relative_to(DATA)),
                              frames=end-start,category='walking',source_sha256=source['sha256']))
    schema={'version':1,'fps':100,'leg_order':LEGS,'index':index,
            'provenance':{'source_skeleton':'image-derived estimate in source coordinates; not raw video',
                          'body_basis':'estimated anatomical body frame; tethered, not free world motion',
                          'confidence':'0..0.75 geometry consistency heuristic; uncalibrated',
                          'contact':'estimated from low tarsal height; spherical treadmill caveat',
                          'observed_flexion':'derived radians, not actuator commands',
                          'toe_velocity':'body-relative reach units/second; not translational speed',
                          'forces':'unavailable','torques':'unavailable','center_of_mass':'unavailable',
                          'ground_truth_contact':'retained raw; excluded because timestamp alignment not verified'},
            'record_summaries':summaries,
            'coverage':{c:('3 real individuals; 10 s each' if c=='walking' else 'uncovered') for c in CATEGORIES}}
    (DATA/'motions/index.json').write_text(json.dumps(schema,indent=2),encoding='utf-8')
    return schema


def records(split):
    schema=json.loads((DATA/'motions/index.json').read_text(encoding='utf-8'))
    for row in schema['index']:
        if row['split']==split:
            with np.load(DATA/row['path'],allow_pickle=False) as f: yield row,{k:f[k].copy() for k in f.files}


def functional_features(contact):
    """Permutation-invariant support statistics: works for six OR eight limbs.

    Never drops spider legs or pretends their joint targets fit the robot.
    """
    c=np.asarray(contact,float)
    if c.ndim!=2 or c.shape[1] not in (6,8): raise ValueError('Need 6/8 limb contact timeline')
    duty=np.sort(c.mean(axis=0))
    return np.r_[np.quantile(duty,[0,.25,.5,.75,1]),np.mean(c.sum(axis=1)/c.shape[1]),
                 np.mean(np.abs(np.diff(c,axis=0))) if len(c)>1 else 0.,np.std(c.sum(axis=1)/c.shape[1])]
