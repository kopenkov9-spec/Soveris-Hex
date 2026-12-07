"""Experimental weight-only int8 package; no firmware or dataset dependency."""
import json
from pathlib import Path
import numpy as np
from .sources import sha256
from soveris.joint_training import load_checkpoint


def export(checkpoint,path):
    layout,arrays,meta=load_checkpoint(checkpoint);theta=arrays['theta'];group=128
    padded=np.pad(theta,(0,(-len(theta))%group)).reshape(-1,group)
    scales=np.maximum(np.max(np.abs(padded),axis=1)/127,1e-12).astype(np.float32)
    quantized=np.rint(padded/scales[:,None]).clip(-127,127).astype(np.int8)
    decoded=(quantized.astype(np.float32)*scales[:,None]).ravel()[:len(theta)]
    metadata=dict(version=1,format='groupwise_int8',group=group,count=len(theta),motor_size=layout.motor_size,
                  templates=layout.templates,source_sha256=sha256(checkpoint),
                  note='Experimental weights only; no ESP32 build or runtime-memory certification')
    path=Path(path)
    np.savez_compressed(path,weights=quantized,scales=scales,metadata=json.dumps(metadata))
    if path.stat().st_size>=1000000:raise ValueError('Compact package exceeds 1 MB')
    return dict(bytes=path.stat().st_size,parameters=len(theta),max_abs_error=float(np.max(abs(decoded-theta))),
                rmse=float(np.sqrt(np.mean((decoded-theta)**2))),sha256=sha256(path))


def load(path):
    from soveris.joint_training import JointLayout
    with np.load(path,allow_pickle=False) as f:
        meta=json.loads(str(f['metadata']));theta=(f['weights'].astype(np.float32)*f['scales'][:,None]).ravel()[:meta['count']]
    return JointLayout(meta['templates'],meta['motor_size']),theta
