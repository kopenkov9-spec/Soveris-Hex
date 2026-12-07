"""Small, pinned, streamed scientific-data acquisition with provenance."""
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'biological_data'
COMMIT = '6fdc6212bcf5b71fcd47bca119876c92092c2cd6'
BASE = f'https://raw.githubusercontent.com/NeLy-EPFL/NeuroMechFly/{COMMIT}/'
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()


def fetch(url, path, limit=32*1024*1024, git_blob=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(path.suffix+'.part')
        try:
            with OPENER.open(urllib.request.Request(url, headers={'User-Agent':'Skyrun-Biological-Research/1'}), timeout=45) as src, tmp.open('wb') as dst:
                total = 0
                while True:
                    b = src.read(256*1024)
                    if not b: break
                    total += len(b)
                    if total > limit: raise ValueError('Download exceeds per-file budget')
                    dst.write(b)
            tmp.replace(path)
        finally:
            if tmp.exists(): tmp.unlink()
    if path.stat().st_size > limit: raise ValueError('Cached file exceeds budget')
    if git_blob:
        h = hashlib.sha1(f'blob {path.stat().st_size}\0'.encode())
        with path.open('rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
        if h.hexdigest() != git_blob: raise ValueError(f'Git blob mismatch: {path}')
    return {'url':url,'path':str(path.relative_to(DATA)),'bytes':path.stat().st_size,'sha256':sha256(path)}


def collect():
    raw=DATA/'raw'; raw.mkdir(parents=True,exist_ok=True)
    tree_path=raw/'nmf_tree.json'
    fetch(f'https://api.github.com/repos/NeLy-EPFL/NeuroMechFly/git/trees/{COMMIT}?recursive=1',tree_path)
    tree=json.loads(tree_path.read_text(encoding='utf-8'))
    if tree['sha']!=COMMIT: raise ValueError('Unpinned tree')
    blobs={x['path']:x for x in tree['tree'] if x['type']=='blob'}
    paths=['LICENSE','README.md','docs/angleprocessing.md',
           'scripts/kinematic_replay/run_kinematic_replay',
           'NeuroMechFly/experiments/kinematic_replay/kinematic_replay.py']
    for fly in (1,2,3):
        prefix=f'data/joint_tracking/walking/fly{fly}/'
        paths += [prefix+f'df3d/pose_result__210902_PR_Fly{fly}.pkl',prefix+'ground_truth_contact.pkl',prefix+f'df3d/treadmill_info__210902_PR_Fly{fly}.pkl']
    records=[]
    for name in paths:
        record=fetch(BASE+name,raw/'nmf'/name,git_blob=blobs[name]['sha'])
        record['source_path']=name; records.append(record)
    manifest={'source':'NeuroMechFly / DeepFly3D','commit':COMMIT,'license':'Apache-2.0 (repository LICENSE; retained locally)',
              'citation':'Lobato-Rios et al., NeuroMechFly, Nature Methods (2022), doi:10.1038/s41592-022-01466-7',
              'data_kind':'real animal image-derived 3D pose estimates, tethered treadmill walking',
              'individuals':{'fly1':'train','fly2':'validation','fly3':'test'},'files':records}
    (DATA/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return manifest
