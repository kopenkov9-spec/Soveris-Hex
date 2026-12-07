"""Read-only inventory of legacy assets, with an independent integration snapshot."""
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'backups' / 'before_soveris'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def audit():
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    manifest = ARCHIVE / 'assets_sha256.json'
    if not manifest.exists():
        paths = list(ROOT.glob('*.npz')) + list(ROOT.glob('*weights.h'))
        for directory in ('runs_bullet', 'webots_skyrun/runs', 'godot_skyrun'):
            paths.extend((ROOT / directory).rglob('*.npz'))
        inventory = {p.relative_to(ROOT).as_posix(): {'bytes': p.stat().st_size, 'sha256': digest(p)}
                     for p in sorted(set(paths))}
        manifest.write_text(json.dumps(inventory, indent=2), encoding='utf-8')
    for path in [*ROOT.glob('*.py'), ROOT / 'SENSOR_CONTRACT.md', ROOT / 'README.md']:
        target = ARCHIVE / 'source' / path.name
        if not target.exists():
            target.parent.mkdir(exist_ok=True)
            shutil.copy2(path, target)
    # Snapshot BOTH current training and evaluated checkpoints, including optimizer state.
    for name in ('latest.npz', 'in_progress.npz'):
        source = ROOT / 'runs_bullet' / 'studio_discovery' / name
        target = ARCHIVE / name
        if source.exists() and not target.exists():
            shutil.copy2(source, target)
    selected = ARCHIVE / 'latest.npz'
    if not selected.exists():
        raise FileNotFoundError('An evaluated navigation checkpoint is required; no random fallback.')
    with np.load(selected, allow_pickle=False) as f:
        metadata = {k: f[k].tolist() for k in f.files if f[k].size < 24}
        metadata['weight_parameters'] = int(f['weights'].size)
        metadata['weight_bytes'] = int(f['weights'].nbytes)
    metadata.update(checkpoint=str(selected), sha256=digest(selected))
    (ARCHIVE / 'selected_model.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return metadata


def verify():
    inventory = json.loads((ARCHIVE / 'assets_sha256.json').read_text(encoding='utf-8'))
    return [name for name, value in inventory.items()
            if not (ROOT / name).exists() or digest(ROOT / name) != value['sha256']]


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2))
