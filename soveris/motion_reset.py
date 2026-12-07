"""Explicit, archived motor-only reinitialization. No all-zero dead neural network."""
from datetime import datetime
import json
import shutil
import numpy as np
from .audit import ROOT,digest


def reset_motor(directory,seed=7231):
    from pathlib import Path
    from .joint_training import load_checkpoint,checkpoint,Config,atomic_json
    import hexapod as h
    directory=Path(directory);lock_path=directory/'training.lock'
    # Refuse to race any active trainer, including a detached one.
    with lock_path.open('a+b') as lock:
        import msvcrt
        if lock_path.stat().st_size==0:lock.write(b'0');lock.flush()
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        layout,arrays,meta=load_checkpoint(directory/'latest.npz')
        backup=ROOT/'backups'/('before_motion_reset_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        backup.mkdir(parents=True)
        for path in directory.glob('*.npz'):shutil.copy2(path,backup/path.name)
        for name in ('ui_settings.json','live_controls.json'):
            if (directory/name).exists():shutil.copy2(directory/name,backup/name)
        if (directory/'continuation').exists():shutil.copytree(directory/'continuation',backup/'continuation')
        before=arrays['theta'].copy();motor=layout.slices['motor']
        fresh=h.init_policy(seed,mode='navigation')
        arrays['theta'][motor]=fresh;arrays['anchor'][motor]=fresh
        arrays['adam_m'][motor]=0;arrays['adam_v'][motor]=0
        rng=np.random.default_rng();rng.bit_generator.state=meta['rng']
        checkpoint(directory/'latest.npz',layout,arrays['theta'],arrays['anchor'],arrays['adam_m'],arrays['adam_v'],
                   meta['iteration'],meta['accepted'],rng,Config(**meta['config']))
        pointer=directory/'continuation/current.json'
        if pointer.exists():pointer.unlink()  # Archived above; next rollout starts in a stable world.
        report=dict(backup=str(backup),seed=seed,previous_iteration=meta['iteration'],
                    reset_parameters=motor.stop-motor.start,colony_unchanged=bool(np.array_equal(before[motor.stop:],arrays['theta'][motor.stop:])),
                    before_sha256=digest(backup/'latest.npz'),after_sha256=digest(directory/'latest.npz'),
                    method='Fresh native navigation initialization; zero learned motor readouts, random hidden features; no trained motor weights retained.')
        atomic_json(backup/'reset_report.json',report);atomic_json(directory/'motion_reset.json',report)
        return report
