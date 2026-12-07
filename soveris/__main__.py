"""CPU/offline entry point. Dependency discovery never installs or downloads."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser(description='SOVERIS × Skyrun — offline analytical neural colony')
    p.add_argument('command',nargs='?',default='ui',choices=['ui','headless','playground','validate','experiments','audit','check','train'])
    p.add_argument('--seed',type=int,default=3001);p.add_argument('--level',type=int,default=1)
    p.add_argument('--steps',type=int,default=250);p.add_argument('--playground-steps',type=int,default=500)
    p.add_argument('--seeds',type=int,nargs='+',default=[11,29,71])
    p.add_argument('--variant',default='full');p.add_argument('--output',default='soveris_results')
    p.add_argument('--save');p.add_argument('--restore')
    p.add_argument('--no-train',action='store_true',help='Open UI without starting joint training')
    p.add_argument('--train-on-start',action='store_true',help='Start training when opening the UI')
    p.add_argument('--reference',action='store_true',help='Use immutable reference weights for headless inference')
    p.add_argument('--training-dir',default='runs_soveris/joint')
    p.add_argument('--rounds',type=int,default=0,help='Joint training rounds; 0 means continue until stopped')
    p.add_argument('--train-steps',type=int,default=400);p.add_argument('--pairs',type=int,default=2)
    p.add_argument('--world',choices=['nursery','practice','routes','wild'],default=None)
    p.add_argument('--owned-training',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.steps<1 or a.playground_steps<1:p.error('step counts must be positive')
    missing=[name for name in ('numpy','panda3d','PIL','tkinter') if importlib.util.find_spec(name) is None]
    if a.command=='check':
        print('Python:',sys.executable);print('Missing:',', '.join(missing) or 'none');return bool(missing)
    required=missing if a.command=='ui' else [n for n in missing if n not in ('PIL','tkinter')]
    if required:raise SystemExit('Missing LOCAL dependencies: '+', '.join(required)+'. Use an existing Python environment; no network installation is attempted.')
    from .audit import ROOT,ARCHIVE,audit
    output=Path(a.output);output.mkdir(parents=True,exist_ok=True)
    if a.command=='audit':print(json.dumps(audit(),indent=2));return 0
    if a.command=='validate':
        from .validation import run
        result=run(output);print(f"Validated {len(result['agents'])} neural modules against independent arithmetic references.");return 0
    if a.command=='ui':
        from .ui import main as ui
        profile=a.world or 'nursery'
        saved=Path(a.training_dir)/'latest.npz'
        if a.world is None and saved.exists():
            from .joint_training import load_checkpoint
            _,_,meta=load_checkpoint(saved);profile=meta['config'].get('world_profile','nursery')
        ui(seed=a.seed,level=a.level,variant=a.variant,train=a.train_on_start and not a.no_train,training_dir=a.training_dir,world_profile=profile,restore_path=a.restore)
    elif a.command=='train':
        from .joint_training import JointTrainer,Config
        stop=Path(a.training_dir)/'stop.request'
        if not a.owned_training and stop.exists():stop.unlink()
        trainer=JointTrainer(a.training_dir,Config(seed=a.seed,level=a.level,pairs=a.pairs,steps=a.train_steps))
        if a.world:
            from dataclasses import replace
            trainer.config=replace(trainer.config,world_profile=a.world,steps=1500 if a.world=='routes' else a.train_steps,goal_curriculum=a.world!='routes');trainer.save()
            trainer.status_update(world_profile=a.world)
        trainer.run(a.rounds)
    elif a.command=='headless':
        from .hexapod_adapter import HexapodSession
        s=HexapodSession.restore(a.restore) if a.restore else HexapodSession(a.seed,a.level,a.variant,world_profile=a.world or 'nursery')
        joint=Path(a.training_dir)/'latest.npz'
        if not a.reference and joint.exists():
            from .joint_training import load_checkpoint
            layout,arrays,metadata=load_checkpoint(joint);layout.apply(s,arrays['theta'],preserve_state=bool(a.restore));s.model_iteration=metadata['iteration']
            s.world.motors.reflexes=bool(metadata['config'].get('reflexes',False))
        try:
            for _ in range(a.steps):
                if not s.tick():break
            if a.save:s.save(a.save)
            metrics=s.metrics();print(json.dumps(metrics,indent=2))
            (output/'headless.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
            (output/'headless_trace.json').write_text(json.dumps(list(s.colony.trace),indent=2),encoding='utf-8')
        finally:s.close()
    elif a.command=='playground':
        from .playground import run_playground
        result=run_playground(a.seed,a.variant,a.steps);print(json.dumps(result,indent=2))
        (output/'playground.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    elif a.command=='experiments':
        from .experiments import experiment_suite
        experiment_suite(output,a.seeds,a.playground_steps,a.steps)
    return 0


if __name__=='__main__':raise SystemExit(main())
