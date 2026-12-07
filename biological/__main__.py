import argparse
import json
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from .sources import DATA


def main():
    parser=argparse.ArgumentParser(description='Isolated biological observation experiments for SKYRUN')
    parser.add_argument('command',choices=['collect','build','smoke','view','start'],nargs='?',default='start')
    parser.add_argument('--rounds',type=int,default=2);parser.add_argument('--steps',type=int,default=24)
    args=parser.parse_args()
    if args.command=='collect' or (args.command=='start' and not (DATA/'manifest.json').exists()):
        from .sources import collect
        from .catalogue import discover
        collect();discover(online=True)
    if args.command in ('collect','build') or (args.command=='start' and not (DATA/'motions/index.json').exists()):
        from .pipeline import build
        print(json.dumps({'motion_chunks':len(build()['index'])}))
    if args.command=='smoke':
        from .experiment import run
        path,report=run(rounds=args.rounds,steps=args.steps)
        print(path);print(report['status'])
    if args.command in ('start','view'):
        from .viewer import Viewer
        viewer=Viewer()
        if viewer.directory is None:viewer.root.after(500,viewer.start)
        viewer.mainloop()


if __name__=='__main__':main()
