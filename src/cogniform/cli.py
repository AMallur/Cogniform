from __future__ import annotations
import argparse
import json
from pathlib import Path
from . import Judgment, evaluate, __version__


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main(argv=None):
    p=argparse.ArgumentParser(prog='cogniform',description='Learn and apply expert decision policies')
    p.add_argument('--version',action='version',version=__version__)
    sub=p.add_subparsers(dest='command',required=True)
    train=sub.add_parser('learn',help='Induce a policy from JSON demonstrations')
    train.add_argument('demonstrations');train.add_argument('-o','--output',required=True)
    train.add_argument('--max-depth',type=int,default=5);train.add_argument('--min-leaf',type=int,default=2)
    train.add_argument('--min-confidence',type=float,default=.75);train.add_argument('--min-support',type=int,default=2)
    for name in ('apply','evaluate','rules'):
        s=sub.add_parser(name);s.add_argument('profile')
        if name!='rules':
            s.add_argument('input');s.add_argument('--allow-extrapolation',action='store_true')
    try:
        a=p.parse_args(argv)
        if a.command=='learn':
            j=Judgment.learn(a.demonstrations,max_depth=a.max_depth,min_leaf=a.min_leaf,min_confidence=a.min_confidence,min_support=a.min_support)
            j.save(a.output);result={'profile':a.output,'profile_id':j.profile_id,'rules':len(j.rules())}
        else:
            j=Judgment.load(a.profile)
            if a.command=='apply': result=j.apply(read(a.input),strict=not a.allow_extrapolation).to_dict()
            elif a.command=='evaluate': result=evaluate(j,read(a.input),strict=not a.allow_extrapolation).to_dict()
            else: result=j.rules()
        print(json.dumps(result,indent=2,allow_nan=False))
        return 0
    except (ValueError,TypeError,KeyError,OSError) as e:
        p.exit(2,f'cogniform: {e}\n')

if __name__=='__main__':
    raise SystemExit(main())
