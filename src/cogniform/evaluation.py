"""Evaluate selective prediction against a training-only majority baseline."""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass, asdict
from random import Random
from .core import Demonstration, Judgment


@dataclass(frozen=True)
class Evaluation:
    total: int
    correct: int
    answered: int
    accuracy: float
    coverage: float
    selective_accuracy: float | None
    baseline_accuracy: float
    confusion: dict
    cases: list

    def to_dict(self):
        return asdict(self)


def evaluate(judgment: Judgment, cases, *, strict=True):
    rows=[r if isinstance(r,Demonstration) else Demonstration(**r) for r in cases]
    if not rows:
        raise ValueError('Evaluation requires at least one case')
    majority=min(judgment.root.counts,key=lambda k:(-judgment.root.counts[k],k))
    correct=answered=baseline=0
    confusion={}
    details=[]
    for r in rows:
        result=judgment.apply(r.facts,strict=strict)
        answered += not result.abstained
        correct += result.decision==r.decision
        baseline += majority==r.decision
        confusion.setdefault(r.decision,{'predicted':{},'abstained':0})
        bucket=confusion[r.decision]
        if result.abstained:
            bucket['abstained']+=1
        else:
            bucket['predicted'][result.decision]=bucket['predicted'].get(result.decision,0)+1
        details.append({'expected':r.decision,'result':result.to_dict()})
    n=len(rows)
    return Evaluation(n,correct,answered,correct/n,answered/n,correct/answered if answered else None,baseline/n,confusion,details)


def split_demonstrations(rows, *, test_fraction=0.25, seed=42):
    """Split groups of identical fact vectors together to avoid exact-duplicate leakage."""
    import json
    if not 0 < test_fraction < 1:
        raise ValueError('test_fraction must be between 0 and 1')
    groups={}
    for row in rows:
        r=row if isinstance(row,Demonstration) else Demonstration(**row)
        groups.setdefault(json.dumps(r.facts,sort_keys=True),[]).append(r)
    keys=sorted(groups)
    if len(keys)<2:
        raise ValueError('Need at least two distinct fact vectors')
    Random(seed).shuffle(keys)
    n=max(1,min(len(keys)-1,round(len(keys)*test_fraction)))
    return ([r for k in keys[n:] for r in groups[k]], [r for k in keys[:n] for r in groups[k]])
