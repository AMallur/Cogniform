"""Interpretable supervised decision-policy induction, without dependencies."""
from __future__ import annotations
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence
import hashlib
import json
import math

Scalar = str | int | float | bool | None


def _value(v: Any) -> Scalar:
    if v is None or isinstance(v, (str, bool, int)):
        return v
    if isinstance(v, float) and math.isfinite(v):
        return v
    raise ValueError('Features must be finite JSON scalars')


def _facts(facts: Mapping[str, Any]) -> dict[str, Scalar]:
    if not isinstance(facts, Mapping) or any(not isinstance(k, str) or not k for k in facts):
        raise ValueError('Facts must be a mapping with nonempty string keys')
    return {k: _value(v) for k, v in facts.items()}


def _numeric(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _equal(a: Scalar, b: Scalar) -> bool:
    return (type(a) is type(b) or (_numeric(a) and _numeric(b))) and a == b


@dataclass(frozen=True)
class Demonstration:
    facts: Mapping[str, Scalar]
    decision: str
    rationale: str = ''

    def __post_init__(self):
        object.__setattr__(self, 'facts', _facts(self.facts))
        if not isinstance(self.decision, str) or not self.decision.strip():
            raise ValueError('Decision must be a nonempty string')
        if not isinstance(self.rationale, str):
            raise ValueError('Rationale must be a string')


@dataclass(frozen=True)
class Condition:
    feature: str
    op: str
    value: Scalar

    def __post_init__(self):
        if not isinstance(self.feature, str) or not self.feature:
            raise ValueError('Invalid feature')
        if self.op not in ('eq', 'le') or (self.op == 'le' and not _numeric(self.value)):
            raise ValueError('Invalid operator/value')
        _value(self.value)

    def test(self, facts: Mapping[str, Scalar]) -> bool | None:
        if self.feature not in facts or facts[self.feature] is None:
            return None
        observed = facts[self.feature]
        if self.op == 'le':
            return observed <= self.value if _numeric(observed) else None
        if self.value is not None and not (type(observed) is type(self.value) or (_numeric(observed) and _numeric(self.value))):
            return None
        return _equal(observed, self.value)


@dataclass
class Node:
    counts: dict[str, int]
    condition: Condition | None = None
    yes: Node | None = None
    no: Node | None = None
    missing: Node | None = None

    @property
    def support(self) -> int:
        return sum(self.counts.values())

    def to_dict(self):
        return {'counts': self.counts, 'condition': asdict(self.condition) if self.condition else None,
                **{name: getattr(self, name).to_dict() if getattr(self, name) else None for name in ('yes','no','missing')}}

    @classmethod
    def from_dict(cls, d):
        counts = d['counts']
        if not isinstance(counts, dict) or not counts or any(not isinstance(k,str) or not k or type(v) is not int or v <= 0 for k,v in counts.items()):
            raise ValueError('Invalid counts')
        cond = Condition(**d['condition']) if d.get('condition') else None
        children = [cls.from_dict(d[k]) if d.get(k) else None for k in ('yes','no','missing')]
        if (cond and not all(children[:2])) or (not cond and any(children)):
            raise ValueError('Invalid tree structure')
        if cond and sum(c.support for c in children if c) != sum(counts.values()):
            raise ValueError('Invalid tree support')
        return cls(dict(counts), cond, *children)


def _counts(rows):
    return dict(sorted(Counter(r.decision for r in rows).items()))


def _entropy(rows):
    n = len(rows)
    return -sum((c/n)*math.log2(c/n) for c in _counts(rows).values()) if n else 0.0


def _candidates(rows):
    for feature in sorted({k for r in rows for k in r.facts}):
        values = [r.facts[feature] for r in rows if feature in r.facts and r.facts[feature] is not None]
        if not values:
            continue
        if all(_numeric(v) for v in values):
            unique = sorted(set(values))
            for a,b in zip(unique,unique[1:]):
                # Split at observed lower value: avoids overflow and rounding ambiguity.
                yield Condition(feature, 'le', a)
        else:
            unique = {json.dumps(v, sort_keys=True):v for v in values}
            for key in sorted(unique):
                yield Condition(feature, 'eq', unique[key])


def _train(rows, depth, min_leaf, min_gain):
    node = Node(_counts(rows))
    if depth == 0 or len(node.counts) == 1 or len(rows) < 2*min_leaf:
        return node
    base = _entropy(rows)
    best_gain = min_gain
    best = None
    for cond in _candidates(rows):
        groups = {True:[], False:[], None:[]}
        for r in rows:
            groups[cond.test(r.facts)].append(r)
        if len(groups[True]) < min_leaf or len(groups[False]) < min_leaf or (groups[None] and len(groups[None]) < min_leaf):
            continue
        gain = base - sum(len(g)/len(rows)*_entropy(g) for g in groups.values())
        if gain > best_gain + 1e-12:
            best_gain, best = gain, (cond, groups)
    if best:
        node.condition, groups = best
        node.yes, node.no, node.missing = [_train(groups[k], depth-1, min_leaf, min_gain) if groups[k] else None for k in (True,False,None)]
    return node


@dataclass(frozen=True)
class Decision:
    decision: str | None
    evidence: tuple[dict[str, Any], ...]
    uncertainty: float
    support: int
    scores: dict[str, float]
    abstained: bool
    reason: str
    profile_id: str
    warnings: tuple[str, ...] = ()

    def to_dict(self):
        return asdict(self)


@dataclass
class Judgment:
    root: Node
    schema: dict[str, dict[str, Any]]
    min_confidence: float = 0.75
    min_support: int = 2
    metadata: dict[str, Any] = field(default_factory=dict)
    _retained_examples: list[Demonstration] = field(default_factory=list, repr=False)
    _pending_feedback: list[Demonstration] = field(default_factory=list, repr=False)

    def __post_init__(self):
        if not 0 <= self.min_confidence <= 1 or type(self.min_support) is not int or self.min_support < 1:
            raise ValueError('Invalid abstention thresholds')

    @classmethod
    def learn(cls, demonstrations: Sequence[Demonstration | Mapping] | str | Path, *, max_depth: int = 5,
              min_leaf: int = 2, min_gain: float = 0.001, min_confidence: float = 0.75,
              min_support: int = 2, retain_examples: bool = False, version: str = '1'):
        if isinstance(demonstrations, (str, Path)):
            demonstrations = json.loads(Path(demonstrations).read_text(encoding='utf-8'))
        rows = [r if isinstance(r, Demonstration) else Demonstration(**r) for r in demonstrations]
        if not rows or type(max_depth) is not int or not 0 <= max_depth <= 32 or type(min_leaf) is not int or min_leaf < 1 or not 0 <= min_gain <= 1:
            raise ValueError('Invalid training data or hyperparameters')
        schema = {}
        for key in sorted({k for row in rows for k in row.facts}):
            vals = [row.facts[key] for row in rows if key in row.facts and row.facts[key] is not None]
            if not vals:
                continue
            if all(_numeric(v) for v in vals):
                schema[key] = {'kind':'numeric', 'min':min(vals), 'max':max(vals)}
            else:
                schema[key] = {'kind':'categorical','values':list({json.dumps(v):v for v in vals}.values())}
        feature_counts = {key: sum(key in row.facts and row.facts[key] is not None for row in rows)
                          for key in schema}
        metadata = {'training_examples':len(rows),'algorithm':'entropy-tree-v1','max_depth':max_depth,
                    'min_leaf':min_leaf,'min_gain':min_gain,'profile_version':str(version),
                    'decision_counts':_counts(rows),'feature_counts':feature_counts,
                    'retains_examples':bool(retain_examples)}
        return cls(_train(rows,max_depth,min_leaf,min_gain),schema,min_confidence,min_support,
                   metadata, list(rows) if retain_examples else [])

    @property
    def profile_id(self):
        serialized = self.to_dict()
        # A correction queue is operational state, not a different learned policy.
        serialized.pop('pending_feedback', None)
        return hashlib.sha256(json.dumps(serialized,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()[:16]

    def apply(self, situation: Mapping[str, Scalar] | str, *, model=None, strict: bool = True) -> Decision:
        if isinstance(situation,str):
            if model is None:
                raise ValueError('Text situations require a fact extraction model')
            from .models import extract_facts
            situation = extract_facts(model, situation, self.schema)
        facts = _facts(situation)
        warnings = []
        if strict:
            for k, v in facts.items():
                spec = self.schema.get(k)
                if spec is None or v is None:
                    continue
                if spec['kind'] == 'numeric':
                    if not _numeric(v) or not spec['min'] <= v <= spec['max']:
                        warnings.append(f'Out-of-domain feature: {k}')
                elif not any(_equal(v,x) for x in spec['values']):
                    warnings.append(f'Unseen category: {k}')
        node = self.root
        evidence = []
        missing = False
        while node.condition:
            c = node.condition
            branch = c.test(facts)
            evidence.append({**asdict(c),'observed':facts.get(c.feature),'matched':branch})
            child = node.yes if branch is True else node.no if branch is False else node.missing
            if child is None:
                missing = True
                warnings.append(f'Missing or incompatible feature: {c.feature}')
                break
            node = child
        scores = {k:v/node.support for k,v in node.counts.items()}
        choice = min(scores,key=lambda k:(-scores[k],k))
        confidence = scores[choice]
        tied = sum(v == confidence for v in scores.values()) > 1
        reason = ('unknown feature values' if warnings or missing else 'insufficient support' if node.support < self.min_support else 'ambiguous decision' if tied or confidence < self.min_confidence else 'matched learned policy')
        abstained = reason != 'matched learned policy'
        return Decision(None if abstained else choice,tuple(evidence),1-confidence,node.support,scores,abstained,reason,self.profile_id,tuple(warnings))

    def to_dict(self):
        result = {'format_version':1,'root':self.root.to_dict(),'schema':self.schema,
                  'min_confidence':self.min_confidence,'min_support':self.min_support,'metadata':self.metadata}
        if self._retained_examples:
            result['retained_examples'] = [asdict(x) for x in self._retained_examples]
        if self._pending_feedback:
            result['pending_feedback'] = [asdict(x) for x in self._pending_feedback]
        return result

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(),indent=2,allow_nan=False)+'\n',encoding='utf-8')

    @classmethod
    def load(cls,path):
        d=json.loads(Path(path).read_text(encoding='utf-8'))
        if d.get('format_version') != 1:
            raise ValueError('Unsupported profile format')
        retained = [Demonstration(**x) for x in d.get('retained_examples', [])]
        pending = [Demonstration(**x) for x in d.get('pending_feedback', [])]
        return cls(Node.from_dict(d['root']),d['schema'],d['min_confidence'],d['min_support'],
                   d.get('metadata',{}), retained, pending)

    def rules(self):
        result=[]
        def walk(n,path):
            if not n.condition:
                result.append({'conditions':path,'counts':n.counts,'support':n.support})
                return
            for branch,child in [(True,n.yes),(False,n.no),(None,n.missing)]:
                if child:
                    walk(child,path+[{**asdict(n.condition),'matched':branch}])
        walk(self.root,[])
        return result

    @classmethod
    def from_source(cls, source, *, model, **extraction_options):
        """Return a reviewable extraction batch from a ``SourceAdapter``.

        Call ``batch.approve(...)`` and ``batch.learn()`` to create a profile.
        This method intentionally never auto-approves model output.
        """
        from .ingestion import extract_records
        return extract_records(source, model=model, **extraction_options)

    @classmethod
    def from_documents(cls, files, *, model, **extraction_options):
        """Return reviewable candidates extracted from supported local files."""
        from .ingestion import extract_documents
        return extract_documents(files, model=model, **extraction_options)

    def generate_cases(self, *, sources, model, count=10, include_edge_cases=True):
        from .scenarios import generate_scenarios
        return generate_scenarios(self, sources, model=model, count=count,
                                  include_edge_cases=include_edge_cases)

    def find_gaps(self, *, min_examples=3):
        """Report observable coverage gaps; this does not infer unknown expertise."""
        if type(min_examples) is not int or min_examples < 1:
            raise ValueError('min_examples must be a positive integer')
        gaps = []
        total = self.metadata.get('training_examples', self.root.support)
        for feature, spec in sorted(self.schema.items()):
            observed = self.metadata.get('feature_counts', {}).get(feature, total)
            if observed < total:
                gaps.append({'kind':'missing_feature_coverage','feature':feature,
                             'observed':observed,'total':total})
            if spec['kind'] == 'categorical' and len(spec['values']) < 2:
                gaps.append({'kind':'single_observed_category','feature':feature,
                             'values':spec['values']})
            if spec['kind'] == 'numeric' and spec['min'] == spec['max']:
                gaps.append({'kind':'single_observed_value','feature':feature,'value':spec['min']})
        for decision, count in sorted(self.root.counts.items()):
            if count < min_examples:
                gaps.append({'kind':'low_decision_support','decision':decision,'support':count,
                             'minimum':min_examples})
        for index, rule in enumerate(self.rules()):
            if rule['support'] < min_examples:
                gaps.append({'kind':'low_rule_support','rule_index':index,
                             'support':rule['support'],'minimum':min_examples})
        return gaps

    def feedback(self, situation, correct_decision: str, explanation: str = ''):
        """Queue a human correction. Retraining is always an explicit next step."""
        self._pending_feedback.append(Demonstration(_facts(situation), correct_decision, explanation))
        return self

    def retrain(self, demonstrations=None, **overrides):
        """Create a new version from baseline examples and queued corrections.

        Training examples are retained only when ``retain_examples=True`` was
        selected during learning. Otherwise the caller must supply the baseline
        demonstrations here, avoiding accidental storage of sensitive records.
        """
        if demonstrations is None:
            if not self._retained_examples:
                raise ValueError('Baseline demonstrations required; this profile does not retain examples')
            rows = list(self._retained_examples)
        else:
            rows = [x if isinstance(x, Demonstration) else Demonstration(**x) for x in demonstrations]
        if not self._pending_feedback:
            raise ValueError('No pending feedback to retrain')
        rows.extend(self._pending_feedback)
        old_version = self.metadata.get('profile_version', '1')
        try:
            new_version = str(int(old_version) + 1)
        except (TypeError, ValueError):
            new_version = f'{old_version}.1'
        options = {key:self.metadata[key] for key in ('max_depth','min_leaf','min_gain')
                   if key in self.metadata}
        options.update({'min_confidence':self.min_confidence,'min_support':self.min_support,
                        'retain_examples':bool(self._retained_examples),'version':new_version})
        options.update(overrides)
        updated = Judgment.learn(rows, **options)
        updated.metadata['parent_profile_id'] = self.profile_id
        updated.metadata['feedback_examples'] = len(self._pending_feedback)
        return updated
