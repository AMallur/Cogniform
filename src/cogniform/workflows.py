"""Composable, fail-closed multi-step decision workflows."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from .core import Decision, Judgment


@dataclass(frozen=True)
class WorkflowStep:
    name: str
    judgment: Judgment
    select: Callable[[Mapping[str, Any]], Mapping[str, Any]] | Sequence[str] | None = None
    output_key: str | None = None

    def facts(self, context):
        if callable(self.select): return self.select(context)
        if self.select is None: return context
        return {key: context[key] for key in self.select if key in context}


@dataclass(frozen=True)
class WorkflowResult:
    context: dict[str, Any]
    trace: tuple[dict[str, Any], ...]
    completed: bool
    stopped_at: str | None = None


class DecisionWorkflow:
    def __init__(self, steps: Sequence[WorkflowStep]):
        if not steps or len({s.name for s in steps}) != len(steps):
            raise ValueError('Workflow steps require unique names')
        self.steps = tuple(steps)

    def run(self, initial: Mapping[str, Any], *, strict=True):
        context, trace = dict(initial), []
        for step in self.steps:
            result: Decision = step.judgment.apply(step.facts(context), strict=strict)
            trace.append({'step':step.name,'result':result.to_dict()})
            if result.abstained:
                return WorkflowResult(context, tuple(trace), False, step.name)
            context[step.output_key or step.name] = result.decision
        return WorkflowResult(context, tuple(trace), True)
