"""Optimizer driver: rule batches run to a fixed point, then one-shot column pruning."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from polaray.observability.logging import get_logger
from polaray.optimizer import rules
from polaray.plan.logical import LogicalPlan

log = get_logger(__name__)

Rule = Callable[[LogicalPlan], LogicalPlan]

#: rules repeated until the plan stops changing
FIXED_POINT_RULES: tuple[tuple[str, Rule], ...] = (
    ("simplify_expressions", rules.simplify_expressions),
    ("merge_filters", rules.merge_filters),
    ("push_down_predicates", rules.push_down_predicates),
    ("push_down_limits", rules.push_down_limits),
    ("remove_redundant_projects", rules.remove_redundant_projects),
)
#: rules applied once at the end
FINAL_RULES: tuple[tuple[str, Rule], ...] = (
    ("prune_columns", rules.prune_columns),
    ("remove_redundant_projects", rules.remove_redundant_projects),
)


@dataclass(slots=True)
class OptimizationResult:
    plan: LogicalPlan
    applied: list[str] = field(default_factory=list)
    iterations: int = 0


def optimize(plan: LogicalPlan, *, max_iterations: int = 10) -> OptimizationResult:
    """Return an equivalent, cheaper plan and the list of rules that changed it."""
    result = OptimizationResult(plan)
    current = plan
    for i in range(max_iterations):
        before = current.key()
        for name, rule in FIXED_POINT_RULES:
            nxt = rule(current)
            if nxt.key() != current.key():
                result.applied.append(name)
            current = nxt
        result.iterations = i + 1
        if current.key() == before:
            break
    else:
        log.warning("optimizer_no_fixed_point", iterations=max_iterations)
    for name, rule in FINAL_RULES:
        nxt = rule(current)
        if nxt.key() != current.key():
            result.applied.append(name)
        current = nxt
    result.plan = current
    return result
