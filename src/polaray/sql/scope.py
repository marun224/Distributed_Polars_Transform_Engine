"""Name resolution for SQL queries.

Every FROM source is renamed to internal columns ``<prefix>.<column>`` (``o.id``, ``c.id``), so
self-joins, duplicate column names and qualified references are unambiguous; the optimizer sees
through these renames (predicates still reach the scans). Identifiers resolve
case-insensitively, as in Spark, when the match is unique.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from polaray.errors import PlanningError
from polaray.plan import expressions as ir


@dataclass(slots=True)
class Source:
    alias: str
    columns: list[str]
    prefix: str = ""

    def internal(self, column: str) -> str:
        return f"{self.prefix}.{column}" if self.prefix else column

    def match(self, name: str) -> str | None:
        if name in self.columns:
            return name
        lowered = [c for c in self.columns if c.lower() == name.lower()]
        return lowered[0] if len(lowered) == 1 else None


@dataclass
class Scope:
    sources: list[Source] = field(default_factory=list)
    #: unqualified USING-join columns → resolved expression (e.g. coalesce for FULL JOIN)
    using: dict[str, ir.Expr] = field(default_factory=dict)
    #: internal names hidden from ``*`` (right-hand USING keys)
    hidden: set[str] = field(default_factory=set)

    def add(self, source: Source) -> None:
        if any(s.alias.lower() == source.alias.lower() for s in self.sources):
            raise PlanningError(f"duplicate table alias {source.alias!r}; alias one of them")
        self.sources.append(source)

    def source(self, alias: str) -> Source:
        for s in self.sources:
            if s.alias.lower() == alias.lower():
                return s
        raise PlanningError(f"unknown table or alias {alias!r}")

    def resolve(self, table: str | None, name: str) -> ir.Expr:
        if table:
            src = self.source(table)
            col = src.match(name)
            if col is None:
                raise ir.ColumnNotFoundError(
                    f"{table}.{name}", [f"{table}.{c}" for c in src.columns]
                )
            return ir.col(src.internal(col))
        if name.lower() in self.using:
            return self.using[name.lower()]
        hits = [(s, c) for s in self.sources if (c := s.match(name)) is not None]
        if not hits:
            raise ir.ColumnNotFoundError(name, [c for s in self.sources for c in s.columns])
        if len(hits) > 1:
            aliases = ", ".join(f"{s.alias}.{c}" for s, c in hits)
            raise PlanningError(f"column {name!r} is ambiguous ({aliases}); qualify it")
        s, c = hits[0]
        return ir.col(s.internal(c))

    def can_resolve(self, table: str | None, name: str) -> bool:
        try:
            self.resolve(table, name)
        except (ir.ColumnNotFoundError, PlanningError):
            return False
        return True

    def star(self, table: str | None = None) -> list[tuple[ir.Expr, str]]:
        """Columns for ``*`` / ``alias.*`` as (expression, output name).

        A name already produced by an earlier source is emitted as ``alias.column`` (Spark keeps
        duplicate names; a Polars frame cannot).
        """
        sources = [self.source(table)] if table else self.sources
        out: list[tuple[ir.Expr, str]] = []
        seen: set[str] = set()
        if not table:  # Spark: USING columns come first, once
            for key, expr in self.using.items():
                name = next((c for s in self.sources for c in s.columns if c.lower() == key), key)
                out.append((expr, name))
                seen.add(name)
        for s in sources:
            for c in s.columns:
                internal = s.internal(c)
                if not table and (internal in self.hidden or c.lower() in self.using):
                    continue
                name = c if c not in seen else f"{s.alias}.{c}"
                seen.add(name)
                out.append((ir.col(internal), name))
        return out

    def internal_columns(self) -> set[str]:
        return {s.internal(c) for s in self.sources for c in s.columns}
