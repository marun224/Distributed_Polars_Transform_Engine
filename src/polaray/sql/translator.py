"""Spark SQL → polaray (via sqlglot).

Queries become lazy :class:`~polaray.api.frame.DistFrame` objects built from the same API calls a
Python user would write — so SQL gets identical validation, optimization, distributed execution
and Iceberg integration. DDL/DML statements execute immediately.

Supported
---------
* ``SELECT`` with joins (inner/left/right/full/semi/anti/cross, ``USING``, comma joins turned into
  inner joins via ``WHERE`` equalities), ``WHERE``, ``GROUP BY`` (expressions, ordinals, aliases),
  ``HAVING``, ``ORDER BY`` (ordinals, aliases, ``NULLS FIRST/LAST``), ``LIMIT``/``OFFSET``,
  ``DISTINCT``, CTEs, derived tables, ``VALUES``, ``UNION [ALL]`` / ``INTERSECT`` / ``EXCEPT``,
  window functions, ``IN``/``NOT IN``/``[NOT] EXISTS`` subqueries (→ semi/anti joins),
  uncorrelated scalar subqueries, time travel (``VERSION AS OF`` / ``TIMESTAMP AS OF``).
* ``CREATE TABLE [IF NOT EXISTS] … [PARTITIONED BY (…)] [TBLPROPERTIES]``, ``CREATE [OR REPLACE]
  TABLE … AS SELECT``, ``CREATE [OR REPLACE] TEMP VIEW``, ``INSERT INTO|OVERWRITE [PARTITION
  (…)]``, ``DELETE``, ``UPDATE`` (``IN (subquery)`` allowed in their predicates), ``MERGE INTO``,
  ``DROP TABLE|VIEW``, ``DESCRIBE``, ``SHOW TABLES|NAMESPACES``, ``USE``, ``EXPLAIN [ANALYZE]``.

Spark (non-ANSI) semantics are followed where Polars differs: ``%``/``DIV`` truncate, division by
zero is NULL, ``ROUND`` is HALF_UP, counts/ranks are BIGINT, ``NOT IN`` with NULLs, LIKE escapes,
scalar subqueries (no rows → NULL, several → error), and windows with ``ORDER BY`` default to the
``RANGE … CURRENT ROW`` frame (peers share a value).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import polars as pl
import sqlglot
from sqlglot import exp

from polaray.errors import PlanningError
from polaray.plan import expressions as ir
from polaray.sql.expressions import (
    AggContext,
    ExprTranslator,
    contains_aggregate,
    literal_value,
    sql_type,
)
from polaray.sql.scope import Scope, Source

if TYPE_CHECKING:
    from polaray.api.frame import DistFrame
    from polaray.session import Session

DIALECT = "spark"
_TRANSFORMS = {
    "years": "year",
    "year": "year",
    "months": "month",
    "month": "month",
    "days": "day",
    "day": "day",
    "date": "day",
    "hours": "hour",
    "hour": "hour",
    "date_hour": "hour",
}


@dataclass
class _Item:
    name: str
    ast: exp.Expression | None = None
    expr: ir.Expr | None = None


def _arg(node: exp.Expression, *names: str) -> Any:
    for n in names:
        v = node.args.get(n)
        if v is not None:
            return v
    return None


def _conjuncts(node: exp.Expression | None) -> list[exp.Expression]:
    if node is None:
        return []
    if isinstance(node, exp.Paren) and isinstance(node.this, exp.And):
        return _conjuncts(node.this)
    if isinstance(node, exp.And):
        return _conjuncts(node.this) + _conjuncts(node.expression)
    return [node]


class SqlTranslator:
    def __init__(self, session: Session) -> None:
        self.s = session
        self._counter = 0

    def _fresh(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}{self._counter}"

    # ================================================================== entry
    def execute(self, sql: str) -> Any:
        result: Any = None
        for stmt in _split_statements(sql):
            result = self.statement(stmt)
        return result

    def statement(self, sql: str) -> Any:
        head = sql.strip().split(None, 1)[0].upper() if sql.strip() else ""
        if head == "EXPLAIN":
            return self._explain(sql)
        if head == "SHOW":
            return self._show(sql)
        try:
            node = sqlglot.parse_one(sql, read=DIALECT)
        except sqlglot.errors.ParseError as e:
            raise PlanningError(f"SQL parse error: {e}") from None
        match node:
            case (
                exp.Select()
                | exp.Union()
                | exp.Intersect()
                | exp.Except()
                | exp.Subquery()
                | exp.Values()
            ):
                return self.query(node, {})
            case exp.Create():
                return self._create(node)
            case exp.Insert():
                return self._insert(node)
            case exp.Delete():
                return self._delete(node)
            case exp.Update():
                return self._update(node)
            case exp.Merge():
                return self._merge(node)
            case exp.Drop():
                return self._drop(node)
            case exp.Describe():
                return self._describe(node)
            case exp.Use():
                ns = node.this.sql(dialect=DIALECT).strip("`")
                self.s.use(ns)
                return None
        raise PlanningError(f"unsupported SQL statement: {sql.strip()[:80]}")

    # ================================================================== queries
    def query(self, node: exp.Expression, ctes: dict[str, DistFrame]) -> DistFrame:
        ctes = self._ctes(node, ctes)
        match node:
            case exp.Subquery():
                frame = self.query(node.this, ctes)
                return self._order_limit(frame, node, ctes)
            case exp.Select():
                return self._select(node, ctes)
            case exp.Union() | exp.Intersect() | exp.Except():
                return self._order_limit(self._setop(node, ctes), node, ctes)
            case exp.Values():
                return self._values(node)
        raise PlanningError(f"unsupported query: {node.sql(dialect=DIALECT)[:80]}")

    def _ctes(self, node: exp.Expression, ctes: dict[str, DistFrame]) -> dict[str, DistFrame]:
        with_ = _arg(node, "with_", "with")
        if with_ is None:
            return ctes
        out = dict(ctes)
        for cte in with_.expressions:
            out[cte.alias.lower()] = self.query(cte.this, out)
        return out

    # ------------------------------------------------------------------ FROM
    def _relation(self, node: exp.Expression, ctes: dict[str, DistFrame]) -> tuple[DistFrame, str]:
        """A FROM item with its original column names, plus its alias."""
        alias = node.alias if isinstance(node, (exp.Table, exp.Subquery, exp.Values)) else ""
        if isinstance(node, exp.Table):
            name, db = node.name, node.db
            frame: DistFrame
            if not db and name.lower() in ctes:
                frame = ctes[name.lower()]
            elif not db and name.lower() in self.s.views:
                frame = self.s.views[name.lower()]
            else:
                frame = self.s.table(self._ident(node), **_time_travel(node))
            alias = alias or name
        elif isinstance(node, exp.Subquery):
            frame = self.query(node.this, ctes)
            alias = alias or self._fresh("__sub")
        elif isinstance(node, exp.Values):
            frame = self._values(node)
            alias = alias or self._fresh("__values")
        else:
            raise PlanningError(f"unsupported FROM item: {node.sql(dialect=DIALECT)[:80]}")
        cols_alias = node.args.get("alias")
        if isinstance(cols_alias, exp.TableAlias) and cols_alias.columns:
            names = [c.name for c in cols_alias.columns]
            if len(names) != len(frame.columns):
                raise PlanningError(
                    f"alias {alias} lists {len(names)} columns, relation has {len(frame.columns)}"
                )
            frame = frame.select(
                *[ir.col(o).alias(n) for o, n in zip(frame.columns, names, strict=True)]
            )
        return frame, alias

    def _prefixed(self, frame: DistFrame, alias: str) -> tuple[DistFrame, Source]:
        src = Source(alias, list(frame.columns), prefix=alias)
        return frame.select(*[ir.col(c).alias(src.internal(c)) for c in frame.columns]), src

    def _from(
        self, node: exp.Select, ctes: dict[str, DistFrame]
    ) -> tuple[DistFrame, Scope, set[int]]:
        """FROM + joins → (frame with internal column names, scope, consumed WHERE conjunct ids)."""
        from_ = _arg(node, "from_", "from")
        scope = Scope()
        if from_ is None:
            return self.s.from_polars({"__one": [1]}), scope, set()
        base, alias = self._relation(from_.this, ctes)
        frame, src = self._prefixed(base, alias)
        scope.add(src)
        where_conj = _conjuncts(_arg(node, "where").this) if _arg(node, "where") is not None else []
        consumed: set[int] = set()
        for j in node.args.get("joins") or []:
            rbase, ralias = self._relation(j.this, ctes)
            rframe, rsrc = self._prefixed(rbase, ralias)
            frame = self._join(frame, scope, rframe, rsrc, j, where_conj, consumed)
        return frame, scope, consumed

    def _join(
        self,
        left: DistFrame,
        scope: Scope,
        right: DistFrame,
        rsrc: Source,
        j: exp.Join,
        where_conj: list[exp.Expression],
        consumed: set[int],
    ) -> DistFrame:
        side = (j.side or "").upper()
        kind = (j.kind or "").upper()
        how = {"LEFT": "left", "RIGHT": "right", "FULL": "full"}.get(side, "inner")
        if kind == "SEMI":
            how = "semi"
        elif kind == "ANTI":
            how = "anti"
        rscope = Scope([rsrc])
        lkeys: list[ir.Expr] = []
        rkeys: list[ir.Expr] = []
        post: list[exp.Expression] = []
        pre_right: list[exp.Expression] = []
        pre_left: list[exp.Expression] = []
        using = j.args.get("using")
        on = j.args.get("on")
        if using:
            for ident in using:
                name = ident.name
                lk, rk = scope.resolve(None, name), rscope.resolve(None, name)
                lkeys.append(lk)
                rkeys.append(rk)
                if how in ("semi", "anti"):
                    continue
                internal_r = rsrc.internal(rsrc.match(name) or name)
                scope.hidden.add(internal_r)
                scope.using[name.lower()] = (
                    ir.FunctionCall("coalesce", (lk, rk))
                    if how == "full"
                    else rk
                    if how == "right"
                    else lk
                )
        elif on is not None:
            for c in _conjuncts(on):
                pair = self._equi(c, scope, rscope)
                if pair is not None:
                    lkeys.append(pair[0])
                    rkeys.append(pair[1])
                    continue
                where = self._sides(c, scope, rscope)
                if where == "right" and how in ("inner", "left", "semi", "anti"):
                    pre_right.append(c)
                elif where == "left" and how in ("inner", "right"):
                    pre_left.append(c)
                elif how == "inner":
                    post.append(c)
                else:
                    raise PlanningError(
                        f"unsupported ON condition for {how.upper()} JOIN: {c.sql(dialect=DIALECT)}"
                    )
        elif how == "inner":  # comma / CROSS JOIN: promote WHERE equalities to join keys
            for c in where_conj:
                if id(c) in consumed:
                    continue
                pair = self._equi(c, scope, rscope)
                if pair is not None:
                    lkeys.append(pair[0])
                    rkeys.append(pair[1])
                    consumed.add(id(c))
        if pre_left:
            left = left.filter(*[ExprTranslator(scope)(c) for c in pre_left])
        if pre_right:
            right = right.filter(*[ExprTranslator(rscope)(c) for c in pre_right])
        if lkeys:
            out = left.join(
                right, left_on=lkeys, right_on=rkeys, how=cast(Any, how), coalesce=False
            )
        elif how == "inner":
            out = left.join(right, how="cross")
        else:
            raise PlanningError(f"{how.upper()} JOIN needs an ON / USING condition")
        if how not in ("semi", "anti"):
            scope.add(rsrc)
        if post:
            out = out.filter(*[ExprTranslator(scope)(c) for c in post])
        return out

    def _equi(self, c: exp.Expression, left: Scope, right: Scope) -> tuple[ir.Expr, ir.Expr] | None:
        if not isinstance(c, exp.EQ):
            return None
        a, b = c.this, c.expression
        sa, sb = self._sides(a, left, right), self._sides(b, left, right)
        if sa == "left" and sb == "right":
            return ExprTranslator(left)(a), ExprTranslator(right)(b)
        if sa == "right" and sb == "left":
            return ExprTranslator(left)(b), ExprTranslator(right)(a)
        return None

    @staticmethod
    def _sides(node: exp.Expression, left: Scope, right: Scope) -> str:
        cols = list(node.find_all(exp.Column))
        if not cols:
            return "none"
        in_l = [left.can_resolve(c.table or None, c.name) for c in cols]
        in_r = [right.can_resolve(c.table or None, c.name) for c in cols]
        if all(in_l) and not any(in_r):
            return "left"
        if all(in_r) and not any(in_l):
            return "right"
        if all(a or b for a, b in zip(in_l, in_r, strict=True)):
            # ambiguous unqualified names count as "both"
            return "both"
        return "unknown"

    # ------------------------------------------------------------------ SELECT
    def _select(self, node: exp.Select, ctes: dict[str, DistFrame]) -> DistFrame:
        frame, scope, consumed = self._from(node, ctes)
        pending: list[tuple[str, DistFrame]] = []

        def scalar(sub: exp.Expression) -> ir.Expr:
            q = self.query(sub.this if isinstance(sub, exp.Subquery) else sub, ctes)
            name = self._fresh("__sq")
            pending.append((name, _scalar_frame(q, name)))
            return ir.col(name)

        def flush(f: DistFrame) -> DistFrame:
            while pending:
                _, q = pending.pop(0)
                f = f.join(q, how="cross")
            return f

        # ---- WHERE (subquery predicates → semi/anti joins)
        where = _arg(node, "where")
        filters: list[ir.Expr] = []
        for c in _conjuncts(where.this) if where is not None else []:
            if id(c) in consumed:
                continue
            handled = self._subquery_predicate(c, frame, scope, ctes)
            if handled is not None:
                frame = handled
                continue
            filters.append(ExprTranslator(scope, scalar_subquery=scalar)(c))
        frame = flush(frame)
        if filters:
            frame = frame.filter(*filters)

        # ---- select list
        items: list[_Item] = []
        for e in node.expressions:
            if isinstance(e, exp.Star):
                items += [_Item(n, expr=x) for x, n in scope.star()]
            elif isinstance(e, exp.Column) and isinstance(e.this, exp.Star):
                items += [_Item(n, expr=x) for x, n in scope.star(e.table)]
            elif isinstance(e, exp.Alias):
                items.append(_Item(e.alias, ast=e.this))
            elif isinstance(e, exp.Column):
                items.append(_Item(e.name, ast=e))
            else:
                items.append(_Item(e.sql(dialect=DIALECT), ast=e))

        group = _arg(node, "group")
        having = _arg(node, "having")
        order = _arg(node, "order")
        grouped = (
            group is not None
            or having is not None
            or any(i.ast is not None and contains_aggregate(i.ast) for i in items)
        )
        order_specs: list[
            tuple[ir.Expr | int, bool, bool]
        ] = []  # (expr | item index, desc, nulls_last)

        if grouped:
            agg = AggContext()
            et = ExprTranslator(scope, agg=agg, scalar_subquery=scalar)
            keys = [self._group_key(g, items, et) for g in (group.expressions if group else [])]
            item_irs = [_item_expr(i, et) for i in items]
            et.aliases = {i.name.lower(): x for i, x in zip(items, item_irs, strict=True)}
            having_ir = et(having.this) if having is not None else None  # may use aliases
            et.aliases = {}
            order_specs = self._order_specs(order, items, et) if order is not None else []
            keymap = {k.key(): f"__g{i}" for i, k in enumerate(keys)}
            rewrite = _rewriter(keymap)
            item_irs = [rewrite(x) for x in item_irs]
            having_ir = rewrite(having_ir) if having_ir is not None else None
            order_specs = [
                (rewrite(e) if isinstance(e, ir.Expr) else e, d, n) for e, d, n in order_specs
            ]
            frame = flush(frame)
            prelude = [{k: rewrite(v) for k, v in stage.items()} for stage in et.prelude]
            named_keys = {f"__g{i}": k for i, k in enumerate(keys)}
            if agg.aggs:
                frame = (
                    frame.group_by(**cast(dict[str, Any], named_keys)).agg(**agg.aggs)
                    if named_keys
                    else frame.select(**agg.aggs)
                )
            elif named_keys:
                frame = frame.select(**named_keys).unique()
            else:
                raise PlanningError("HAVING without aggregation or GROUP BY")
            if having_ir is not None:
                frame = frame.filter(having_ir)
        else:
            et = ExprTranslator(scope, scalar_subquery=scalar)
            item_irs = [_item_expr(i, et) for i in items]
            order_specs = self._order_specs(order, items, et) if order is not None else []
            frame = flush(frame)
            prelude = et.prelude
        for stage in prelude:  # helper columns of RANGE-frame windows (see _range_window)
            frame = frame.with_columns(**stage)

        names = [i.name for i in items]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise PlanningError(
                f"duplicate output column(s) {sorted(dupes)}; alias them (e.g. SELECT a.id AS a_id)"
            )
        distinct = node.args.get("distinct") is not None
        frame = self._project_sort(frame, item_irs, names, order_specs, distinct)
        return self._limit(frame, node)

    def _group_key(self, g: exp.Expression, items: list[_Item], et: ExprTranslator) -> ir.Expr:
        if isinstance(g, exp.Literal) and not g.is_string:
            idx = int(g.this) - 1
            if not 0 <= idx < len(items):
                raise PlanningError(f"GROUP BY position {idx + 1} is out of range")
            item = items[idx]
            return _item_expr(item, et)
        if isinstance(g, exp.Column) and not g.table and not et.scope.can_resolve(None, g.name):
            for item in items:  # GROUP BY select-list alias (Spark groupByAliases)
                if item.name.lower() == g.name.lower() and item.ast is not None:
                    return et(item.ast)
        return et(g)

    def _order_specs(
        self, order: exp.Order, items: list[_Item], et: ExprTranslator
    ) -> list[tuple[ir.Expr | int, bool, bool]]:
        specs: list[tuple[ir.Expr | int, bool, bool]] = []
        for o in order.expressions:
            desc = bool(o.args.get("desc"))
            nulls_first = o.args.get("nulls_first")
            nulls_last = (not nulls_first) if nulls_first is not None else desc
            target = o.this
            idx: int | None = None
            if isinstance(target, exp.Literal) and not target.is_string:
                idx = int(target.this) - 1
            elif isinstance(target, exp.Column) and not target.table:
                # Spark: a select-list output name wins over an input column
                matches = [
                    k for k, it in enumerate(items) if it.name.lower() == target.name.lower()
                ]
                if matches:
                    idx = matches[0]
            if idx is not None:
                if not 0 <= idx < len(items):
                    raise PlanningError(f"ORDER BY position {idx + 1} is out of range")
                specs.append((idx, desc, nulls_last))
            else:
                specs.append((et(target), desc, nulls_last))
        return specs

    def _project_sort(
        self,
        frame: DistFrame,
        exprs: list[ir.Expr],
        names: list[str],
        order: list[tuple[ir.Expr | int, bool, bool]],
        distinct: bool,
    ) -> DistFrame:
        if distinct:
            frame = frame.select(*[e.alias(n) for e, n in zip(exprs, names, strict=True)]).unique()
            if order:
                keys: list[ir.Expr] = []
                for e, _, _ in order:
                    if isinstance(e, int):
                        keys.append(ir.col(names[e]))
                    else:
                        raise PlanningError("ORDER BY with DISTINCT must use selected columns")
                frame = frame.sort(
                    keys, descending=[d for _, d, _ in order], nulls_last=[n for _, _, n in order]
                )
            return frame
        if not order:
            return frame.select(*[e.alias(n) for e, n in zip(exprs, names, strict=True)])
        hidden = {f"__o{i}": e for i, e in enumerate(exprs)}
        sort_keys: list[ir.Expr] = []
        for k, (e, _, _) in enumerate(order):
            if isinstance(e, int):
                sort_keys.append(ir.col(f"__o{e}"))
            else:
                hidden[f"__s{k}"] = e
                sort_keys.append(ir.col(f"__s{k}"))
        frame = frame.with_columns(**hidden).sort(
            sort_keys, descending=[d for _, d, _ in order], nulls_last=[n for _, _, n in order]
        )
        return frame.select(*[ir.col(f"__o{i}").alias(n) for i, n in enumerate(names)])

    def _limit(self, frame: DistFrame, node: exp.Expression) -> DistFrame:
        limit = _arg(node, "limit")
        offset = _arg(node, "offset")
        if limit is None and offset is None:
            return frame
        n = int(literal_value(limit.expression)) if limit is not None else 2**62
        off = int(literal_value(offset.expression)) if offset is not None else 0
        return frame.slice(off, n)

    def _order_limit(
        self, frame: DistFrame, node: exp.Expression, ctes: dict[str, DistFrame]
    ) -> DistFrame:
        order = _arg(node, "order")
        if order is not None:
            scope = Scope([Source("__out", list(frame.columns))])
            et = ExprTranslator(scope)
            items = [_Item(c, expr=ir.col(c)) for c in frame.columns]
            specs = self._order_specs(order, items, et)
            keys = [ir.col(frame.columns[e]) if isinstance(e, int) else e for e, _, _ in specs]
            frame = frame.sort(
                keys, descending=[d for _, d, _ in specs], nulls_last=[n for _, _, n in specs]
            )
        return self._limit(frame, node)

    # ------------------------------------------------------------------ subquery predicates
    def _subquery_predicate(
        self, c: exp.Expression, frame: DistFrame, scope: Scope, ctes: dict[str, DistFrame]
    ) -> DistFrame | None:
        negated = isinstance(c, exp.Not)
        inner = c.this if negated else c
        if isinstance(inner, exp.In) and inner.args.get("query") is not None:
            sub = self.query(inner.args["query"].this, ctes)
            if len(sub.columns) != 1:
                raise PlanningError("IN (subquery) must return exactly one column")
            key = ExprTranslator(scope)(inner.this)
            sc = sub.columns[0]
            if negated:
                # x NOT IN (s) is TRUE only if s is empty, or x is not NULL, s has no NULL and
                # x is not in s; otherwise FALSE or NULL (row dropped).
                from polaray.api.functions import len as count_rows

                n, nulls = self._fresh("__nin_n"), self._fresh("__nin_nulls")
                stats = sub.select(
                    count_rows().cast(pl.Int64).alias(n),
                    ir.col(sc).is_null().cast(pl.Int64).sum().alias(nulls),
                )
                cols = list(frame.columns)
                ok = (ir.col(n) == 0) | (key.is_not_null() & (ir.col(nulls) == 0))
                kept = frame.join(stats, how="cross").filter(ok).select(*cols)
                return kept.join(
                    sub.filter(ir.col(sc).is_not_null()), left_on=key, right_on=sc, how="anti"
                )
            return frame.join(sub, left_on=key, right_on=sc, how="semi")
        if isinstance(inner, exp.Exists):
            return self._exists(inner.this, frame, scope, ctes, anti=negated)
        return None

    def _exists(
        self,
        sub: exp.Expression,
        frame: DistFrame,
        outer: Scope,
        ctes: dict[str, DistFrame],
        *,
        anti: bool,
    ) -> DistFrame:
        if not isinstance(sub, exp.Select) or _arg(sub, "group") is not None:
            raise PlanningError("EXISTS supports a plain SELECT … FROM … WHERE subquery")
        inner_frame, inner_scope, consumed = self._from(sub, ctes)
        okeys: list[ir.Expr] = []
        ikeys: list[ir.Expr] = []
        filters: list[ir.Expr] = []
        where = _arg(sub, "where")
        for c in _conjuncts(where.this) if where is not None else []:
            if id(c) in consumed:
                continue
            if self._sides(c, inner_scope, Scope()) == "left" or not list(c.find_all(exp.Column)):
                filters.append(ExprTranslator(inner_scope)(c))
                continue
            pair = self._equi(c, outer, inner_scope)
            if pair is None:
                raise PlanningError(
                    f"unsupported correlated EXISTS condition: {c.sql(dialect=DIALECT)}"
                )
            okeys.append(pair[0])
            ikeys.append(pair[1])
        if filters:
            inner_frame = inner_frame.filter(*filters)
        if not okeys:  # uncorrelated: keep all or nothing
            from polaray.api.functions import len as count_rows

            cnt = inner_frame.select(count_rows().alias("__exists_n"))
            cond = ir.col("__exists_n") == 0 if anti else ir.col("__exists_n") > 0
            cols = list(frame.columns)
            return frame.join(cnt, how="cross").filter(cond).select(*cols)
        return frame.join(
            inner_frame, left_on=okeys, right_on=ikeys, how="anti" if anti else "semi"
        )

    # ------------------------------------------------------------------ set operations / VALUES
    def _setop(self, node: exp.Expression, ctes: dict[str, DistFrame]) -> DistFrame:
        from polaray.api.frame import concat

        left = self.query(node.this, ctes)
        right = self.query(node.expression, ctes)
        if len(left.columns) != len(right.columns):
            raise PlanningError(
                f"set operation inputs have {len(left.columns)} and {len(right.columns)} columns"
            )
        right = right.select(
            *[ir.col(r).alias(lc) for lc, r in zip(left.columns, right.columns, strict=True)]
        )
        distinct = bool(node.args.get("distinct", True))
        if isinstance(node, exp.Union):
            out = concat([left, right], how="vertical_relaxed")
            return out.unique() if distinct else out
        if not distinct:
            raise PlanningError(f"{type(node).__name__.upper()} ALL is not supported")
        how = "semi" if isinstance(node, exp.Intersect) else "anti"
        return left.unique().join(right, on=list(left.columns), how=how, nulls_equal=True)

    def _values(self, node: exp.Values) -> DistFrame:
        """VALUES rows: any constant expressions (typed literals, CAST, arithmetic)."""
        tuples = [t.expressions for t in node.expressions]
        width = len(tuples[0]) if tuples else 0
        if any(len(t) != width for t in tuples):
            raise PlanningError("VALUES rows must all have the same number of columns")
        names = [f"col{i + 1}" for i in range(width)]
        alias = node.args.get("alias")
        if isinstance(alias, exp.TableAlias) and alias.columns:
            names = [c.name for c in alias.columns]
        et = ExprTranslator(Scope())
        if all(isinstance(v, (exp.Literal, exp.Boolean, exp.Null)) for t in tuples for v in t):
            data = {n: [literal_value(t[i]) for t in tuples] for i, n in enumerate(names)}
            return self.s.from_polars(pl.DataFrame(data, strict=False))
        frames = [
            pl.select(*[et(v).to_polars().alias(n) for v, n in zip(t, names, strict=True)])
            for t in tuples
        ]
        return self.s.from_polars(pl.concat(frames, how="vertical_relaxed"))

    # ================================================================== DDL / DML
    def _ident(self, table: exp.Expression) -> str:
        if isinstance(table, exp.Schema):
            table = table.this
        assert isinstance(table, exp.Table)
        parts = [p for p in (table.db, table.name) if p]
        if len(parts) == 1 and self.s.current_namespace:
            parts.insert(0, self.s.current_namespace)
        return ".".join(parts)

    def _create(self, node: exp.Create) -> Any:
        kind = str(node.args.get("kind") or "").upper()
        if kind == "VIEW":
            props = node.args.get("properties")
            temporary = props is not None and any(
                isinstance(p, exp.TemporaryProperty) for p in props.expressions
            )
            if not temporary:
                raise PlanningError("only TEMPORARY views are supported")
            name = node.this.name
            if name.lower() in self.s.views and not node.args.get("replace"):
                raise PlanningError(f"temp view {name} already exists")
            self.s.register(name, self.query(node.expression, {}))
            return None
        if kind != "TABLE":
            raise PlanningError(f"CREATE {kind} is not supported")
        ident = self._ident(node.this)
        partition_by, properties = self._table_properties(node)
        exists = self.s.table_exists(ident)
        if exists and node.args.get("exists"):
            return None
        if exists and node.args.get("replace"):
            self.s.drop_table(ident)
            exists = False
        if node.expression is not None:  # CTAS
            if isinstance(node.this, exp.Schema) and node.this.expressions:
                raise PlanningError("CREATE TABLE … AS SELECT takes no column list")
            frame = self.query(node.expression, {})
            return frame.write_iceberg(
                ident, mode="error_if_exists", partition_by=partition_by or None,
                properties=properties or None,
            )  # fmt: skip
        if not isinstance(node.this, exp.Schema):
            raise PlanningError("CREATE TABLE needs a column list or AS SELECT")
        schema: dict[str, pl.DataType] = {}
        required: set[str] = set()
        for cd in node.this.expressions:
            if not isinstance(cd, exp.ColumnDef):
                continue
            schema[cd.name] = sql_type(cd.args["kind"])
            for cons in cd.args.get("constraints") or []:
                if isinstance(cons.args.get("kind"), exp.NotNullColumnConstraint):
                    required.add(cd.name)
        return self.s.create_table(
            ident, pl.Schema(schema), partition_by=partition_by or None,
            properties=properties or None, required=required or None,
        )  # fmt: skip

    def _table_properties(self, node: exp.Create) -> tuple[list[Any], dict[str, str]]:
        from polaray.iceberg import ddl

        partition_by: list[Any] = []
        properties: dict[str, str] = {}
        props = node.args.get("properties")
        for p in props.expressions if props is not None else []:
            if isinstance(p, exp.FileFormatProperty):
                fmt = (
                    p.this.name.lower()
                    if isinstance(p.this, exp.Expression)
                    else str(p.this).lower()
                )
                if fmt not in ("iceberg", ""):
                    raise PlanningError(f"USING {fmt}: only Iceberg tables are supported")
            elif isinstance(p, exp.PartitionedByProperty):
                for f in p.this.expressions:
                    partition_by.append(self._partition_field(f, ddl))
            elif isinstance(p, exp.SchemaCommentProperty):
                properties["comment"] = str(literal_value(p.this))
            elif isinstance(p, (exp.TemporaryProperty, exp.ExternalProperty)):
                raise PlanningError(f"CREATE {p.sql(dialect=DIALECT)} TABLE is not supported")
            elif isinstance(p, exp.LocationProperty):
                raise PlanningError(
                    "LOCATION is not supported: tables are created in the catalog's warehouse"
                )
            elif type(p) is exp.Property:  # TBLPROPERTIES ('k' = 'v')
                properties[str(literal_value(p.this))] = str(literal_value(p.args["value"]))
            else:
                raise PlanningError(f"unsupported table option: {p.sql(dialect=DIALECT)}")
        return partition_by, properties

    def _partition_field(self, f: exp.Expression, ddl: Any) -> Any:
        if isinstance(f, (exp.Identifier, exp.Column)):
            return f.name
        name = type(f).__name__
        if name == "PartitionedByBucket":
            return ddl.bucket(int(literal_value(f.expression)), f.this.name)
        if name in ("PartitionByTruncate", "PartitionedByTruncate"):
            return ddl.truncate(int(literal_value(f.expression)), f.this.name)
        if isinstance(f, exp.Anonymous):
            fname = str(f.this).lower()
            args = f.expressions
            if fname in _TRANSFORMS and len(args) == 1:
                return getattr(ddl, _TRANSFORMS[fname])(args[0].name)
            if fname in ("bucket", "truncate") and len(args) == 2:
                lit_ = next(a for a in args if isinstance(a, exp.Literal))
                colm = next(a for a in args if not isinstance(a, exp.Literal))
                return getattr(ddl, fname)(int(literal_value(lit_)), colm.name)
        if type(f).__name__ in ("Year", "Month", "Day", "Hour"):
            return getattr(ddl, type(f).__name__.lower())(f.this.name)
        raise PlanningError(f"unsupported partition transform: {f.sql(dialect=DIALECT)}")

    def _insert(self, node: exp.Insert) -> Any:
        """``INSERT INTO|OVERWRITE t [PARTITION (…)] [(cols)] <query>``.

        Columns are matched by position (table order, or the column list). ``PARTITION
        (c = v)`` fixes ``c`` for every row and is left out of the query's columns;
        ``OVERWRITE`` then replaces only rows with ``c = v``. With only dynamic partition
        columns (``PARTITION (c)``) the partitions present in the new data are replaced; with
        no PARTITION clause the whole table is replaced.
        """
        target = node.this
        table = target.this if isinstance(target, exp.Schema) else target
        cols = [i.name for i in target.expressions] if isinstance(target, exp.Schema) else None
        handle = self.s.iceberg_table(self._ident(target))
        table_cols = list(handle.schema.names())

        def table_col(name: str) -> str:
            hits = [c for c in table_cols if c.lower() == name.lower()]
            if not hits:
                raise ir.ColumnNotFoundError(name, table_cols)
            return hits[0]

        static: dict[str, Any] = {}
        dynamic: list[str] = []
        partition = table.args.get("partition") if isinstance(table, exp.Table) else None
        for e in partition.expressions if partition is not None else []:
            if isinstance(e, exp.EQ) and isinstance(e.this, exp.Column):
                static[table_col(e.this.name)] = literal_value(e.expression)
            elif isinstance(e, exp.Column):
                dynamic.append(table_col(e.name))
            else:
                raise PlanningError(f"unsupported PARTITION entry: {e.sql(dialect=DIALECT)}")
        if cols is not None:
            targets = [table_col(c) for c in cols]
            if clash := [c for c in targets if c in static]:
                raise PlanningError(f"column(s) {clash} are set by the PARTITION clause")
        else:
            targets = [c for c in table_cols if c not in static]
        src = self.query(node.expression, {})
        if len(src.columns) != len(targets):
            raise PlanningError(
                f"INSERT provides {len(src.columns)} column(s) but {len(targets)} are expected"
            )
        frame = src.select(
            *[ir.col(s).alias(t) for s, t in zip(src.columns, targets, strict=True)],
            *[ir.lit(v).alias(c) for c, v in static.items()],
        )
        if not node.args.get("overwrite"):
            return handle.append(frame)
        if static:
            where: ir.Expr | None = None
            for c, v in static.items():
                cond = ir.col(c).is_null() if v is None else ir.col(c) == v
                where = cond if where is None else where & cond
            return handle.overwrite(frame, where=where)
        if dynamic:
            return handle.overwrite_partitions(frame)
        return handle.overwrite(frame)

    def _table_scope(self, table: exp.Table, handle: Any, prefix: str = "") -> Scope:
        alias = table.alias or table.name
        return Scope([Source(alias, list(handle.schema.names()), prefix=prefix)])

    def _dml_translator(self, scope: Scope) -> ExprTranslator:
        """Expressions for DELETE/UPDATE predicates: ``IN (subquery)`` is evaluated up front
        (uncorrelated) and becomes a value list the copy-on-write planner can use."""

        def materialize(query: exp.Expression) -> list[Any]:
            q = self.query(query.this if isinstance(query, exp.Subquery) else query, {})
            if len(q.columns) != 1:
                raise PlanningError("IN (subquery) must return exactly one column")
            return q.unique().collect()[q.columns[0]].to_list()

        return ExprTranslator(scope, in_subquery=materialize)

    def _delete(self, node: exp.Delete) -> Any:
        handle = self.s.iceberg_table(self._ident(node.this))
        where = _arg(node, "where")
        if where is None:
            empty = self.s.from_polars(pl.DataFrame(schema=handle.schema))
            return handle.overwrite(empty)
        return handle.delete(self._dml_translator(self._table_scope(node.this, handle))(where.this))

    def _update(self, node: exp.Update) -> Any:
        handle = self.s.iceberg_table(self._ident(node.this))
        scope = self._table_scope(node.this, handle)
        et = self._dml_translator(scope)
        assignments: dict[str, ir.Expr] = {}
        for a in node.expressions:
            if not isinstance(a, exp.EQ) or not isinstance(a.this, exp.Column):
                raise PlanningError(f"unsupported SET clause: {a.sql(dialect=DIALECT)}")
            target = scope.resolve(a.this.table or None, a.this.name)
            assert isinstance(target, ir.Column)
            assignments[target.name] = et(a.expression)
        where = _arg(node, "where")
        return handle.update(assignments, where=et(where.this) if where is not None else None)

    def _merge(self, node: exp.Merge) -> Any:
        handle = self.s.iceberg_table(self._ident(node.this))
        tcols = list(handle.schema.names())
        talias = node.this.alias or node.this.name
        using = node.args["using"]
        sframe, salias = self._relation(using, {})
        scope = Scope(
            [
                Source(talias, tcols, prefix="target"),
                Source(salias, list(sframe.columns), prefix="source"),
            ]
        )
        tscope = Scope([scope.sources[0]])
        sscope = Scope([scope.sources[1]])
        on_t: list[str] = []
        on_s: list[str] = []
        for c in _conjuncts(node.args["on"]):
            pair = self._equi(c, tscope, sscope)
            if pair is None or not all(isinstance(x, ir.Column) for x in pair):
                raise PlanningError(
                    f"MERGE ON must be equalities of columns: {c.sql(dialect=DIALECT)}"
                )
            lcol, rcol = cast(ir.Column, pair[0]), cast(ir.Column, pair[1])
            on_t.append(lcol.name.removeprefix("target."))
            on_s.append(rcol.name.removeprefix("source."))
        builder = handle.merge(sframe, on=on_t, source_on=on_s)
        et = ExprTranslator(scope)
        update_cond: ir.Expr | None = None
        seen_update = False
        for w in node.args["whens"].expressions:
            cond = et(w.args["condition"]) if w.args.get("condition") is not None else None
            then = w.args["then"]
            if w.args.get("source"):
                raise PlanningError("WHEN NOT MATCHED BY SOURCE is not supported")
            if w.args.get("matched"):
                if isinstance(then, exp.Var) and then.name.upper() == "DELETE":
                    if seen_update and update_cond is None:
                        raise PlanningError(
                            "MERGE: DELETE clause after an unconditional UPDATE is unreachable"
                        )
                    if seen_update and update_cond is not None:  # first matching clause wins
                        cond = (
                            cond if cond is not None else ir.lit(True)
                        ) & ~update_cond.fill_null(False)
                    builder.when_matched_delete(cond)
                elif isinstance(then, exp.Update):
                    if seen_update:
                        raise PlanningError("MERGE supports one WHEN MATCHED THEN UPDATE clause")
                    seen_update, update_cond = True, cond
                    if len(then.expressions) == 1 and isinstance(then.expressions[0], exp.Star):
                        builder.when_matched_update_all(cond)
                    else:
                        sets: dict[str, ir.Expr] = {}
                        for a in then.expressions:
                            target = tscope.resolve(a.this.table or None, a.this.name)
                            assert isinstance(target, ir.Column)
                            sets[target.name.removeprefix("target.")] = et(a.expression)
                        builder.when_matched_update(sets, cond)
                else:
                    raise PlanningError(f"unsupported MERGE action: {then.sql(dialect=DIALECT)}")
            else:
                if not isinstance(then, exp.Insert):
                    raise PlanningError(f"unsupported MERGE action: {then.sql(dialect=DIALECT)}")
                if isinstance(then.this, exp.Star):
                    builder.when_not_matched_insert_all(cond)
                else:
                    names = [c.name for c in then.this.expressions]
                    values = [et(v) for v in then.expression.expressions]
                    builder.when_not_matched_insert(dict(zip(names, values, strict=True)), cond)
        return builder.execute()

    def _drop(self, node: exp.Drop) -> Any:
        kind = str(node.args.get("kind") or "").upper()
        for t in node.args.get("tables") or [node.this]:
            if kind == "VIEW":
                if t.name.lower() in self.s.views:
                    self.s.unregister(t.name)
                elif not node.args.get("exists"):
                    raise PlanningError(f"view {t.name} does not exist")
                continue
            ident = self._ident(t)
            if not self.s.table_exists(ident):
                if node.args.get("exists"):
                    continue
                raise PlanningError(f"table {ident} does not exist")
            self.s.drop_table(ident, purge=bool(node.args.get("purge")))
        return None

    def _describe(self, node: exp.Describe) -> DistFrame:
        target = node.this
        if isinstance(target, exp.Table) and not target.db and target.name.lower() in self.s.views:
            schema = self.s.views[target.name.lower()].schema
        else:
            schema = self.s.iceberg_table(self._ident(target)).schema
        return self.s.from_polars(
            {"col_name": list(schema.names()), "data_type": [str(t) for t in schema.dtypes()]}
        )

    # ------------------------------------------------------------------ EXPLAIN / SHOW
    def _explain(self, sql: str) -> str:
        m = re.match(
            r"\s*EXPLAIN\s+(?:(ANALYZE|EXTENDED|FORMATTED|COST|CODEGEN)\s+)?(.*)", sql, re.I | re.S
        )
        assert m is not None
        mode = (m.group(1) or "").upper()
        frame = self.query(cast(exp.Expression, sqlglot.parse_one(m.group(2), read=DIALECT)), {})
        text = frame.explain(iceberg=True)
        if mode == "ANALYZE":
            res = frame.execute(profile=True)
            text += "\n\n== Execution profile ==\n" + res.profile()
        return text

    def _show(self, sql: str) -> DistFrame:
        m = re.match(r"\s*SHOW\s+(\w+)(?:\s+(?:IN|FROM)\s+([\w.`]+))?", sql, re.I)
        if m is None:
            raise PlanningError(f"unsupported SHOW statement: {sql.strip()}")
        what = m.group(1).upper()
        if what in ("NAMESPACES", "DATABASES", "SCHEMAS"):
            return self.s.from_polars({"namespace": self.s.list_namespaces()})
        if what == "TABLES":
            ns = (m.group(2) or self.s.current_namespace or "").strip("`")
            if not ns:
                raise PlanningError("SHOW TABLES needs IN <namespace> (or USE <namespace>)")
            tables = self.s.list_tables(ns)
            return self.s.from_polars(
                {"namespace": [ns] * len(tables), "table": [t.split(".")[-1] for t in tables]}
            )
        if what == "VIEWS":
            return self.s.from_polars({"view": sorted(self.s.views)})
        raise PlanningError(f"unsupported SHOW {what}")


# ======================================================================= helpers
def _scalar_frame(q: DistFrame, name: str) -> DistFrame:
    """One row holding a scalar subquery's value: NULL when it returns no rows, an execution
    error when it returns more than one (as Spark)."""
    from polaray.api.functions import len as count_rows

    if len(q.columns) != 1:
        raise PlanningError("a scalar subquery must return exactly one column")
    n = f"{name}_n"
    one = q.select(ir.col(q.columns[0]).first().alias(name), count_rows().alias(n))
    # the strict cast of the message fails at run time only when the subquery has > 1 row
    guard = (
        ir.when(ir.col(n) > 1)
        .then(ir.lit("scalar subquery returned more than one row"))
        .otherwise(ir.lit("0"))
        .cast(pl.Int8, strict=True)
    )
    return one.filter(guard == 0).select(name)


def _item_expr(item: _Item, et: ExprTranslator) -> ir.Expr:
    if item.expr is not None:
        return item.expr
    assert item.ast is not None
    return et(item.ast)


def _rewriter(keymap: dict[tuple[Any, ...], str]) -> Any:
    def rep(e: ir.Expr) -> ir.Expr:
        k = e.key()
        if k in keymap:
            return ir.col(keymap[k])
        if isinstance(e, ir.Column):
            if e.name.startswith(("__a", "__sq", "__w")):
                return e
            raise PlanningError(
                f"column {e.name.split('.', 1)[-1]!r} must appear in GROUP BY or be aggregated"
            )
        kids = e.children()
        return e.with_children([rep(c) for c in kids]) if kids else e

    return rep


def _time_travel(table: exp.Table) -> dict[str, Any]:
    version = table.args.get("version")
    if version is None:
        return {}
    kind = str(version.this).upper()
    value = literal_value(version.expression)
    if kind == "TIMESTAMP":
        return {"as_of": str(value)}
    if isinstance(value, int):
        return {"snapshot_id": value}
    return {"ref": str(value)}


def _split_statements(sql: str) -> list[str]:
    """Split on top-level semicolons using sqlglot's tokenizer (so quotes, escapes and
    comments are handled); each statement's text excludes surrounding comments."""
    from sqlglot.dialects.dialect import Dialect
    from sqlglot.tokens import TokenType

    try:
        tokens = Dialect.get_or_raise(DIALECT).tokenize(sql)
    except sqlglot.errors.TokenError as e:
        raise PlanningError(f"SQL parse error: {e}") from None
    parts: list[str] = []
    start: int | None = None
    end = 0
    for tok in tokens:
        if tok.token_type == TokenType.SEMICOLON:
            if start is not None:
                parts.append(sql[start : end + 1])
            start = None
            continue
        if start is None:
            start = tok.start
        end = tok.end
    if start is not None:
        parts.append(sql[start : end + 1])
    return parts
