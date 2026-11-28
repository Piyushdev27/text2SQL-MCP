"""Automatic database-specific rule discovery and persistence.

Inspects live database metadata on first connection:
- Tables, columns, data types, PKs, FKs, and table comments/descriptions.
- Declared facts: Foreign keys from information_schema/pragma, primary keys, documented metrics.
- Inferred candidates: Cross-table matching column names (evidence recorded; not auto-verified).
- User-confirmed rules: Preserved and reloaded across restarts.
- Stale rule invalidation: If tables or columns are removed/renamed, affected rules are stopped.
- Deduplication: Idempotent discovery; unchanged databases do not produce duplicate entries.
"""
from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set

from src.db_rule_store import DatabaseRule, DBRuleStore, RuleKind
from src.schema_graph import JoinEdge, LENDING_RELATIONAL_EDGES
from src.schema_inspector import ForeignKeyMetadata, SchemaInspector

logger = logging.getLogger(__name__)


class DatabaseSchemaDiscovery:
    """Discovers schema structure, foreign keys, and candidate join rules from database metadata."""

    def __init__(self, store: DBRuleStore, inspector: SchemaInspector):
        self.store = store
        self.inspector = inspector

    def discover_and_persist(
        self,
        db_key: str,
        force_refresh: bool = False,
    ) -> None:
        """Runs rule discovery on the target database and persists results.

        If db_key is already present in store and not force_refresh, it checks for schema
        drift / column removals and updates only what changed without duplicating.
        """
        logger.info("SchemaDiscovery: discovering rules for '%s' (force_refresh=%s)", db_key, force_refresh)

        try:
            tables = self.inspector.get_table_names()
        except Exception as exc:
            logger.warning("SchemaDiscovery: unable to fetch table names for %s: %s", db_key, exc)
            # If live DB fails, seed default declared edges if matching lending_sample
            if "lending_sample" in db_key:
                self._seed_hardcoded_edges(db_key)
                self.store.save()
            return

        # Fetch columns and build column index
        table_columns: Dict[str, List[str]] = {}
        col_to_tables: Dict[str, List[str]] = defaultdict(list)

        for table in tables:
            try:
                cols = self.inspector.get_table_columns(table)
                cnames = [c["name"] for c in cols]
                table_columns[table] = cnames
                for cn in cnames:
                    col_to_tables[cn].append(table)
            except Exception as exc:
                logger.debug("SchemaDiscovery: failed to get columns for table '%s': %s", table, exc)
                table_columns[table] = []

        # 1. DECLARED: Primary Keys
        for table in tables:
            try:
                cols = self.inspector.get_table_columns(table)
                for c in cols:
                    if c.get("is_primary_key"):
                        self.store.add_rule(DatabaseRule(
                            db_key=db_key,
                            table=table,
                            column=c["name"],
                            rule_type="primary_key",
                            kind=RuleKind.DECLARED,
                            value=f"{table}.{c['name']}",
                            evidence=f"Primary key identified on {table}.{c['name']}",
                            source="primary_key",
                        ))
            except Exception:
                pass

        # 2. DECLARED: Foreign Keys from Live Database Constraints
        for table in tables:
            try:
                fks = self.inspector.get_foreign_keys(table)
                for fk in fks:
                    edge_str = f"{fk.source_table}.{fk.source_column} -> {fk.target_table}.{fk.target_column}"
                    evidence_str = (
                        f"Foreign key constraint '{fk.constraint_name or 'unnamed'}' "
                        f"linking {fk.source_table}.{fk.source_column} to {fk.target_table}.{fk.target_column}"
                    )
                    self.store.add_rule(DatabaseRule(
                        db_key=db_key,
                        table=fk.source_table,
                        column=fk.source_column,
                        rule_type="join_edge",
                        kind=RuleKind.DECLARED,
                        value=edge_str,
                        evidence=evidence_str,
                        source="foreign_key",
                    ))
            except Exception as exc:
                logger.debug("SchemaDiscovery: error fetching foreign keys for %s: %s", table, exc)

        # 3. Seed domain-expert declared edges if working on lending_sample
        if "lending_sample" in db_key:
            self._seed_hardcoded_edges(db_key)

        # 4. INFERRED: Candidate relationships suggested by matching column names
        # Filter out generic column names that match across tables but aren't good joins
        skip_col_names = {"id", "created_at", "updated_at", "created_ts", "updated_ts", "name", "status", "type", "description"}
        for col_name, tbls in col_to_tables.items():
            if len(tbls) < 2 or col_name.lower() in skip_col_names:
                continue

            for i in range(len(tbls)):
                for j in range(i + 1, len(tbls)):
                    t1, t2 = tbls[i], tbls[j]
                    edge_str = f"{t1}.{col_name} -> {t2}.{col_name}"

                    # Only add as INFERRED if no DECLARED or CONFIRMED rule already exists
                    existing = [
                        r for r in self.store.get_rules(db_key, rule_type="join_edge")
                        if r.table == t1 and r.column == col_name and r.kind in (RuleKind.DECLARED, RuleKind.CONFIRMED)
                    ]
                    if not existing:
                        evidence_msg = (
                            f"Column '{col_name}' exists in both '{t1}' and '{t2}'. "
                            "Inferred candidate relationship: matching column names are insufficient "
                            "to verify join correctness without foreign key constraint or explicit confirmation."
                        )
                        self.store.add_rule(DatabaseRule(
                            db_key=db_key,
                            table=t1,
                            column=col_name,
                            rule_type="join_edge",
                            kind=RuleKind.INFERRED,
                            value=edge_str,
                            evidence=evidence_msg,
                            source="column_name_match",
                        ))

        # 5. Invalidate stale rules referencing tables or columns that no longer exist
        self.store.invalidate_stale_rules(db_key, tables, table_columns)

        # 6. Persist to storage
        self.store.save()
        total_rules = len(self.store.get_rules(db_key))
        logger.info("SchemaDiscovery: completed discovery for '%s'; active rules: %d", db_key, total_rules)

    def _seed_hardcoded_edges(self, db_key: str) -> None:
        """Seeds known domain join edges for lending_sample as DECLARED facts."""
        for edge in LENDING_RELATIONAL_EDGES:
            val = f"{edge.source_table}.{edge.source_column} -> {edge.target_table}.{edge.target_column}"
            self.store.add_rule(DatabaseRule(
                db_key=db_key,
                table=edge.source_table,
                column=edge.source_column,
                rule_type="join_edge",
                kind=RuleKind.DECLARED,
                value=val,
                evidence=f"Declared domain relational join: {edge.join_predicate}",
                source="hardcoded_graph",
            ))

    def get_declared_and_confirmed_join_edges(self, db_key: str) -> List[JoinEdge]:
        """Returns JoinEdge instances for all DECLARED and CONFIRMED join rules."""
        edges: List[JoinEdge] = []
        seen: Set[str] = set()

        for r in self.store.get_rules(db_key, rule_type="join_edge"):
            if r.kind == RuleKind.INFERRED or r.is_invalidated:
                continue

            try:
                src_part, tgt_part = r.value.split(" -> ")
                src_tbl, src_col = src_part.strip().split(".")
                tgt_tbl, tgt_col = tgt_part.strip().split(".")
                pred = f"{src_tbl}.{src_col} = {tgt_tbl}.{tgt_col}"
                if pred in seen:
                    continue
                seen.add(pred)
                edges.append(JoinEdge(
                    source_table=src_tbl,
                    source_column=src_col,
                    target_table=tgt_tbl,
                    target_column=tgt_col,
                    relationship="many-to-one",
                    join_predicate=pred,
                ))
            except Exception:
                continue

        return edges
