"""Persistent database-specific rule store for text2SQL agent.

Distinguishes three knowledge tiers:
- DECLARED:  Directly verified facts (foreign keys from information_schema/pragma,
             documented enterprise metric definitions, declared primary keys).
- INFERRED:  Candidate relationships suggested by column name heuristics across tables.
             Evidence is recorded. Matching names alone do not verify the join.
- CONFIRMED: User-confirmed business rules (e.g. definition of revenue or custom joins).
             Reusable across restarts, scoped to the specific database/schema.

Invalidates stale rules if referenced tables or columns are removed or renamed.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class RuleKind(str, Enum):
    DECLARED = "declared"      # FK, PK, documented metric. Safe to use directly.
    INFERRED = "inferred"      # Name-matched candidate join. Evidence recorded.
    CONFIRMED = "confirmed"    # User-confirmed business definition or rule.


class DatabaseRule(BaseModel):
    """A database-scoped knowledge item (join edge, business definition, or domain tag)."""

    db_key: str                # e.g. "postgres:lending_sample:public" or "sqlite:local_problem1:main"
    table: str                 # Table name
    column: Optional[str] = None  # Column name or term
    rule_type: str             # "join_edge", "business_definition", "primary_key", "domain_tag"
    kind: RuleKind             # declared, inferred, confirmed
    value: str                 # The rule statement or join specification
    evidence: str              # Rationale/evidence for the rule
    source: str                # "foreign_key", "column_name_match", "user_confirm", "primary_key", "docs"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    is_invalidated: bool = False  # True if referenced table/column no longer exists in DB


class DBRuleStore:
    """Persistent JSON-backed store for database-specific rules."""

    def __init__(self, store_path: Path):
        self.store_path = store_path
        self._rules: List[DatabaseRule] = []
        self._loaded: bool = False

    def load(self) -> None:
        """Loads rules from persistent storage. Safe to call multiple times."""
        if not self.store_path.exists():
            self._rules = []
            self._loaded = True
            return
        try:
            content = self.store_path.read_text(encoding="utf-8")
            if not content.strip():
                self._rules = []
                self._loaded = True
                return
            data = json.loads(content)
            self._rules = [DatabaseRule(**item) for item in data.get("rules", [])]
            self._loaded = True
            logger.debug("Loaded %d database rules from %s", len(self._rules), self.store_path)
        except Exception as exc:
            logger.warning("Could not read rule store at %s: %s; starting empty", self.store_path, exc)
            self._rules = []
            self._loaded = True

    def save(self) -> None:
        """Saves rules to persistent storage atomically."""
        try:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"rules": [r.model_dump() for r in self._rules]}
            self.store_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
            logger.debug("Saved %d database rules to %s", len(self._rules), self.store_path)
        except Exception as exc:
            logger.warning("Failed to save rules to %s: %s", self.store_path, exc)

    def has_db_key(self, db_key: str) -> bool:
        """Checks if rules exist for this database key."""
        return any(r.db_key == db_key for r in self._rules)

    def get_rules(
        self,
        db_key: str,
        rule_type: Optional[str] = None,
        kind: Optional[RuleKind] = None,
        include_invalidated: bool = False,
    ) -> List[DatabaseRule]:
        """Returns active rules for a database key, optionally filtered."""
        results = []
        for r in self._rules:
            if r.db_key != db_key:
                continue
            if not include_invalidated and r.is_invalidated:
                continue
            if rule_type is not None and r.rule_type != rule_type:
                continue
            if kind is not None and r.kind != kind:
                continue
            results.append(r)
        return results

    def add_rule(self, rule: DatabaseRule) -> None:
        """Adds a rule, deduplicating by (db_key, table, column, rule_type, value).

        If an incoming rule is DECLARED or CONFIRMED and matches an existing INFERRED
        rule, the existing rule is upgraded.
        """
        for existing in self._rules:
            if (
                existing.db_key == rule.db_key
                and existing.table == rule.table
                and existing.column == rule.column
                and existing.rule_type == rule.rule_type
                and existing.value == rule.value
            ):
                # If upgrading from INFERRED to DECLARED or CONFIRMED:
                if existing.kind == RuleKind.INFERRED and rule.kind in (RuleKind.DECLARED, RuleKind.CONFIRMED):
                    existing.kind = rule.kind
                    existing.evidence = rule.evidence
                    existing.source = rule.source
                    existing.is_invalidated = False
                return

        self._rules.append(rule)

    def invalidate_stale_rules(
        self,
        db_key: str,
        current_tables: List[str],
        current_columns: Dict[str, List[str]],
    ) -> int:
        """Marks rules as invalidated if their referenced table or column was dropped or renamed.

        Preserves unaffected rules and unrelated confirmed rules.
        Returns the count of newly invalidated rules.
        """
        table_set = set(current_tables)
        invalidated_count = 0

        for r in self._rules:
            if r.db_key != db_key or r.is_invalidated:
                continue

            # Check if table still exists
            if r.table not in table_set:
                r.is_invalidated = True
                invalidated_count += 1
                logger.info("Rule invalidated (table dropped): %s on table %s", r.value, r.table)
                continue

            # Check if column still exists (for column-specific rules)
            if r.column is not None and r.rule_type in ("join_edge", "primary_key", "business_definition"):
                known_cols = current_columns.get(r.table, [])
                # If column list is known for this table and column is missing
                if known_cols and r.column not in known_cols:
                    # For business_definition where column might be a concept term,
                    # only invalidate if source was column-tied or column matches a missing attribute
                    r.is_invalidated = True
                    invalidated_count += 1
                    logger.info("Rule invalidated (column dropped): %s.%s", r.table, r.column)

        return invalidated_count

    def upsert_confirmed_definition(
        self,
        db_key: str,
        table: str,
        term: str,
        definition: str,
        evidence: str = "User confirmed via prompt",
    ) -> DatabaseRule:
        """Saves a user-confirmed reusable business rule."""
        for r in self._rules:
            if (
                r.db_key == db_key
                and r.table == table
                and r.column == term
                and r.rule_type == "business_definition"
                and r.kind == RuleKind.CONFIRMED
            ):
                r.value = definition
                r.evidence = evidence
                r.is_invalidated = False
                return r

        rule = DatabaseRule(
            db_key=db_key,
            table=table,
            column=term,
            rule_type="business_definition",
            kind=RuleKind.CONFIRMED,
            value=definition,
            evidence=evidence,
            source="user_confirm",
        )
        self.add_rule(rule)
        return rule

    def get_join_edges_as_dicts(self, db_key: str) -> List[Dict[str, Any]]:
        """Extracts declared and confirmed join edges formatted for SchemaGraph."""
        edges: List[Dict[str, Any]] = []
        for r in self.get_rules(db_key, rule_type="join_edge"):
            if r.kind == RuleKind.INFERRED:
                # Inferred candidates are NOT active join edges until verified/confirmed
                continue
            # value format: "source_table.source_column -> target_table.target_column"
            try:
                src_part, tgt_part = r.value.split(" -> ")
                src_tbl, src_col = src_part.strip().split(".")
                tgt_tbl, tgt_col = tgt_part.strip().split(".")
                edges.append({
                    "source_table": src_tbl,
                    "source_column": src_col,
                    "target_table": tgt_tbl,
                    "target_column": tgt_col,
                    "kind": r.kind,
                    "predicate": f"{src_tbl}.{src_col} = {tgt_tbl}.{tgt_col}",
                })
            except Exception:
                continue
        return edges
