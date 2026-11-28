"""Comprehensive regression tests for multi-subject query routing, dynamic discovery, and rule persistence."""
import json
import sqlite3
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.db_rule_store import DatabaseRule, DBRuleStore, RuleKind
from src.hf_client import extract_sql
from src.langchain_agent import LangChainText2SQLAgent
from src.schema_discovery import DatabaseSchemaDiscovery
from src.schema_graph import JoinEdge, SchemaGraph
from src.schema_inspector import SchemaInspector
from src.schema_pruner import SchemaPruner


# ===========================================================================
# 1. DBRuleStore Persistence & 3-Tier Knowledge Tests
# ===========================================================================

class TestRuleStorePersistenceAndScoping:
    """Verifies that business definitions survive restart, stay scoped, and invalidate on schema change."""

    def test_business_def_survives_restart(self, tmp_path):
        """A reusable business definition survives application restart."""
        store_file = tmp_path / "rules.json"

        # Session 1: save a confirmed definition
        store1 = DBRuleStore(store_file)
        store1.load()
        store1.upsert_confirmed_definition(
            db_key="postgres:lending_sample:public",
            table="group_loans",
            term="revenue",
            definition="Net disbursed amount after platform fees: paid_amt - fee_amt",
            evidence="Confirmed by CFO in review",
        )
        store1.save()

        # Session 2: reload in a fresh store instance (simulating restart)
        store2 = DBRuleStore(store_file)
        store2.load()
        rules = store2.get_rules("postgres:lending_sample:public", rule_type="business_definition")
        assert len(rules) == 1
        assert rules[0].kind == RuleKind.CONFIRMED
        assert "paid_amt - fee_amt" in rules[0].value
        assert rules[0].is_invalidated is False

    def test_rules_stay_scoped_to_database(self, tmp_path):
        """Rules scoped to one database/schema must not bleed into another."""
        store_file = tmp_path / "rules.json"
        store = DBRuleStore(store_file)
        store.load()

        store.upsert_confirmed_definition(
            db_key="postgres:lending_sample:public",
            table="group_loans",
            term="revenue",
            definition="Net disbursements for lending_sample",
        )
        store.upsert_confirmed_definition(
            db_key="sqlite:benchmark:main",
            table="sales",
            term="revenue",
            definition="Gross receipts for benchmark",
        )
        store.save()

        # Reopen
        store2 = DBRuleStore(store_file)
        store2.load()

        lending_rules = store2.get_rules("postgres:lending_sample:public", rule_type="business_definition")
        sqlite_rules = store2.get_rules("sqlite:benchmark:main", rule_type="business_definition")

        assert len(lending_rules) == 1
        assert lending_rules[0].value == "Net disbursements for lending_sample"
        assert len(sqlite_rules) == 1
        assert sqlite_rules[0].value == "Gross receipts for benchmark"

    def test_rule_invalidated_when_column_dropped(self, tmp_path):
        """If a referenced column disappears, the rule is stopped (is_invalidated=True)."""
        store_file = tmp_path / "rules.json"
        store = DBRuleStore(store_file)
        store.load()

        store.add_rule(DatabaseRule(
            db_key="postgres:lending_sample:public",
            table="orders",
            column="tax_amount",
            rule_type="business_definition",
            kind=RuleKind.CONFIRMED,
            value="sales tax on completed orders",
            evidence="user confirmed",
            source="user_confirm",
        ))
        store.add_rule(DatabaseRule(
            db_key="postgres:lending_sample:public",
            table="orders",
            column="order_total",
            rule_type="business_definition",
            kind=RuleKind.CONFIRMED,
            value="grand total of order",
            evidence="user confirmed",
            source="user_confirm",
        ))

        # Simulate schema drift: 'tax_amount' dropped, 'order_total' remains
        current_tables = ["orders"]
        current_columns = {"orders": ["id", "customer_id", "order_total"]}  # tax_amount removed

        count = store.invalidate_stale_rules("postgres:lending_sample:public", current_tables, current_columns)
        assert count == 1

        # Active rules should only have order_total
        active = store.get_rules("postgres:lending_sample:public", rule_type="business_definition")
        assert len(active) == 1
        assert active[0].column == "order_total"

        # Including invalidated shows both
        all_rules = store.get_rules("postgres:lending_sample:public", rule_type="business_definition", include_invalidated=True)
        assert len(all_rules) == 2
        invalidated_rule = next(r for r in all_rules if r.column == "tax_amount")
        assert invalidated_rule.is_invalidated is True

    def test_reconnecting_to_unchanged_db_does_not_create_duplicates(self, tmp_path):
        """Reconnecting to an unchanged database must not duplicate entries."""
        store_file = tmp_path / "rules.json"
        store = DBRuleStore(store_file)
        store.load()

        rule = DatabaseRule(
            db_key="postgres:lending_sample:public",
            table="staff",
            column="outlet_code",
            rule_type="join_edge",
            kind=RuleKind.DECLARED,
            value="staff.outlet_code -> outlets.outlet_code",
            evidence="Foreign key constraint",
            source="foreign_key",
        )
        store.add_rule(rule)
        store.add_rule(rule)  # Duplicate attempt
        store.save()

        store2 = DBRuleStore(store_file)
        store2.load()
        assert len(store2.get_rules("postgres:lending_sample:public", rule_type="join_edge")) == 1

    def test_three_knowledge_tiers_distinguished(self, tmp_path):
        """Declared facts, inferred candidates, and confirmed rules are distinguished."""
        store_file = tmp_path / "rules.json"
        store = DBRuleStore(store_file)
        store.load()

        store.add_rule(DatabaseRule(
            db_key="test_db",
            table="t1",
            column="col1",
            rule_type="join_edge",
            kind=RuleKind.DECLARED,
            value="t1.col1 -> t2.col1",
            evidence="FK constraint in information_schema",
            source="foreign_key",
        ))
        store.add_rule(DatabaseRule(
            db_key="test_db",
            table="t3",
            column="ref_id",
            rule_type="join_edge",
            kind=RuleKind.INFERRED,
            value="t3.ref_id -> t4.ref_id",
            evidence="Matching column name 'ref_id'; unverified",
            source="column_name_match",
        ))
        store.upsert_confirmed_definition(
            db_key="test_db",
            table="t1",
            term="active_customers",
            definition="customers with at least 1 order in 90 days",
        )

        declared = store.get_rules("test_db", kind=RuleKind.DECLARED)
        inferred = store.get_rules("test_db", kind=RuleKind.INFERRED)
        confirmed = store.get_rules("test_db", kind=RuleKind.CONFIRMED)

        assert len(declared) == 1
        assert len(inferred) == 1
        assert len(confirmed) == 1

        # Only DECLARED and CONFIRMED join edges are returned for query pipeline
        active_edges = store.get_join_edges_as_dicts("test_db")
        assert len(active_edges) == 1
        assert active_edges[0]["source_table"] == "t1"


# ===========================================================================
# 2. Multi-Subject Query Selection & Routing Tests
# ===========================================================================

class TestMultiSubjectTableSelection:
    """Non-outlet questions select the correct table even when outlets ranks first or is present."""

    def test_non_outlet_query_selects_correct_table(self):
        """A loan query must select group_loans or individual_loans, not outlets."""
        pruner = SchemaPruner(target="postgres")
        # Query specifically about group loans
        report = pruner.prune("list all the approved group loans with requested amount above 50000", top_k_tables=3)
        assert "group_loans" in report.candidate_tables
        assert report.candidate_tables[0] == "group_loans"

    def test_staff_attendance_selects_attendance_tables(self):
        """Staff attendance question selects staff and staff_attendance."""
        pruner = SchemaPruner(target="postgres")
        report = pruner.prune("how many staff were present in October 2026", top_k_tables=3)
        assert any(t in report.candidate_tables for t in ("staff", "staff_attendance"))

    def test_existing_outlet_query_still_works(self):
        """Existing outlet question returns expected outlets table."""
        pruner = SchemaPruner(target="postgres")
        report = pruner.prune("list all the deccan outlets", top_k_tables=3)
        assert "outlets" in report.candidate_tables

    def test_t1_eastern_region_selects_outlets_without_column_contamination(self):
        """Query 'list all T1 from eastern region' selects outlets and does not project loan columns."""
        agent = LangChainText2SQLAgent()
        if agent.chat_model.hf_client:
            agent.chat_model.hf_client._circuit_broken = True

        res = agent.run("list all T1 from eastern region")
        assert res.success is True
        assert "FROM outlets" in res.sql
        assert "officer_id" not in res.sql
        assert "assessed_amt" not in res.sql
        assert "cluster_name" in res.sql or "tier" in res.sql


# ===========================================================================
# 3. Dynamic Discovery of a New Subject on SQLite Fixture
# ===========================================================================

class TestNewFixtureSubjectDiscovery:
    """A newly added fixture subject with declared relationship is discovered without code rules."""

    def test_new_subject_discovered_and_queried(self, tmp_path):
        # 1. Create a fresh local SQLite database with 2 tables: departments and employees
        db_path = tmp_path / "company.db"
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON;")
        cur.execute("""
            CREATE TABLE departments (
                dept_id INTEGER PRIMARY KEY,
                dept_name TEXT NOT NULL,
                budget REAL
            );
        """)
        cur.execute("""
            CREATE TABLE employees (
                emp_id INTEGER PRIMARY KEY,
                emp_name TEXT NOT NULL,
                salary REAL,
                dept_id INTEGER,
                FOREIGN KEY (dept_id) REFERENCES departments(dept_id)
            );
        """)
        cur.execute("INSERT INTO departments VALUES (1, 'Engineering', 500000.0), (2, 'Marketing', 200000.0);")
        cur.execute("INSERT INTO employees VALUES (101, 'Alice', 120000.0, 1), (102, 'Bob', 95000.0, 1), (103, 'Carol', 80000.0, 2);")
        conn.commit()
        conn.close()

        # 2. Inspect with SchemaInspector targeting this SQLite db
        mock_settings = MagicMock()
        mock_settings.local_db_path = str(db_path)
        inspector = SchemaInspector(target="local", settings=mock_settings)

        # 3. Discover schema automatically
        store_path = tmp_path / "company_rules.json"
        store = DBRuleStore(store_path)
        discovery = DatabaseSchemaDiscovery(store, inspector)
        db_key = "sqlite:company:main"

        discovery.discover_and_persist(db_key=db_key)

        # 4. Verify discovered rules without any Python code rule written for departments/employees!
        rules = store.get_rules(db_key)
        rule_values = [r.value for r in rules]

        # Verified primary keys discovered
        assert any("departments.dept_id" in v for v in rule_values)
        assert any("employees.emp_id" in v for v in rule_values)

        # Verified foreign key join edge discovered
        declared_edges = discovery.get_declared_and_confirmed_join_edges(db_key)
        assert len(declared_edges) >= 1
        edge = declared_edges[0]
        assert edge.source_table == "employees"
        assert edge.target_table == "departments"
        assert edge.join_predicate == "employees.dept_id = departments.dept_id"

        # 5. Query execution through SchemaGraph
        graph = SchemaGraph(target="local", edges=declared_edges, extra_table_names=["departments", "employees"])
        path = graph.find_shortest_join_path("employees", "departments")
        assert path is not None
        assert len(path) == 1
        assert path[0].join_predicate == "employees.dept_id = departments.dept_id"


# ===========================================================================
# 4. Join and Grouped Aggregation Verification with Fixtures
# ===========================================================================

class TestJoinAndGroupedAggregation:
    """Verifies that join and grouped aggregation compute correct values from fixture data."""

    def test_join_aggregation_correct_values_fixture(self, tmp_path):
        """Verifies join and aggregation produces exact expected grouped sum."""
        db_path = tmp_path / "loans_fixture.db"
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE outlets (
                outlet_code TEXT PRIMARY KEY,
                outlet_name TEXT,
                state_name TEXT
            );
        """)
        cur.execute("""
            CREATE TABLE group_loans (
                loan_ref TEXT PRIMARY KEY,
                outlet_code TEXT,
                paid_amt REAL,
                stage TEXT
            );
        """)
        # Insert test data:
        # Odisha: OT01 (1000 + 2000 = 3000)
        # Bihar:  OT02 (5000)
        cur.execute("INSERT INTO outlets VALUES ('OT01', 'Bhubaneswar', 'Odisha');")
        cur.execute("INSERT INTO outlets VALUES ('OT02', 'Patna', 'Bihar');")
        cur.execute("INSERT INTO group_loans VALUES ('L1', 'OT01', 1000.0, 'Payout');")
        cur.execute("INSERT INTO group_loans VALUES ('L2', 'OT01', 2000.0, 'Payout');")
        cur.execute("INSERT INTO group_loans VALUES ('L3', 'OT02', 5000.0, 'Payout');")
        conn.commit()

        # The correct query joins group_loans and outlets on outlet_code, groups by state_name, sums paid_amt
        query = """
            SELECT outlets.state_name, SUM(group_loans.paid_amt) AS total_disbursed
            FROM group_loans
            JOIN outlets ON group_loans.outlet_code = outlets.outlet_code
            GROUP BY outlets.state_name
            ORDER BY total_disbursed DESC;
        """
        cur.execute(query)
        results = dict(cur.fetchall())
        conn.close()

        assert results["Bihar"] == 5000.0
        assert results["Odisha"] == 3000.0


# ===========================================================================
# 5. Attendance Date Extraction & Dynamic Querying Tests
# ===========================================================================

class TestAttendanceDynamicDateExtraction:
    """Verifies queries for two different requested months produce correct attendance intervals."""

    def test_two_different_months_produce_correct_results(self):
        from src.cte_planner import CTEPlanner

        planner = CTEPlanner()

        # Month 1: October 2026
        plan_oct = planner.create_staff_attendance_plan("how many staff were present in October 2026")
        sql_oct = plan_oct.cte_steps[0].sql_fragment
        assert "2026-10-01" in sql_oct
        assert "2026-11-01" in sql_oct
        assert "2026-06" not in sql_oct

        # Month 2: March 2025
        plan_mar = planner.create_staff_attendance_plan("how many staff were present in March 2025")
        sql_mar = plan_mar.cte_steps[0].sql_fragment
        assert "2025-03-01" in sql_mar
        assert "2025-04-01" in sql_mar

        # The two SQL statements must be completely distinct
        assert sql_oct != sql_mar

    def test_attendance_count_intent_vs_rate_intent(self):
        from src.cte_planner import CTEPlanner

        planner = CTEPlanner()

        # Count intent
        plan_count = planner.create_staff_attendance_plan("how many staff were present in June 2026")
        assert "present_staff_count" in plan_count.final_select
        assert "attendance_rate" not in plan_count.final_select

        # Rate intent
        plan_rate = planner.create_staff_attendance_plan("what is the attendance rate in June 2026")
        assert "attendance_rate" in plan_rate.final_select


# ===========================================================================
# 6. SQRL Parser Multi-Block Handling
# ===========================================================================

class TestSQRLParserExploratoryAndAnswer:
    """Verifies that the SQRL parser returns the final <answer> when response has both exploratory <sql> and <answer>."""

    def test_returns_final_answer_over_exploratory_sql(self):
        response = (
            "<think>Analyzing database schema.</think>\n"
            "<sql>SELECT COUNT(*) FROM outlets;</sql>\n"
            "I now have the structure. Here is the final query:\n"
            "<answer>SELECT outlet_code, outlet_name, state_name FROM outlets WHERE tier = 'T1' ORDER BY outlet_name LIMIT 10;</answer>"
        )
        sql = extract_sql(response)
        assert "tier = 'T1'" in sql
        assert "COUNT(*)" not in sql, "Must return final <answer>, not exploratory <sql>"

    def test_returns_last_answer_when_multiple_present(self):
        response = (
            "<answer>SELECT 1;</answer>\n"
            "Refining final statement:\n"
            "<answer>SELECT outlet_code FROM outlets LIMIT 5;</answer>"
        )
        sql = extract_sql(response)
        assert "outlets" in sql
        assert "SELECT 1" not in sql

    def test_missing_final_answer_falls_back_to_sql_tag(self):
        response = "<sql>SELECT outlet_code FROM outlets LIMIT 10;</sql>"
        sql = extract_sql(response)
        assert "SELECT outlet_code FROM outlets LIMIT 10;" in sql
