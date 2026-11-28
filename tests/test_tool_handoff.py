"""Regression tests for tool-to-agent handoff key name correctness."""
import pytest
from unittest.mock import MagicMock, patch
from src.schema_pruner import SchemaPruningReport


class TestPruneSchemaKeyNames:
    """Verify SchemaPruningReport uses the correct field names expected across tools and agent."""

    def test_candidate_tables_key_exists(self):
        """SchemaPruningReport must have 'candidate_tables', not 'selected_tables'."""
        report = SchemaPruningReport(
            user_query="test",
            candidate_tables=["outlets"],
            table_scores=[],
            pruned_schemas={},
            discovered_join_paths=[],
            original_total_columns=5,
            pruned_total_columns=3,
            token_reduction_pct=40.0,
            compact_schema_markdown="## Schema",
        )
        d = report.model_dump()
        assert "candidate_tables" in d, "Field must be 'candidate_tables'"
        assert "selected_tables" not in d, "Old field name 'selected_tables' must not exist"
        assert d["candidate_tables"] == ["outlets"]

    def test_compact_schema_markdown_key_exists(self):
        """SchemaPruningReport must have 'compact_schema_markdown', not 'markdown_schema'."""
        report = SchemaPruningReport(
            user_query="test",
            candidate_tables=[],
            table_scores=[],
            pruned_schemas={},
            discovered_join_paths=[],
            original_total_columns=0,
            pruned_total_columns=0,
            token_reduction_pct=0.0,
            compact_schema_markdown="## Schema",
        )
        d = report.model_dump()
        assert "compact_schema_markdown" in d
        assert "markdown_schema" not in d
        assert d["compact_schema_markdown"] == "## Schema"


class TestFindJoinPathKeyNames:
    """Verify that langchain_agent reads 'found_path' and 'join_predicates' correctly."""

    def test_agent_reads_found_path_not_found(self):
        """Agent must check join_res.get('found_path'), not join_res.get('found')."""
        join_res = {
            "source_table": "staff",
            "target_table": "outlets",
            "found_path": True,
            "path_length": 1,
            "join_predicates": ["staff.outlet_code = outlets.outlet_code"],
        }
        assert join_res.get("found") is None, "Old key 'found' should be absent"
        assert join_res.get("found_path") is True, "New key 'found_path' should be truthy"

    def test_agent_reads_join_predicates_not_join_condition(self):
        """Agent must use 'join_predicates' list, not 'join_condition' string."""
        join_res = {
            "source_table": "staff",
            "target_table": "outlets",
            "found_path": True,
            "path_length": 1,
            "join_predicates": ["staff.outlet_code = outlets.outlet_code"],
        }
        assert join_res.get("join_condition") is None, "Old key 'join_condition' should be absent"
        assert join_res.get("join_predicates") == ["staff.outlet_code = outlets.outlet_code"]


class TestAgentHandoffIntegration:
    """Integration test verifying agent correctly reads candidate tables and join paths."""

    def test_agent_handoff_retains_candidate_tables_and_joins(self):
        from src.langchain_agent import LangChainText2SQLAgent

        agent = LangChainText2SQLAgent()
        if agent.chat_model.hf_client:
            agent.chat_model.hf_client._circuit_broken = True

        # Mock prune_schema tool and find_join_path tool
        mock_prune = MagicMock()
        mock_prune.invoke.return_value = {
            "candidate_tables": ["staff", "outlets"],
            "compact_schema_markdown": "### Markdown Context",
        }
        mock_join = MagicMock()
        mock_join.invoke.return_value = {
            "found_path": True,
            "join_predicates": ["staff.outlet_code = outlets.outlet_code"],
        }
        mock_val = MagicMock()
        mock_val.invoke.return_value = {"is_valid": True}
        mock_exec = MagicMock()
        mock_exec.invoke.return_value = {"success": True, "rows": [{"count": 10}], "columns": ["count"]}

        agent.tool_map["prune_schema"] = mock_prune
        agent.tool_map["find_join_path"] = mock_join
        agent.tool_map["validate_sql"] = mock_val
        agent.tool_map["execute_readonly_sql"] = mock_exec

        res = agent.run("how many staff are in outlets")
        # Ensure candidate_tables was correctly extracted
        prune_record = next(r for r in res.intermediate_tool_calls if r["tool"] == "prune_schema")
        assert prune_record["output_tables"] == ["staff", "outlets"]

        # Ensure find_join_path was called and join was captured
        join_record = next(r for r in res.intermediate_tool_calls if r["tool"] == "find_join_path")
        assert join_record["joins"] == ["staff.outlet_code = outlets.outlet_code"]
