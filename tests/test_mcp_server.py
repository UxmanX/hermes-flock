"""Tests for the 12-tool MCP server across both Official MCP SDK and stdlib JSON-RPC 2.0 fallback."""

from __future__ import annotations

import asyncio
import inspect
import io
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from conftest import run_hidden

from hermes_flock.mcp_server import (
    TOOL_SPECS,
    StdioJsonRpcServer,
    create_mcp_server,
    handle_jsonrpc_request,
)

EXPECTED_TOOLS = {
    "discover_hermes_catalog",
    "list_roles",
    "run_council",
    "run_code_race",
    "merge_race_winner",
    "run_build_verify",
    "run_flock_loop",
    "spawn_worker",
    "send_to_worker",
    "get_flock_status",
    "cancel_worker",
    "cleanup_sessions",
}


def _extract_tool_schema(tool_obj: Any) -> dict[str, Any]:
    """Support both mcp 1.x (``inputSchema``) and mcp 2.x (``input_schema``) tool objects."""
    if isinstance(tool_obj, dict):
        return tool_obj.get("inputSchema") or tool_obj.get("input_schema") or {}
    schema = getattr(tool_obj, "inputSchema", None)
    if schema is None:
        schema = getattr(tool_obj, "input_schema", None)
    if schema is None and hasattr(tool_obj, "parameters"):
        schema = tool_obj.parameters
    if hasattr(schema, "model_dump"):
        return schema.model_dump()
    return dict(schema or {})


def test_stdlib_tool_specs_annotations_and_100_percent_param_descriptions() -> None:
    assert len(TOOL_SPECS) == 12
    assert {s["name"] for s in TOOL_SPECS} == EXPECTED_TOOLS

    resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert resp is not None
    tools = resp["result"]["tools"]
    assert len(tools) == 12
    assert {t["name"] for t in tools} == EXPECTED_TOOLS

    for tool in tools:
        assert tool.get("description") and len(tool["description"].strip()) >= 40
        ann = tool.get("annotations")
        assert isinstance(ann, dict) and ann, f"Missing annotations on {tool['name']}"
        for hint in ("title", "readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"):
            assert hint in ann, f"Missing annotation {hint} on {tool['name']}"

        schema = _extract_tool_schema(tool)
        props = schema.get("properties") or {}
        assert props, f"Tool {tool['name']} has no properties"
        for pname, pdef in props.items():
            desc = (pdef or {}).get("description")
            assert isinstance(desc, str) and desc.strip(), (
                f"Missing description for parameter {tool['name']}.{pname} in stdlib schema"
            )


def test_official_mcp_sdk_registration_schemas_and_annotations() -> None:
    server = create_mcp_server()
    if server is None:
        pytest.skip("Optional 'mcp' SDK not installed in this environment")

    list_fn = getattr(server, "list_tools", None)
    assert callable(list_fn), "MCP server does not expose list_tools()"
    tools = asyncio.run(list_fn()) if inspect.iscoroutinefunction(list_fn) else list_fn()
    assert len(tools) == 12
    assert {t.name for t in tools} == EXPECTED_TOOLS

    for tool in tools:
        assert tool.description and len(tool.description.strip()) >= 40
        assert tool.annotations is not None, f"SDK ToolAnnotations is None on {tool.name}"
        ann_dict = (
            tool.annotations.model_dump(by_alias=True)
            if hasattr(tool.annotations, "model_dump")
            else dict(tool.annotations)
        )
        for hint in ("title", "readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"):
            assert ann_dict.get(hint) is not None, f"SDK annotation {hint} missing on {tool.name}"

        schema = _extract_tool_schema(tool)
        props = schema.get("properties") or {}
        assert props, f"SDK schema for {tool.name} has no properties"
        for pname, pdef in props.items():
            desc = (pdef or {}).get("description")
            assert isinstance(desc, str) and desc.strip(), (
                f"Missing SDK inputSchema description for {tool.name}.{pname}"
            )


def test_stdlib_jsonrpc_tools_call_end_to_end_mock(
    isolated_env: dict[str, Path],
    temp_git_repo: Path,
) -> None:
    # initialize
    init_resp = handle_jsonrpc_request(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}
    )
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "hermes-flock"

    # discover_hermes_catalog
    cat_resp = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "discover_hermes_catalog", "arguments": {"mock": True}},
        }
    )
    assert cat_resp is not None and cat_resp["result"]["isError"] is False
    assert cat_resp["result"]["structuredContent"]["mock"] is True

    # list_roles
    roles_resp = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "list_roles", "arguments": {"mock": True}},
        }
    )
    assert roles_resp is not None and roles_resp["result"]["isError"] is False
    assert roles_resp["result"]["structuredContent"]["role_count"] >= 9

    # run_council
    council_resp = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "run_council",
                "arguments": {"question": "Pick an event bus.", "preset": "fast", "mock": True},
            },
        }
    )
    assert council_resp is not None and council_resp["result"]["isError"] is False
    assert council_resp["result"]["structuredContent"]["winner"] is not None

    # run_code_race + merge_race_winner
    race_resp = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "run_code_race",
                "arguments": {
                    "prompt": "Add mock candidate file.",
                    "repo_dir": str(temp_git_repo),
                    "preset": "fast",
                    "mock": True,
                },
            },
        }
    )
    assert race_resp is not None and race_resp["result"]["isError"] is False
    race_sc = race_resp["result"]["structuredContent"]
    assert race_sc["winner_label"] is not None

    merge_resp = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "merge_race_winner",
                "arguments": {"target": race_sc["swarm_id"], "cleanup_after": True, "mock": True},
            },
        }
    )
    assert merge_resp is not None and merge_resp["result"]["isError"] is False
    assert merge_resp["result"]["structuredContent"]["merged"] is True

    # spawn_worker -> send_to_worker -> get_flock_status -> cleanup_sessions
    sp_resp = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "spawn_worker",
                "arguments": {"prompt": "Initial analysis", "name": "mcp-w1", "mock": True},
            },
        }
    )
    assert sp_resp is not None and sp_resp["result"]["isError"] is False
    wid = sp_resp["result"]["structuredContent"]["worker"]["worker_id"]

    send_resp = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "send_to_worker",
                "arguments": {"target": wid, "prompt": "Follow up check", "mock": True},
            },
        }
    )
    assert send_resp is not None and send_resp["result"]["isError"] is False
    assert send_resp["result"]["structuredContent"]["worker"]["turn_count"] == 2

    st_resp = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {"name": "get_flock_status", "arguments": {"worker_id": wid, "mock": True}},
        }
    )
    assert st_resp is not None and st_resp["result"]["isError"] is False
    assert st_resp["result"]["structuredContent"]["worker"]["worker_id"] == wid

    cl_resp = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "cleanup_sessions", "arguments": {"target": wid, "mock": True}},
        }
    )
    assert cl_resp is not None and cl_resp["result"]["isError"] is False
    assert cl_resp["result"]["structuredContent"]["deleted_count"] == 1


def test_stdio_framing_newline_and_content_length_and_subprocess_fallback(
    isolated_env: dict[str, Path],
) -> None:
    # 1. In-process newline-delimited JSON framing
    req_line = json.dumps({"jsonrpc": "2.0", "id": 11, "method": "ping"}) + "\n"
    out_nl = io.StringIO()
    StdioJsonRpcServer(stdin=io.StringIO(req_line), stdout=out_nl).serve()
    parsed_nl = json.loads(out_nl.getvalue().strip())
    assert parsed_nl == {"jsonrpc": "2.0", "id": 11, "result": {}}

    # 2. In-process Content-Length framing
    body = json.dumps({"jsonrpc": "2.0", "id": 12, "method": "tools/list"})
    framed = f"Content-Length: {len(body.encode('utf-8'))}\r\n\r\n{body}"
    out_cl = io.StringIO()
    StdioJsonRpcServer(stdin=io.StringIO(framed), stdout=out_cl).serve()
    raw_cl = out_cl.getvalue()
    assert raw_cl.startswith("Content-Length:")
    header, payload = raw_cl.split("\r\n\r\n", 1)
    assert int(header.split(":", 1)[1].strip()) == len(payload.encode("utf-8"))
    parsed_cl = json.loads(payload)
    assert len(parsed_cl["result"]["tools"]) == 12

    # 3. Subprocess execution with --fallback
    sub_in = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        + "\n"
        + json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "list_roles", "arguments": {"mock": True}},
            }
        )
        + "\n"
    )
    proc = run_hidden(
        [sys.executable, "-m", "hermes_flock.mcp_server", "--fallback"],
        input_text=sub_in,
        env={
            "HERMES_HOME": str(isolated_env["hermes_home"]),
            "HERMES_FLOCK_STATE_DIR": str(isolated_env["state_dir"]),
        },
        timeout=20.0,
    )
    assert proc.returncode == 0, proc.stderr
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 2
    r1 = json.loads(lines[0])
    r2 = json.loads(lines[1])
    assert r1["result"]["serverInfo"]["name"] == "hermes-flock"
    assert r2["result"]["isError"] is False
    assert r2["result"]["structuredContent"]["role_count"] >= 9
