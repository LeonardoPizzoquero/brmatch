import asyncio
from typing import Any

import pytest

pytest.importorskip("mcp")

from mcp import Client

from brmatch.mcp_server import mcp

EXPECTED_TOOLS = {
    "validate_document",
    "normalize_record",
    "compare_records",
    "deduplicate_records",
    "generate_test_records",
}


async def call(client: Client, tool: str, **arguments: Any) -> Any:
    result = await client.call_tool(tool, arguments)
    assert not result.is_error, result.content
    return result.structured_content


def test_tools_end_to_end() -> None:
    async def scenario() -> None:
        async with Client(mcp) as client:
            assert {t.name for t in (await client.list_tools()).tools} >= EXPECTED_TOOLS

            cnpj = await call(client, "validate_document", kind="cnpj", value="12ABC34501DE35")
            assert cnpj["formatted"] == "12.ABC.345/01DE-35"

            normalized = await call(
                client, "normalize_record", record={"nome": "MARIA DA SILVA", "telefone": "11 98765-4321"}
            )
            assert normalized["name"] == "maria silva"
            assert normalized["phone"] == "+5511987654321"

            records = (await call(client, "generate_test_records", entities=30, seed=2))["result"]
            assert len({r["entity_id"] for r in records}) == 30

            comparison = await call(client, "compare_records", record_a=records[0], record_b=records[0])
            assert comparison["match"]

            deduplicated = await call(client, "deduplicate_records", records=records)
            assert len(deduplicated["clusters"]) == len(records)
            assert deduplicated["people"] <= len(records)

    asyncio.run(scenario())


def test_size_limits() -> None:
    async def scenario() -> None:
        async with Client(mcp) as client:
            result = await client.call_tool("generate_test_records", {"entities": 10_000})
            assert result.is_error

    asyncio.run(scenario())
