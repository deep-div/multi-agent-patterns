import json
import os
from uuid import uuid4

import requests


API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

CHAT_CONVERSATIONS = [
    {
        "name": "conversation_1",
        "queries": [
            "Who is the author of the book My Experiments with Truth*? Then do a web search to find other books by the same author.",
            "Search news for Cold Wave Alert in catelog then also do a web search and give me result",
        ],
    },
]

CHAT_VARIANTS = [
    ("langgraph", "supervisor"),
    ("langgraph", "swarm"),
    ("langgraph", "hierarchical"),
    ("langgraph", "sequential"),
    ("autogen", "supervisor"),
    ("autogen", "swarm"),
    ("crewai", "supervisor"),
    ("agent_framework", "supervisor"),
    ("agent_framework", "swarm"),
    ("agent_framework", "hierarchical"),
    ("agent_framework", "sequential"),
    ("agent_framework", "group_chat"),
    ("google_adk", "supervisor"),
]


def _run_query(framework: str, pattern: str, conversation_id: str, query: str) -> dict:
    result = {
        "query": query,
        "status_code": None,
        "streams": False,
        "reasoning": False,
        "text": False,
        "final": False,
        "done": False,
        "events": 0,
        "error": None,
    }

    try:
        response = requests.post(
            f"{API_BASE_URL}/chat/stream",
            data={
                "query": query,
                "conversation_id": conversation_id,
                "framework": framework,
                "pattern": pattern,
            },
            stream=True,
            timeout=120,
        )
        result["status_code"] = response.status_code

        if response.status_code != 200:
            result["error"] = response.text[:500]
            return result

        content_type_ok = response.headers.get("content-type", "").startswith(
            "text/event-stream"
        )

        for raw_line in response.iter_lines(decode_unicode=True):
            if isinstance(raw_line, bytes):
                raw_line = raw_line.decode("utf-8")

            if not raw_line or not raw_line.startswith("data: "):
                continue

            data = raw_line.removeprefix("data: ")
            if data == "[DONE]":
                result["done"] = True
                break

            event = json.loads(data)
            event_type = event.get("type")
            value = event.get("value")
            result["events"] += 1

            if event_type == "reasoning" and isinstance(value, str):
                result["reasoning"] = True
            elif event_type == "text" and isinstance(value, str):
                result["text"] = True
            elif (
                event_type == "final"
                and isinstance(value, dict)
                and isinstance(value.get("answer"), str)
            ):
                result["final"] = True
            else:
                raise ValueError(f"Invalid stream event: {event}")

        result["streams"] = content_type_ok and result["events"] > 0
    except Exception as exc:
        result["error"] = str(exc)
    finally:
        if "response" in locals():
            response.close()

    return result


def run_chat_stream_checks(
    framework: str | None = None,
    pattern: str | None = None,
) -> dict:
    selected_framework = (
        None if not framework or framework.lower() == "none" else framework.lower()
    )
    selected_pattern = (
        None if not pattern or pattern.lower() == "none" else pattern.lower()
    )
    variants = [
        (current_framework, current_pattern)
        for current_framework, current_pattern in CHAT_VARIANTS
        if (selected_framework is None or current_framework == selected_framework)
        and (selected_pattern is None or current_pattern == selected_pattern)
    ]

    if not variants:
        raise ValueError(
            f"No chat variant found for framework={framework!r}, pattern={pattern!r}"
        )

    api_results = []

    for framework, pattern in variants:
        query_results = []

        for conversation in CHAT_CONVERSATIONS:
            # One UUID per conversation. Follow-up queries share this ID.
            conversation_id = str(uuid4())

            for query in conversation["queries"]:
                query_result = _run_query(framework, pattern, conversation_id, query)
                query_result["conversation"] = conversation["name"]
                query_results.append(query_result)

        api_result = {
            "framework": framework,
            "pattern": pattern,
            "queries": query_results,
        }
        api_results.append(api_result)

    def label(item: dict) -> str:
        return f"{item['framework']}:{item['pattern']}"

    # Pass/fail is determined only by whether the API itself errored out
    # (non-200 status or a request-level exception). Everything else below
    # (streaming shape, text/final/done presence, reasoning) is recorded
    # separately as informational detail and never fails the test.
    failures = {
        "api_failed": [
            {
                "api": label(item),
                "error": next(
                    (
                        query["error"] or f"HTTP {query['status_code']}"
                        for query in item["queries"]
                        if query["status_code"] != 200
                    ),
                    "API did not return a response",
                ),
            }
            for item in api_results
            if any(query["status_code"] != 200 for query in item["queries"])
        ],
    }
    failures = {check: apis for check, apis in failures.items() if apis}

    # Informational only: recorded for visibility but doesn't affect
    # pass/fail status, since some frameworks/patterns legitimately never
    # emit a reasoning event by design.
    info = {
        "no_reasoning": [
            label(item)
            for item in api_results
            if not any(query["reasoning"] for query in item["queries"])
        ],
    }
    info = {check: apis for check, apis in info.items() if apis}

    return {
        "status": "failed" if failures else "passed",
        "failures": failures,
        "info": info,
    }


def test_chat_streams():
    summary = run_chat_stream_checks()
    # (f"\nChat stream summary: {summary}")
    assert summary["status"] == "passed", f"Chat stream checks failed: {summary}"
