from __future__ import annotations

from labscribe.agent.llm import LLMError
from labscribe.agent.loop import LabAgent
from labscribe.schema import LabEvent


def _event(event_type: str = "session_start", **overrides) -> LabEvent:
    data = {
        "type": event_type,
        "ts": 1.4,
        "object_id": "instrument-1",
        "object_label": "instrument",
        "actor_id": "actor-1",
        "action": "interacting",
        "reading": 0.0,
        "confidence": 0.95,
        "source_frame": "demo-00014",
        "session_id": "sess-agent",
        "meta": {},
    }
    data.update(overrides)
    return LabEvent.from_dict(data)


def test_rules_agent_creates_record_and_tool_trace(cfg, db, tools):
    agent = LabAgent(cfg, db, tools, mode="rules")
    event = _event()
    db.save_event(event)
    result = agent.handle_event(event)
    assert result.status == "completed"
    record = db.record_for_event(event.event_id)
    assert record is not None
    assert record["source_frame"] == event.source_frame
    assert record["step_id"] == "S1"
    run = db.get_run(result.run_id)
    tool_names = [s["tool"] for s in run["steps"] if s["kind"] == "tool"]
    assert "validate_step_order" in tool_names
    assert "write_experiment_record" in tool_names
    assert result.tool_calls >= 3


def test_rules_agent_alerts_on_anomaly(cfg, db, tools):
    agent = LabAgent(cfg, db, tools, mode="rules")
    event = _event(
        event_type="anomaly",
        reading=15.2,
        meta={"limits": {"min": 0.0, "max": 14.0}},
    )
    db.save_event(event)
    result = agent.handle_event(event)
    assert result.status == "completed"
    alerts = db.alerts_for_event(event.event_id)
    assert alerts and alerts[0]["severity"] == "critical"
    assert db.record_for_event(event.event_id) is not None


def test_agent_safety_net_writes_missing_record(cfg, db, tools):
    class NoopLLM:
        def chat(self, *args, **kwargs):
            raise LLMError("not used")

    cfg.set("agent.fallback_to_rules", False)
    agent = LabAgent(cfg, db, tools, mode="llm", llm=NoopLLM())
    event = _event(event_type="session_end", reading=3.5)
    db.save_event(event)
    result = agent.handle_event(event)
    assert result.status == "error"
    # The safety net still guarantees traceability for every event.
    assert db.record_for_event(event.event_id) is not None
    assert "自动补录" in db.record_for_event(event.event_id)["note"]


def test_llm_failure_falls_back_to_rules(cfg, db, tools):
    class BrokenLLM:
        def chat(self, *args, **kwargs):
            raise LLMError("simulated outage")

    agent = LabAgent(cfg, db, tools, mode="llm", llm=BrokenLLM())
    event = _event()
    db.save_event(event)
    result = agent.handle_event(event)
    assert result.status == "fallback_rules"
    assert result.error and "simulated outage" in result.error
    record = db.record_for_event(event.event_id)
    assert record is not None
    assert "回退" in result.summary


def test_rule_agent_advances_sop_on_valid_reading(cfg, db, tools):
    agent = LabAgent(cfg, db, tools, mode="rules")
    # Complete S1 and S2 by recording a session start and end first.
    start = _event()
    db.save_event(start)
    agent.handle_event(start)
    end = _event(event_type="session_end", ts=6.0, reading=0.0)
    db.save_event(end)
    agent.handle_event(end)
    reading = _event(event_type="reading_change", ts=8.0, reading=1.0)
    reading.meta = {"previous_reading": 0.0}
    db.save_event(reading)
    agent.handle_event(reading)
    completed = db.completed_steps("exp-titration", "progress:exp-titration")
    assert completed[:2] == ["S1", "S2"]


def test_planner_advice_matches_sop_flow(cfg, db, tools):
    from labscribe.agent.tools import ToolContext

    agent = LabAgent(cfg, db, tools, mode="rules")
    reading = _event(event_type="reading_change", reading=1.0)
    db.save_event(reading)
    advice = agent._planner_advice(reading, ToolContext(event=reading))
    actions = [a["tool"] for a in advice["recommended_actions"]]
    assert "validate_step_order" in actions
    assert "validate_reading" in actions
    assert "write_experiment_record" in actions
    assert "advance_sop_step" in actions

    anomaly = _event(
        event_type="anomaly", reading=15.2, meta={"limits": {"min": 0.0, "max": 14.0}}
    )
    db.save_event(anomaly)
    advice = agent._planner_advice(anomaly, ToolContext(event=anomaly))
    actions = [a["tool"] for a in advice["recommended_actions"]]
    assert "raise_alert" in actions
    assert "write_experiment_record" in actions
    assert "advance_sop_step" not in actions


def test_llm_tool_loop_executes_calls_then_finishes(cfg, db, tools, monkeypatch):
    """Drive the real LLM tool-call loop through a scripted transport.

    Covers the path a live model takes: assistant -> tool_calls -> tool
    results fed back -> assistant finishes.  Uses httpx.MockTransport so no
    API key or network is involved, but the request/response plumbing, message
    threading and tool dispatch are the production ones.
    """
    import json

    import httpx

    from labscribe.agent.llm import LLMClient
    from labscribe.agent.loop import LabAgent

    event = _event(event_type="reading_change", reading=1.0)
    event.meta = {"previous_reading": 0.0}
    db.save_event(event)

    seen_requests: list[dict] = []
    scripted = [
        {  # 1st turn: the model asks for two tools
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_a",
                                "type": "function",
                                "function": {
                                    "name": "get_sop_step",
                                    "arguments": json.dumps(
                                        {"experiment_id": "exp-titration", "step_id": "next"}
                                    ),
                                },
                            },
                            {
                                "id": "call_b",
                                "type": "function",
                                "function": {
                                    "name": "write_experiment_record",
                                    "arguments": json.dumps(
                                        {
                                            "experiment_id": "exp-titration",
                                            "event_id": event.event_id,
                                            "summary": "滴定读数变更为 1.0",
                                            "step_id": "S1",
                                        }
                                    ),
                                },
                            },
                        ],
                    },
                }
            ]
        },
        {  # 2nd turn: model is done
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "已记录该读数变更。"},
                }
            ]
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(json.loads(request.content))
        return httpx.Response(200, json=scripted[min(len(seen_requests) - 1, 1)])

    client = LLMClient(cfg)
    client._client.close()
    client._client = httpx.Client(transport=httpx.MockTransport(handler))
    agent = LabAgent(cfg, db, tools, mode="llm", llm=client)
    result = agent.handle_event(event)

    assert result.status == "completed", result.summary
    assert result.tool_calls == 2
    assert result.summary.startswith("已记录")

    # First request carries the tool schemas and the event; the second must
    # contain the tool results produced by the first call.
    assert seen_requests[0]["tools"]
    tool_messages = [m for m in seen_requests[1]["messages"] if m["role"] == "tool"]
    assert {m["tool_call_id"] for m in tool_messages} == {"call_a", "call_b"}
    payload = json.loads(tool_messages[0]["content"])
    assert payload["ok"] is True

    record = db.record_for_event(event.event_id)
    assert record is not None and record["step_id"] == "S1"
    client.close()


def test_llm_loop_stops_at_max_steps(cfg, db, tools):
    """A model that never finishes must be bounded, and still leave a record."""
    import json

    from labscribe.agent.llm import LLMResponse, ToolCall
    from labscribe.agent.loop import LabAgent

    class LoopingLLM:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, tools=None, tool_choice="auto", max_tokens=None):
            self.calls += 1
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id=f"call_{self.calls}",
                        name="get_recent_events",
                        arguments={"limit": 5},
                    )
                ],
                raw_tool_calls=[
                    {
                        "id": f"call_{self.calls}",
                        "type": "function",
                        "function": {
                            "name": "get_recent_events",
                            "arguments": json.dumps({"limit": 5}),
                        },
                    }
                ],
            )

    cfg.set("agent.max_steps", 3)
    event = _event()
    db.save_event(event)
    agent = LabAgent(cfg, db, tools, mode="llm", llm=LoopingLLM())
    result = agent.handle_event(event)
    assert result.status == "max_steps"
    # Bounded by agent.max_steps: 3 model turns, whatever the step log adds.
    assert 3 <= result.steps <= 12
    # Traceability is guaranteed even when the model never converges.
    assert db.record_for_event(event.event_id) is not None
