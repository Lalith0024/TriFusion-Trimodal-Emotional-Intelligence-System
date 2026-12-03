"""
src/agent/graph.py
──────────────────
LangGraph graph definition for WellnessAgent.

Graph topology (12 nodes):
  emotion_router                       (deterministic safety gates, no LLM)
    ├─ "escalate"  → escalation        (static crisis resources)
    ├─ "check_in"  → check_in          (static incongruence check-in)
    ├─ "idle" / "hold" / "capped" → idle
    └─ "plan"      → intervention_planner   (the only LLM call: tool + message)
          └─ one of six tool nodes: breathing_exercise, grounding_technique,
             affirmation_generator, cognitive_reframe, music_recommendation,
             positive_reinforcement
  every leaf → memory_writer → END

The compiled graph is exposed as the `wellness_agent` singleton. invoke()
accepts an AgentState (or its dict) and returns a dict — wrap the result in
AgentState(**output).
"""

from langgraph.graph import StateGraph, END

from src.agent.state import AgentState
from src.agent.nodes import (
    emotion_router, intervention_planner, TOOL_NODES,
    escalation_node, check_in_node, idle_node, memory_writer,
)

_ROUTES = {"escalate": "escalation", "check_in": "check_in", "plan": "intervention_planner"}


def build_wellness_agent():
    """Construct and compile the WellnessAgent state graph."""
    graph = StateGraph(AgentState)

    graph.add_node("emotion_router", emotion_router)
    graph.add_node("intervention_planner", intervention_planner)
    graph.add_node("escalation", escalation_node)
    graph.add_node("check_in", check_in_node)
    graph.add_node("idle", idle_node)
    graph.add_node("memory_writer", memory_writer)
    for tool, node in TOOL_NODES.items():
        graph.add_node(tool, node)

    graph.set_entry_point("emotion_router")
    graph.add_conditional_edges(
        "emotion_router",
        lambda state: _ROUTES.get(state.routing_decision, "idle"),
        ["escalation", "check_in", "intervention_planner", "idle"],
    )
    # After the planner, routing_decision is the chosen tool name.
    graph.add_conditional_edges(
        "intervention_planner", lambda state: state.routing_decision, list(TOOL_NODES),
    )
    for leaf in ["escalation", "check_in", "idle", *TOOL_NODES]:
        graph.add_edge(leaf, "memory_writer")
    graph.add_edge("memory_writer", END)

    return graph.compile()


# Module-level singleton — import this everywhere
wellness_agent = build_wellness_agent()
