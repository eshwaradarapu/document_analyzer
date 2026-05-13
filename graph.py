from langgraph.graph import StateGraph, START, END
from schemas import AnalysisState
from agents.summary_agent import summary_agent
from agents.action_agent import action_agent
from agents.risk_agent import risk_agent

def create_graph():
    builder = StateGraph(AnalysisState)

    # Add Nodes
    builder.add_node("summarizer", summary_agent)
    builder.add_node("extractor", action_agent)
    builder.add_node("risk_analyst", risk_agent)

    # Define Parallel Edges
    builder.add_edge(START, "summarizer")
    builder.add_edge(START, "extractor")
    builder.add_edge(START, "risk_analyst")

    # Converge at END
    builder.add_edge("summarizer", END)
    builder.add_edge("extractor", END)
    builder.add_edge("risk_analyst", END)

    return builder.compile()