from graph import create_graph
from schemas import AnalysisState
from dotenv import load_dotenv
load_dotenv()

def run_analysis(input_text: str):
    graph = create_graph()

    # Initial state
    state = AnalysisState(
        document_text=input_text,
        summary=None,
        action_items=None,
        risks=None
    )

    result = graph.invoke(state ,config={
            "tags": [           # scenario name
                "graph_v1"             # graph version
            ],
            "metadata": {
                "graph_version": "v1.0",
                "run_type": "full_graph_execution",
                "agents": ["summary_v1", "action_v1.0", "risk_v1.0"]
            }
        })
    return result


if __name__ == "__main__":
    # Example input
    sample_input = """
    PROJECT DELTA: INFRASTRUCTURE OVERHAUL CHARTER (Q2 2026). This document outlines the strategic migration of legacy on-premise systems to a distributed cloud architecture. Sai is designated as the lead for the initial infrastructure audit, which must be completed by the 15th of next month. A critical constraint exists: Janardhan cannot proceed with the procurement of cloud instances until the final audit report is signed off by the security board. Currently, Eshwar is overseeing the API gateway refactor, though this work is on hold until the new cloud instances are provisioned. The project team is operating under the assumption that the existing network bandwidth can support the data migration phase without upgrades. If this assumption proves false, we face a significant risk of timeline slippage. Furthermore, while Team Alpha is slated for load testing in June, no specific budget has been allocated for the required testing tools yet. To streamline operations, the committee has formally decided to discontinue support for legacy mobile versions, resulting in a 15% reduction in maintenance overhead.
    
    """

    output = run_analysis(sample_input)

    print("=== FINAL OUTPUT ===")
    print(output)