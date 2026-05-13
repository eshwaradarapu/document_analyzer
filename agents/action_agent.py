


from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from schemas import AnalysisState, ActionList
from langsmith import Client

def action_agent(state: AnalysisState):
    """
    Extracts actionable tasks with owners and dependencies.
    """
    document_text = state.get("document_text", "")

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",  # fast + good quality
        temperature=0
    )
    
    client = Client()
    prompt = client.pull_prompt(
    "action-agent-pm:v1")
    structured_llm = llm.with_structured_output(ActionList)
    chain = prompt | structured_llm

    try:
        result = chain.invoke({"document": document_text})
        action_items = result.items if result and result.items else []
    except Exception as e:
        print(f"Error extracting actions: {e}")
        action_items = []

    return {"action_items": action_items}