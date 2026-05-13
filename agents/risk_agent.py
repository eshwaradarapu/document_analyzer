from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from schemas import AnalysisState, RiskList
from langsmith import Client

def risk_agent(state: AnalysisState):
    """
    Identifies risks and open issues.
    """
    document_text = state.get("document_text", "")

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0
    )

    # Structured output
    structured_llm = llm.with_structured_output(RiskList)
    client = Client()
    prompt =  client.pull_prompt(
    "risk_agent_pmp:v1")
    chain = prompt | structured_llm

    try:
        result = chain.invoke({"document": document_text})
        risks = result.items if result and result.items else []
    except Exception as e:
        print(f"Error extracting risks: {e}")
        risks = []

    return {"risks": risks}