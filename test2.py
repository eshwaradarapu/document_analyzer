import os
from deepeval import evaluate
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.metrics import FaithfulnessMetric, GEval
from deepeval.models import DeepEvalBaseLLM
from langchain_groq import ChatGroq
from agents.risk_agent import risk_agent # Ensure this matches your file structure

# -------- 1. EVALUATOR CONFIG --------
class GroqEvaluator(DeepEvalBaseLLM):
    def __init__(self):
        self.model = None

    def load_model(self):
        self.model = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

    def generate(self, prompt: str) -> str:
        if self.model is None: self.load_model()
        return self.model.invoke(prompt).content

    async def a_generate(self, prompt: str) -> str:
        return self.generate(prompt)

    def get_model_name(self):
        return "groq-llama-3.3-70b"

evaluator = GroqEvaluator()

# -------- 2. GEVAL FOR RISK QUALITY --------
risk_extraction_quality = GEval(
    name="Risk Extraction Quality",
    criteria="""
    1. Identify actual project risks, blockers, or unverified assumptions.
    2. Distinguish between 'Done' tasks and 'Open' issues.
    3. Ignore social/casual chatter (e.g., lunch plans).
    4. Provide a logical impact for each identified risk.
    """,
    evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
    model=evaluator,
    threshold=0.8
)

# -------- 3. VARIABLE SCENARIOS --------
scenarios = [
    {
        "name": "Unassigned Responsibility Risk",
        "text": """
        The API gateway refactor is critical for the June release. 
        However, the infrastructure lead position is currently vacant, and we haven't 
        decided which senior dev will oversee the security protocols yet.
        """
    },
    {
        "name": "Technical Uncertainty Risk",
        "text": """
        We are assuming the legacy SQL database can handle the new 10x load increase. 
        If it fails during peak hours, we might need a complete schema redesign. 
        We haven't run the stress tests to confirm this assumption yet.
        """
    },
    {
        "name": "None Case - No Risks",
        "text": "The project is on track. All roles are filled, and the client approved the final budget yesterday."
    }
]

# -------- 4. EXECUTION LOOP --------
def run_risk_agent_eval():
    test_cases = []
    
    print(f"🧐 Analyzing {len(scenarios)} risk scenarios...")

    for scene in scenarios:
        # State matches your AnalysisState TypedDict
        state = {"document_text": scene["text"]}
        
        # Run your risk_agent function
        prediction = risk_agent(state)
        
        # Extract items from the Pydantic RiskList model
        # Based on your schemas: risks = result.items
        actual_output = str([item.model_dump() for item in prediction["risks"]])

        test_cases.append(LLMTestCase(
            input=scene["text"],
            actual_output=actual_output,
            retrieval_context=[scene["text"]],
            name=scene["name"]
        ))

    # -------- 5. EVALUATE --------
    evaluate(
        test_cases=test_cases,
        metrics=[
            FaithfulnessMetric(threshold=0.7, model=evaluator),
            risk_extraction_quality
        ]
    )

if __name__ == "__main__":
    # Ensure local logging is enabled
    os.environ["DEEPEVAL_RESULTS_FOLDER"] = "./risk_test_results"
    run_risk_agent_eval()