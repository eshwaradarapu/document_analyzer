import os
from deepeval import evaluate
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.metrics import GEval, FaithfulnessMetric
from deepeval.models import DeepEvalBaseLLM
from langchain_groq import ChatGroq
from agents.summary_agent import summary_agent # Ensure your import path is correct

# -------- 1. GROQ EVALUATOR --------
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

# -------- 2. GEVAL METRICS FOR SUMMARIZATION --------
summary_coherence = GEval(
    name="Summary Coherence & Continuity",
    criteria="""
    1. The summary should read like a single, cohesive document, not a list of chunks.
    2. It must integrate information from both the beginning and the end of the input.
    3. Overlapping ideas should be merged seamlessly.
    4. Important technical decisions or names should not be lost during refinement.
    """,
    evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
    model=evaluator,
    threshold=0.8
)

# -------- 3. SCENARIOS (Testing the 'Rolling' Logic) --------
scenarios = [
    {
        "name": "Long Multi-Topic Document",
        "text": """
        PART 1: PROJECT KICKOFF
        The team met to discuss the new mobile app. Sai is the lead developer. 
        The budget is capped at $50,000. We decided to use Flutter for the frontend.
        
        PART 2: TECHNICAL ARCHITECTURE
        After the kickoff, we looked at the backend. Eshwar suggested using Firebase. 
        We need to ensure the app works offline. The security audit is scheduled for July.
        
        PART 3: STAKEHOLDER FEEDBACK
        The client reviewed the Flutter decision and approved it. However, they asked
        to increase the budget by $10k for additional animations. Sai will update the roadmap.
        """
    },
    {
        "name": "Repetitive/Redundant Input",
        "text": """
        Meeting notes: We talked about the API. The API is going to be built in Java.
        Again, just to confirm, we are using Java for the API. 
        It was mentioned several times that Java is the choice. 
        Oh, and Eshwar is writing the Java code.
        """
    }
]

# -------- 4. EXECUTION LOOP --------
def run_summary_eval():
    test_cases = []
    
    print(f"📝 Testing Summary Refinement for {len(scenarios)} scenarios...")

    for scene in scenarios:
        # Match AnalysisState TypedDict
        state = {"document_text": scene["text"]}
        
        # Run your agent (which splits into chunks internally)
        prediction = summary_agent(state)
        
        actual_output = prediction["summary"]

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
            summary_coherence
        ]
    )

if __name__ == "__main__":
    os.environ["DEEPEVAL_RESULTS_FOLDER"] = "./summary_test_results"
    run_summary_eval()