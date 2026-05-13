import os
from deepeval import evaluate
from deepeval.test_case import LLMTestCase, SingleTurnParams 
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, GEval
from deepeval.models import DeepEvalBaseLLM
from langchain_groq import ChatGroq
from agents.action_agent import action_agent

import os

# Create the folder if it doesn't exist and tell DeepEval to use it
os.environ["DEEPEVAL_RESULTS_FOLDER"] = "./test_results1"

# -------- 1. GROQ EVALUATOR --------
class GroqEvaluator(DeepEvalBaseLLM):
    def __init__(self):
        self.model = None

    def load_model(self):
        self.model = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0
        )

    def generate(self, prompt: str) -> str:
        if self.model is None:
            self.load_model()
        return self.model.invoke(prompt).content

    async def a_generate(self, prompt: str) -> str:
        return self.generate(prompt)

    def get_model_name(self):
        return "groq-llama-3.3-70b"

evaluator = GroqEvaluator()

# -------- 2. CUSTOM GEVAL METRICS (Like your reference code) --------
# This gives you that "Reasoning" per test case
extraction_quality = GEval(
    name="Extraction Quality",
    criteria="The agent should extract all project-related tasks while ignoring social/casual chatter.",
    evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
    model=evaluator,
    threshold=0.8,
    verbose_mode=False
)

# -------- 3. SCENARIOS --------
scenarios = [
        {
            "name": "Long Document - Infrastructure Overhaul",
            "text": """
            PROJECT DELTA - INFRASTRUCTURE OVERHAUL CHARTER
            This document outlines the strategic migration of legacy systems. 
            Sai must lead the infrastructure audit by the 15th of next month. 
            Once Sai completes the hardware audit, Janardhan will need to order cloud instances. 
            Janardhan’s order is strictly dependent on the audit report being signed off.
            Eshwar is responsible for the API gateway refactor, which can't start until cloud instances are provisioned. 
            Finally, Team Alpha will manage load testing after the refactor is complete.
            Also, we decided against using serverless for now due to cost concerns.
            """
        },
        {
            "name": "Medium Length - Meeting Sync",
            "text": """
            TRANSCRIPT: PRODUCT SYNC
            Host: Blockers? 
            Sai: DB migration is halfway done. I'll finish by Friday.
            Eshwar: I'll start the frontend integration as soon as Sai gives the green light.
            Host: Team Alpha, please draft the test cases by Monday.
            Speaker 4: Should we change the logo? 
            Host: No, focus on functional requirements only.
            """
        },
        {
            "name": "Short Snippet - Slack",
            "text": "Eshwar, update the payment gateway documentation by EOD today."
        },
        {
            "name": "None Case - Casual Conversation",
            "text": "The team went for pizza today. It was great. We should go back next month."
        }
    ]
    
# -------- 4. TEST CASE GENERATION --------
test_cases = []
for scene in scenarios:
    state = {"document_text": scene["text"]}
    prediction = action_agent(state)
    actual_output = str([item.model_dump() for item in prediction["action_items"]])

    test_cases.append(LLMTestCase(
        input=scene["text"],
        actual_output=actual_output,
        retrieval_context=[scene["text"]],
        name=scene["name"]
    ))

# -------- 5. RUN EVALUATION --------
if __name__ == "__main__":
    # This block will now output results test-case by test-case
    evaluate(
    test_cases=test_cases,
    metrics=[
        AnswerRelevancyMetric(
            model=evaluator,
            threshold=0.7,
            verbose_mode=False
        ),
        FaithfulnessMetric(
            model=evaluator,
            threshold=0.7,
            verbose_mode=False
        ),
        extraction_quality
    ]
)