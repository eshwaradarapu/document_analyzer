from langsmith import Client
from openevals.llm import create_llm_as_judge
from main import run_analysis
from langchain_groq import ChatGroq

client = Client()

# 1. Setup your Judge Model (Llama-3.3 on Groq)
eval_llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

# 2. Rubric with DOUBLE BRACES for literal JSON format
MY_MANUAL_PROMPT = """
ACT AS: Senior AI Systems Auditor
TASK: Evaluate a Multi-Agent Deep Document Intelligence system's output against a Ground Truth Reference.

### EVALUATION DIMENSIONS:
1. Contextual Continuity (Summary Agent)
2. Structural Integrity (Action & Dependency Agent)
3. Inference & Risk Detection (Risk Agent)

### MANDATORY OUTPUT FORMAT:
You MUST return your response in the following JSON format ONLY. 
{{
    "reasoning": "Explain your reasoning for each agent here...",
    "score": 0.0
}}
"""

def correctness_evaluator(run, example):
    """
    Standard LangSmith evaluator that cleans Pydantic objects and 
    maps LLM reasoning and scores to the dashboard.
    """
    # Create the judge instance
    evaluator = create_llm_as_judge(
        judge=eval_llm, 
        prompt=MY_MANUAL_PROMPT, 
        feedback_key="correctness",
    )
    
    # CRITICAL: Clean the outputs (convert Pydantic objects to dicts)
    cleaned_outputs = {}
    for key, value in run.outputs.items():
        if isinstance(value, list):
            cleaned_outputs[key] = [
                item.model_dump() if hasattr(item, 'model_dump') else item 
                for item in value
            ]
        else:
            cleaned_outputs[key] = value

    # Run the evaluator
    result = evaluator(
        inputs=example.inputs, 
        outputs=cleaned_outputs, 
        reference_outputs=example.outputs
    )

    # 3. SAFETY HANDLING: Extract score and reasoning from the result
    score_val = result.get("score")
    
    # Handle boolean responses from the model
    if isinstance(score_val, bool):
        score_val = 1.0 if score_val else 0.0
    elif score_val is None:
        score_val = 0.0
    
    # Handle the reasoning/explanation key safely
    reasoning_text = result.get("reasoning") or result.get("explanation") or "No reasoning provided."

    return {
        "key": "correctness",
        "score": float(score_val),
        "comment": reasoning_text 
    }

def target(inputs: dict):
    """Entry point for the experiment"""
    return run_analysis(inputs["document_text"])

if __name__ == "__main__":
    experiment_results = client.evaluate(
        target,
        data="multi_agent_dataset", 
        evaluators=[correctness_evaluator],
        experiment_prefix="Deep_Doc_Intelligence_Final_Eval",
        max_concurrency=1, 
    )