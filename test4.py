from langsmith import Client
from langchain_groq import ChatGroq
from main import run_analysis
import json
import re

client = Client()

# 1. Setup your Judge Model (Llama-3.3 on Groq)
eval_llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

# 2. Rubric Prompt — instructs model to return JSON with float score + reasoning
MY_MANUAL_PROMPT = """
ACT AS: Senior AI Systems Auditor
TASK: Evaluate a Multi-Agent Deep Document Intelligence system's output against a Ground Truth Reference.

### EVALUATION DIMENSIONS:
1. Contextual Continuity (Summary Agent)
2. Structural Integrity (Action & Dependency Agent)
3. Inference & Risk Detection (Risk Agent)

### INPUTS:
{inputs}

### SYSTEM OUTPUT:
{outputs}

### GROUND TRUTH REFERENCE:
{reference_outputs}

### MANDATORY OUTPUT FORMAT:
You MUST respond ONLY with a valid JSON object. No extra text, no markdown, no code fences.
{{
    "reasoning": "Explain your reasoning for each agent here...",
    "score": 0.0
}}

The "score" MUST be a float between 0.0 and 1.0.
The "reasoning" MUST be a non-empty string.
"""


def correctness_evaluator(run, example):
    """
    Custom LangSmith evaluator that bypasses openevals to avoid
    the boolean schema conflict with Groq/Llama models.
    Returns float score + full reasoning to LangSmith dashboard.
    """

    # --- Step 1: Clean outputs (convert Pydantic objects to dicts) ---
    cleaned_outputs = {}
    for key, value in run.outputs.items():
        if isinstance(value, list):
            cleaned_outputs[key] = [
                item.model_dump() if hasattr(item, "model_dump") else item
                for item in value
            ]
        else:
            cleaned_outputs[key] = value

    # --- Step 2: Build the prompt ---
    filled_prompt = MY_MANUAL_PROMPT.format(
        inputs=json.dumps(example.inputs, indent=2),
        outputs=json.dumps(cleaned_outputs, indent=2),
        reference_outputs=json.dumps(example.outputs, indent=2),
    )

    # --- Step 3: Call Groq directly (no openevals, no schema conflict) ---
    try:
        response = eval_llm.invoke(filled_prompt)
        raw = response.content.strip()

        # Strip markdown code fences if model adds them anyway
        raw = re.sub(r"```json|```", "", raw).strip()

        parsed = json.loads(raw)

        score_val = parsed.get("score", 0.0)
        reasoning_text = parsed.get("reasoning", "No reasoning provided.")

        # Safety: coerce score to float in [0.0, 1.0]
        if isinstance(score_val, bool):
            score_val = 1.0 if score_val else 0.0
        else:
            score_val = max(0.0, min(1.0, float(score_val)))

    except json.JSONDecodeError:
        # If model still doesn't return valid JSON, fallback gracefully
        score_val = 0.0
        reasoning_text = f"JSON parsing failed. Raw model output: {raw}"

    except Exception as e:
        score_val = 0.0
        reasoning_text = f"Evaluator error: {str(e)}"

    return {
        "key": "correctness",
        "score": score_val,
        "comment": reasoning_text,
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