from custom_code.knowledge_store import append_knowledge, load_knowledge
from custom_code.utils import ask_llm, parse_llm_json


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() == "true"
    return False


def review_trajectory_for_knowledge(
        user_task: str,
        global_plan: list,
        trajectory: list,
        task_complete: bool,
        result: str,
        final_status: str,
        image_path: str | None = None
) -> dict:
    existing_knowledge = load_knowledge()

    KNOWLEDGE_MANAGER_PROMPT = f"""
    # Role
    You are a Knowledge Manager Agent for a web navigation system.
    Your only job is to decide whether the finished trajectory contains reusable knowledge.

    # Existing Knowledge
    Consider existing knowledge to avoid duplicates:
    {existing_knowledge}

    # Save Policy
    Save new knowledge only when the trajectory reveals reusable behavior that can help future executions.
    Save knowledge when there are loops, local planner mistakes, UI quirks, environment limitations, or useful observations.
    Do not save obvious one-off task details or duplicate existing knowledge.

    # Knowledge Types
    Use exactly one:
    - INFORMATIONAL: general reusable information.
    - ERORS: bugs, loops, failed actions, local planner mistakes, or execution errors.
    - OBSERVATIONS: useful notes from page behavior or trajectory.

    # Output
    Return only raw valid JSON.
    Do not return Markdown or code fences.
    Do not include explanations outside JSON.

    JSON structure:
    {{
      "save_knowledge": "False",
      "knowledge_title": "",
      "knowledge_type": "OBSERVATIONS",
      "body": ""
    }}

    # Execution Summary
    User task:
    {user_task}

    Global plan:
    {global_plan}

    Task complete:
    {task_complete}

    Result:
    {result}

    Final status:
    {final_status}

    Trajectory:
    {trajectory}
    """

    response = ask_llm(KNOWLEDGE_MANAGER_PROMPT, image_path=image_path)
    print("Knowledge Manager Response:", response)
    response_json = parse_llm_json(response)

    if _as_bool(response_json.get("save_knowledge", "False")):
        append_knowledge(
            knowledge_title=response_json.get("knowledge_title", ""),
            knowledge_type=response_json.get("knowledge_type", "OBSERVATIONS"),
            body=response_json.get("body", ""),
        )

    return response_json
