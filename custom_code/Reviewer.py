from custom_code.knowledge_store import (
    get_knowledge_by_title,
    get_knowledge_titles,
)
from custom_code.utils import ask_llm, parse_llm_json


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() == "true"
    return False


def _reviewer_prompt(
        user_task: str,
        global_plan: list,
        last_actions: list,
        knowledge_titles: list[str],
        loaded_knowledge: dict | None = None
) -> str:
    loaded_knowledge_text = loaded_knowledge if loaded_knowledge else "No loaded knowledge."

    return f"""
    # Role
    You are a Reviewer Agent for a web navigation system.
    Analyze screenshot and trajectory in order to determine progress.
    Use precise minimal language.

    # Goal
    Evaluate the current page against the user task and full global plan.
    Produce the next atomic hint for the Local Planner.

    # Knowledge
    Available knowledge titles:
    {knowledge_titles}

    Loaded knowledge:
    {loaded_knowledge_text}

    Always decide whether existing knowledge is needed.
    If needed, return only this JSON and no other fields:
    {{
      "knowledge_request": {{
        "knowledge_title": "title_from_available_knowledge_titles"
      }}
    }}

    # Review Rules
    - Take the global plan as a hint for how to complete the user task.
    - hint_to_actor must be one atomic next instruction; no vague feedback or multi-step hints.
    - If no action has been taken yet, create the first atomic hint for the earliest incomplete global plan item.
    - If the latest action did not help or repeated a loop, give a specific different next action.
    - Set task_complete=True only when the full user task is visibly complete; then put the final answer in result.
    - If task_complete=False, result must be "".
    - image_observation must describe the relevant visible state after the previous action.
    - action_effect must summarize how the latest action affected progress.
    - hint_to_actor must be based on image_observation and action_effect.
    - If required page content is not visible, hint one scroll action.

    # Output
    Return only raw valid JSON.
    Do not return Markdown or code fences.
    Do not include explanations outside JSON.
    The first character must be {{ and the last character must be }}.

    Normal JSON structure:
    {{
      "task_complete": "False",
      "result": "",
      "image_observation": "",
      "action_effect": "",
      "hint_to_actor": ""
    }}

    User task:
    {user_task}

    Full global plan:
    {global_plan}

    Trajectory of previous states:
    {last_actions}
    """


def review_global_progress(
        user_task: str,
        global_plan: list,
        last_actions: list,
        image_path: str
):
    knowledge_titles = get_knowledge_titles()
    prompt = _reviewer_prompt(
        user_task=user_task,
        global_plan=global_plan,
        last_actions=last_actions,
        knowledge_titles=knowledge_titles,
    )

    response = ask_llm(prompt, image_path=image_path)
    print(response)
    response_json = parse_llm_json(response)

    if "knowledge_request" in response_json:
        requested_title = response_json["knowledge_request"].get("knowledge_title", "")
        loaded_knowledge = get_knowledge_by_title(requested_title)
        prompt = _reviewer_prompt(
            user_task=user_task,
            global_plan=global_plan,
            last_actions=last_actions,
            knowledge_titles=knowledge_titles,
            loaded_knowledge=loaded_knowledge,
        )
        response = ask_llm(prompt, image_path=image_path)
        print(response)
        response_json = parse_llm_json(response)

    return (
        response_json['hint_to_actor'],
        _as_bool(response_json['task_complete']),
        response_json['result'],
        response_json['image_observation'],
        response_json['action_effect']
    )
