import re

from custom_code.utils import ask_llm, parse_llm_json

REASONING_SIZE = 200


def _is_valid_action_id(action: str, website_annotation: str) -> bool:
    if action.startswith(("press", "scroll", "goto", "new_tab", "go_back", "go_forward", "tab_focus", "close_tab", "stop")):
        return True

    match = re.search(r"^(click|hover|type) ?\[(\d+)\]", action)
    if not match:
        return False

    element_id = match.group(2)
    return f"[{element_id}]" in website_annotation

def generate_local_action(
        website_annotation: str,
        image_path: str,
        reasoner_hint: str,
        image_observation: str,
        action_effect: str,
        user_task: str
):
    LOCAL_PLANNER_PROMPT = f"""
    You are a Agent tasked with navigating a web page.
    Choose exactly one executable browser action using the user task, screenshot, annotation, and reviewer feedback.
    
    Rules:
    - Treat reviewer hint as the main short-term objective unless it contradicts the screenshot or annotation.
    - Use only one action.
    - For click, hover, and type, element_id must be a numeric ID copied exactly from the annotation, for example click [123].
    - Before returning, double-check that every ID used in action appears exactly in Annotation.
    - If the needed target has no visible numeric ID in the annotation, use scroll, keyboard, or another valid action instead of inventing an ID.
    - If the needed target is not visible, use scroll, go_back, or another action likely to reveal it.
    - If the user task is already answered on the page, use stop [answer].
    - reasoning must briefly explain why the selected action and ID are valid.

    Valid action formats. Do not remove [ or ] characters, they are mandatory.
    - click [element_id]
    - hover [element_id]
    - type [element_id] [<text>] [enter_flag] / [0] or [1]
    - press [key_combination]
    - scroll [up|down]
    - goto [url]
    - new_tab
    - go_back
    - go_forward
    - tab_focus [page_number]
    - close_tab
    - stop [answer]
    
    Key combinations:
    - Enter
    - ArrowDown
    - ArrowUp
    
    Do not wrap output with ```json
    Return only raw text with valid JSON.
    Do not return Markdown.
    Do not include explanations outside JSON.
    Do not wrap the JSON in a code block.
    The first character must be {{ and the last character must be }}.

    The JSON must have exactly this structure:
    {{
      "reasoning": "",
      "action": ""
    }}

    If the task is complete, still return the same JSON structure and put the final answer inside the action:
    {{
      "reasoning": "The requested name and price are visible, so the task can be completed.",
       "action": "stop [The cheapest women's jacket is Example Jacket at $12.99.]"
    }}

    Reasoning size limit: {REASONING_SIZE} characters

    User task:
    {user_task}

    Reviewer hint:
    {reasoner_hint}

    Reviewer image observation:
    {image_observation}

    Reviewer previous action effect:
    {action_effect}

    Annotation:
    {website_annotation}
    """
    response = ask_llm(LOCAL_PLANNER_PROMPT, image_path=image_path)
    print(response)
    response_json = parse_llm_json(response)
    action = response_json['action']
    reasoning = response_json['reasoning']

    if not _is_valid_action_id(action, website_annotation):
        action = "scroll [down]"
        reasoning = "Rejected invalid or non-annotated element ID; scrolling may reveal a valid target ID."

    return action, reasoning
