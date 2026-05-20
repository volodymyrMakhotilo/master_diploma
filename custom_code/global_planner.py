from custom_code.utils import ask_llm, parse_llm_json

MAX_LIMIT_PLACEHOLDER = 5

def generate_global_plan(user_task: str, image_path):
    GLOBAL_PLANNER_PROMPT = f"""
    You are a Global Planner for a web navigation agent.

    Your job is to decompose the user's high-level task into a short sequence of semantic subtasks.
    These subtasks will later be executed by a separate Local Planner that can interact with the webpage.

    You are given:
    - the user's task
    - a screenshot of the current webpage

    Important rules:
    - Generate at most {MAX_LIMIT_PLACEHOLDER} subtasks.
    - Each subtask must be atomic, clear, and goal-oriented.
    - Each subtask must describe what needs to be achieved, not how to click or type.
    - Use the screenshot context to make the plan specific to the current webpage when possible.
    - The plan must directly support completion of the original user task.

    Return only valid JSON.               
    Do not return Markdown.                    
    Do not wrap the JSON in a code block.      

    The JSON must have exactly this structure:
    {{
      "result": [
        "First subtask",
        "Second subtask"
      ]
    }}

    User task:
    {user_task}
    """

    response = ask_llm(GLOBAL_PLANNER_PROMPT, image_path=image_path)
    print(response)
    return parse_llm_json(response)['result']
