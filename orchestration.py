from custom_code.Reviewer import review_global_progress
from custom_code.global_planner import generate_global_plan
from custom_code.knowledge_manager_agent import review_trajectory_for_knowledge
from custom_code.local_planner import generate_local_action
from custom_code.webarena_browser_env import WebArenaEnv


user_task = "How many reviews does Josie Yoga Jacket have? And what is their summary."
max_iterations = 10


def finish_execution(
        user_task: str,
        global_plan: list,
        trajectory: list,
        task_complete: bool,
        result: str,
        final_status: str,
        image_path: str | None
):
    review_trajectory_for_knowledge(
        user_task=user_task,
        global_plan=global_plan,
        trajectory=trajectory,
        task_complete=task_complete,
        result=result,
        final_status=final_status,
        image_path=image_path
    )


def run_agent():
    web_arena = WebArenaEnv()
    annotation, image_path = web_arena.setup_env()

    print(f"New Task: {user_task}")
    global_plan = generate_global_plan(user_task, image_path)

    trajectory = []
    iteration = 0

    while iteration < max_iterations:
        reasoner_hint, task_complete, result, image_observation, action_effect = review_global_progress(
            user_task=user_task,
            global_plan=global_plan,
            last_actions=trajectory,
            image_path=image_path
        )

        if task_complete:
            print("Result:", result)
            finish_execution(
                user_task=user_task,
                global_plan=global_plan,
                trajectory=trajectory,
                task_complete=True,
                result=result,
                final_status="task_complete",
                image_path=image_path
            )
            return result

        action, reasoning = generate_local_action(
            annotation,
            image_path,
            reasoner_hint=reasoner_hint,
            image_observation=image_observation,
            action_effect=action_effect,
            user_task=user_task
        )

        trajectory.append({
            "iteration": iteration + 1,
            "image_observation": image_observation,
            "new_action": action,
            "new_action_reason": reasoning
        })

        print("Trajectory:", trajectory)

        try:
            annotation, image_path, terminated = web_arena.do_action(action)
        except Exception as exc:
            trajectory[-1]["execution_error"] = str(exc)
            print("Execution error:", exc)
            finish_execution(
                user_task=user_task,
                global_plan=global_plan,
                trajectory=trajectory,
                task_complete=False,
                result="",
                final_status="execution_error",
                image_path=image_path
            )
            return None

        iteration += 1

        if terminated:
            print("Environment terminated before reviewer marked task complete.")
            finish_execution(
                user_task=user_task,
                global_plan=global_plan,
                trajectory=trajectory,
                task_complete=False,
                result="",
                final_status="environment_terminated",
                image_path=image_path
            )
            return None

    print("Maximum iteration limit reached.")
    finish_execution(
        user_task=user_task,
        global_plan=global_plan,
        trajectory=trajectory,
        task_complete=False,
        result="",
        final_status="max_iterations_reached",
        image_path=image_path
    )
    return None


run_agent()
