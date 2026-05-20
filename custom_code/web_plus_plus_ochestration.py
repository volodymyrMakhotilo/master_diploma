import json
import random
from time import sleep

import gymnasium
import gymnasium as gym
import miniwob


gymnasium.register_envs(miniwob)

experiments = list(gym.registry.keys())
experiments = [experiment for experiment in experiments if "miniwob" in experiment and "miniwob/click-scroll-list-v1" == experiment]
#experiment = experiments[random.randint(0, len(experiments))]
experiment = experiments[0]

print(experiment)

env = gymnasium.make(experiment, render_mode="human")


def find_element(dom_elements, attribute, value):
    for el in dom_elements:
        if str(el.get(attribute)) == str(value):
            return el["ref"]
    print("No elements were found")



terminated = False
truncated = False
obs, info = env.reset()
prev_actions = []
while not (terminated or truncated):
    sleep(2)
    dom = obs['dom_elements']

    dom = [{"ref": element["ref"], "text": element.get("text")} for element in dom]


    raw_json = ask_llm(image_array=obs["screenshot"], task=obs['utterance'], dom=dom, prev_actions=prev_actions)
    json_dict = json.loads(raw_json)
    prev_actions.append(raw_json)

    action = json_dict["action"]
    search_attribute, search_value = json_dict.get("search_attribute"), json_dict.get("search_value")
    text = json_dict.get("text")
    coords = json_dict.get("coords")

    target_element_ref = find_element(dom, search_attribute, search_value)

    action = env.unwrapped.create_action(
        action,
        ref=target_element_ref,
        text=text,
        coords=coords
    )

    obs, reward, terminated, truncated, info = env.step(action)

    print(reward, terminated, truncated)

if reward > 0:
    print("Success!!!")
else:
    print("Failure....")
