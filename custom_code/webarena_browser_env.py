import json
from pathlib import Path

import numpy as np
from PIL import Image

from browser_env import (
    ScriptBrowserEnv,
    create_id_based_action,
)

CONFIG_FILE = "config_files/0.json"
IMAGE_PATH = r"D:\!!dl_nure\Диплом Магистратура\Code\webarena\custom_code\recovered_small.png"


class WebArenaEnv:
    H = 720
    W = 1280
    C = 4
    def __init__(self):
        self.env = ScriptBrowserEnv(
            headless=False,
            slow_mo=100,
            observation_type="accessibility_tree",
            current_viewport_only=True,
            viewport_size={"width": WebArenaEnv.W, "height": WebArenaEnv.H},
        )
    def get_user_task(self):
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data["intent"]

    def setup_env(self):
        obs, info = self.env.reset(options={"config_file": CONFIG_FILE})

        annotation = obs["text"]
        screenshot = obs["image"]

        image_path = self.save_image(screenshot)

        return annotation, image_path

    def save_image(self, screenshot):
        path = Path(IMAGE_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)

        # convert to numpy array explicitly
        arr = np.asarray(screenshot, dtype=np.uint8)

        # validate shape
        expected = WebArenaEnv.H * WebArenaEnv.W * WebArenaEnv.C
        if arr.size != expected:
            raise ValueError(f"Wrong shape. Got {arr.size} numbers, expected {expected}")

        arr = arr.reshape((WebArenaEnv.H, WebArenaEnv.W, WebArenaEnv.C))

        # build image
        img = Image.fromarray(arr, "RGBA")

        # downscale x2
        img_small = img.resize((WebArenaEnv.W, WebArenaEnv.H), Image.Resampling.LANCZOS)

        # save
        out_path = path.with_suffix(".png")
        img_small.save(out_path, format="PNG")

        return str(out_path)

    def do_action(self, action_str: str):
        action = create_id_based_action(action_str)

        obs, _, terminated, _, info = self.env.step(action)

        image_path = None
        if "image" in obs:
            image_path = self.save_image(obs["image"])

        return obs["text"], image_path, terminated