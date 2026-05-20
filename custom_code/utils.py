import openai
import base64
import json
import os
import re
from typing import List, Dict

# Set your API key
DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")


def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def ask_llm(
        prompt: str,
        image_path: str = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        model: str = DEFAULT_MODEL
) -> str:
    messages = [{"role": "user", "content": prompt}]

    if image_path:
        b64_image = encode_image(image_path)
        messages[0]["content"] = [
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{b64_image}"
                }
            }
        ]

    response = openai.ChatCompletion.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    return response.choices[0].message.content.strip()


def parse_llm_json(response: str):
    response = response.strip()

    if response.startswith("```"):
        response = re.sub(r"^```(?:json)?\s*", "", response, flags=re.IGNORECASE)
        response = re.sub(r"\s*```$", "", response)
        response = response.strip()

    try:
        return json.loads(response)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for index, char in enumerate(response):
            if char not in "{[":
                continue
            try:
                parsed, _ = decoder.raw_decode(response[index:])
                return parsed
            except json.JSONDecodeError:
                continue

    raise ValueError(f"Could not parse LLM response as JSON: {response}")
