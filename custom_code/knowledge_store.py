import json
from pathlib import Path


KNOWLEDGE_FILE = Path(__file__).with_name("knowledge_examples.json")
ALLOWED_KNOWLEDGE_TYPES = {"INFORMATIONAL", "ERORS", "OBSERVATIONS"}


def load_knowledge() -> list:
    if not KNOWLEDGE_FILE.exists():
        return []

    with open(KNOWLEDGE_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        return []

    return data


def save_knowledge_items(items: list) -> None:
    with open(KNOWLEDGE_FILE, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)


def get_knowledge_titles() -> list[str]:
    return [
        item.get("knowledge_title", "")
        for item in load_knowledge()
        if item.get("knowledge_title")
    ]


def get_knowledge_by_title(knowledge_title: str) -> dict | None:
    for item in load_knowledge():
        if item.get("knowledge_title") == knowledge_title:
            return item
    return None


def append_knowledge(knowledge_title: str, knowledge_type: str, body) -> None:
    if not knowledge_title or not body:
        return

    if knowledge_type not in ALLOWED_KNOWLEDGE_TYPES:
        knowledge_type = "OBSERVATIONS"

    items = load_knowledge()
    items.append({
        "knowledge_title": knowledge_title,
        "knowledge_type": knowledge_type,
        "body": body
    })
    save_knowledge_items(items)
