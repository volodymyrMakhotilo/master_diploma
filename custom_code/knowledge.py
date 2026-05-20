import json
import os
from datetime import datetime
from typing import List, Dict, Optional


class KnowledgeManager:
    def __init__(self, file_path: str = "knowledge_base.json"):
        self.file_path = file_path
        self.knowledge: List[Dict] = self.load()

    def load(self) -> List[Dict]:
        if os.path.exists(self.file_path):
            try:
                with open(self.file_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except:
                return []
        return []

    def save(self):
        with open(self.file_path, "w", encoding="utf-8") as f:
            json.dump(self.knowledge, f, indent=2, ensure_ascii=False)

    def add_successful_example(self, user_task: str, global_plan: List[str],
                               final_observation: str = "", success: bool = True):
        example = {
            "timestamp": datetime.now().isoformat(),
            "task": user_task.strip(),
            "plan": global_plan,
            "success": success,
            "final_observation": final_observation[:500],  # truncate
            "tags": self._generate_tags(user_task)
        }
        self.knowledge.append(example)
        self.save()

    def _generate_tags(self, task: str) -> List[str]:
        tags = []
        keywords = ["buy", "add to cart", "search", "filter", "best selling", "2022", "product"]
        for kw in keywords:
            if kw.lower() in task.lower():
                tags.append(kw)
        return tags

    def find_similar_examples(self, user_task: str, top_k: int = 3) -> List[Dict]:
        scored = []
        for ex in self.knowledge:
            if not ex.get("success"):
                continue
            score = self._simple_similarity(user_task, ex["task"])
            scored.append((score, ex))

        scored.sort(reverse=True, key=lambda x: x[0])
        return [ex for score, ex in scored[:top_k]]

    def _simple_similarity(self, a: str, b: str) -> float:
        words_a = set(a.lower().split())
        words_b = set(b.lower().split())
        if not words_a or not words_b:
            return 0.0
        intersection = len(words_a.intersection(words_b))
        return intersection / max(len(words_a), len(words_b))