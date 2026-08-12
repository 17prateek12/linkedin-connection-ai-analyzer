"""Vertex AI Gemini role classifier — swappable via RoleClassifier port."""

from __future__ import annotations

import json
import os
import re
import time

from analyzer.adapters.classifiers import KeywordRoleClassifier
from analyzer.domain.constants import ROLE_CATEGORIES


class VertexGeminiRoleClassifier:
    name = "vertex-gemini"

    def __init__(
        self,
        project: str | None = None,
        location: str | None = None,
        model_name: str = "gemini-2.5-flash",
    ):
        self.project = project or os.environ.get("VERTEX_PROJECT", "healthcare-mf")
        self.location = location or os.environ.get("VERTEX_LOCATION", "global")
        self.model_name = model_name
        self._model = None
        self._fallback = KeywordRoleClassifier()

    def _ensure_model(self):
        if self._model is not None:
            return
        import vertexai
        from vertexai.generative_models import GenerativeModel

        vertexai.init(project=self.project, location=self.location)
        self._model = GenerativeModel(self.model_name)

    def classify(self, titles: list[str]) -> dict[str, str]:
        if not titles:
            return {}
        try:
            self._ensure_model()
        except Exception:
            return self._fallback.classify(titles)

        prompt = f"""Classify each job title below into exactly ONE of these categories:
{json.dumps(list(ROLE_CATEGORIES))}

Return ONLY a JSON object mapping each input title (verbatim, as given) to its category.
No markdown fences, no explanation, just the JSON object.

Job titles:
{json.dumps(titles)}
"""
        try:
            resp = self._model.generate_content(prompt)
            text = (resp.text or "").strip()
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
            parsed = json.loads(text)
            out = {}
            for title in titles:
                out[title] = parsed.get(title) or self._fallback.classify([title])[title]
            time.sleep(0.05)
            return out
        except Exception:
            return self._fallback.classify(titles)
