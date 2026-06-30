import json
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from src.ai_extractor import JsonValueExtractor, load_api_key, parse_json_response


class FakeDocument:
    def __init__(self, page_content, metadata=None):
        self.page_content = page_content
        self.metadata = metadata or {}


class FakeRetriever:
    def __init__(self, docs):
        self.docs = docs
        self.last_query = None

    def invoke(self, query):
        self.last_query = query
        return self.docs


class FakeLLM:
    def __init__(self, response_text):
        self.response_text = response_text
        self.last_prompt = None

    def invoke(self, prompt):
        self.last_prompt = prompt
        return self.response_text


def fake_dotenv_module():
    def load_dotenv(dotenv_path):
        path = Path(dotenv_path)
        if not path.exists():
            return False
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ[key.strip()] = value.strip()
        return True

    return patch.dict(sys.modules, {"dotenv": types.SimpleNamespace(load_dotenv=load_dotenv)})


class JsonValueExtractorTests(unittest.TestCase):
    def test_load_api_key_reads_dotenv_file(self):
        env_path = Path(".test.env")
        env_path.write_text("GOOGLE_API_KEY=from-test\n", encoding="utf-8")
        try:
            with fake_dotenv_module(), patch.dict("os.environ", {}, clear=True):
                self.assertEqual(load_api_key(env_path), "from-test")
        finally:
            env_path.unlink(missing_ok=True)

    def test_load_api_key_rejects_missing_key(self):
        env_path = Path(".test-empty.env")
        env_path.write_text("", encoding="utf-8")
        try:
            with fake_dotenv_module(), patch.dict("os.environ", {}, clear=True):
                with self.assertRaises(RuntimeError):
                    load_api_key(env_path)
        finally:
            env_path.unlink(missing_ok=True)

    def test_parse_json_response_accepts_markdown_fenced_json(self):
        result = parse_json_response("""```json
{"selected_value": "A-100", "confidence": 0.91}
```""")

        self.assertEqual(result["selected_value"], "A-100")
        self.assertEqual(result["confidence"], 0.91)

    def test_extract_compares_input_with_retrieved_json_documents(self):
        docs = [
            FakeDocument(
                json.dumps({"code": "A-100", "name": "alpha"}, ensure_ascii=False),
                {"source": "seed.json"},
            )
        ]
        retriever = FakeRetriever(docs)
        llm = FakeLLM(
            json.dumps(
                {
                    "selected_value": {"code": "A-100", "name": "alpha"},
                    "reason": "input matches alpha",
                    "confidence": 0.87,
                },
                ensure_ascii=False,
            )
        )
        extractor = JsonValueExtractor(retriever=retriever, llm=llm)

        result = extractor.extract("alpha 값을 찾아줘")

        self.assertEqual(retriever.last_query, "alpha 값을 찾아줘")
        self.assertIn('"code": "A-100"', llm.last_prompt)
        self.assertEqual(result["selected_value"]["code"], "A-100")
        self.assertEqual(result["confidence"], 0.87)


if __name__ == "__main__":
    unittest.main()
