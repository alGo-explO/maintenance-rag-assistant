import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from maintenance_rag.assistant import NO_ANSWER, ask, verify_excerpts
from maintenance_rag.documents import load_chunks
from maintenance_rag.gemini import EMBEDDING_DIMENSIONS, EMBEDDING_VERSION, GeminiClient, GeminiError
from maintenance_rag.index import open_index

ROOT = Path(__file__).resolve().parents[1]
QUESTION = "What should I check first if the Atlas LP-20 is printing blank labels?"


def gemini_fixture(url, **kwargs):
    """Stub Gemini at the HTTP boundary while exercising real ChromaDB calls."""
    payload = kwargs["json"]
    relevant = [1.0, 0.0] + [0.0] * (EMBEDDING_DIMENSIONS - 2)
    unrelated = [0.0, 1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 2)
    if url.endswith(":batchEmbedContents"):
        data = {
            "embeddings": [
                {"values": relevant if "Blank labels" in item["content"]["parts"][0]["text"] else unrelated}
                for item in payload["requests"]
            ]
        }
    elif url.endswith(":embedContent"):
        data = {"embedding": {"values": relevant}}
    elif url.endswith(":generateContent"):
        prompt = _parse_prompt(payload)
        excerpts = []
        if prompt["question"] == QUESTION:
            first = prompt["sources"][0]
            excerpts.append({"source": first["source"], "quote": first["paragraphs"][0]})
        data = {
            "candidates": [{
                "finishReason": "STOP",
                "content": {"parts": [{"text": json.dumps({"excerpts": excerpts})}]},
            }]
        }
    else:
        raise AssertionError(f"Unexpected Gemini method in {url}")
    return Mock(status_code=200, json=Mock(return_value=data))


def _parse_prompt(payload):
    return json.loads(payload["contents"][0]["parts"][0]["text"])


class RagTests(unittest.TestCase):
    def setUp(self):
        self.chunks = load_chunks(ROOT / "knowledge_base")
        self.gemini = GeminiClient("test-key")
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.index_path = Path(temporary.name)

    def test_chunks_preserve_document_sections_and_paragraphs(self):
        self.assertEqual(len(self.chunks), 12)
        self.assertEqual(len({chunk.id for chunk in self.chunks}), 12)
        printer = next(chunk for chunk in self.chunks if chunk.section == "Blank labels")
        self.assertEqual(printer.filename, "label-printer.md")
        self.assertEqual(len(printer.paragraphs), 2)

    @patch("maintenance_rag.gemini.requests.post", side_effect=gemini_fixture)
    def test_pipeline_retrieves_answers_and_abstains(self, post):
        collection = open_index(self.index_path, self.chunks, EMBEDDING_VERSION, self.gemini.embed_documents)
        answer = ask(QUESTION, collection, self.gemini)
        self.assertEqual(len(answer.retrieved), 4)
        self.assertEqual(answer.retrieved[0].chunk.section, "Blank labels")
        self.assertEqual(answer.excerpts[0].source, 1)
        self.assertEqual(answer.excerpts[0].text, answer.retrieved[0].chunk.paragraphs[0])

        unsupported = ask("What is the elevator inspection interval?", collection, self.gemini)
        self.assertEqual(unsupported.excerpts, ())
        self.assertEqual(len(unsupported.retrieved), 4)
        self.assertEqual(post.call_count, 5)

        batch, query, generation = (call.kwargs["json"] for call in post.call_args_list[:3])
        self.assertEqual(len(batch["requests"]), len(self.chunks))
        self.assertEqual(batch["requests"][0]["outputDimensionality"], EMBEDDING_DIMENSIONS)
        self.assertEqual(query["content"]["parts"][0]["text"], f"task: question answering | query: {QUESTION}")
        self.assertEqual(generation["generationConfig"]["responseMimeType"], "application/json")
        self.assertEqual(len(_parse_prompt(generation)["sources"]), len(answer.retrieved))

    @patch("maintenance_rag.gemini.requests.post", side_effect=gemini_fixture)
    def test_reuses_index_and_versions_edits(self, post):
        collection = open_index(self.index_path, self.chunks, EMBEDDING_VERSION, self.gemini.embed_documents)
        reopened = open_index(self.index_path, self.chunks, EMBEDDING_VERSION, self.gemini.embed_documents)
        self.assertEqual(collection.name, reopened.name)
        self.assertEqual(post.call_count, 1)

        first, *rest = self.chunks
        edited = (replace(first, text=first.text + " Report the outcome."), *rest)
        updated = open_index(self.index_path, edited, EMBEDDING_VERSION, self.gemini.embed_documents)
        self.assertNotEqual(updated.name, collection.name)
        self.assertEqual(updated.get(ids=[first.id])["documents"], [edited[0].text])
        self.assertEqual(post.call_count, 2)

    @patch("maintenance_rag.gemini.requests.post", side_effect=gemini_fixture)
    def test_rejects_changed_quotes_and_wrong_source(self, _post):
        collection = open_index(self.index_path, self.chunks, EMBEDDING_VERSION, self.gemini.embed_documents)
        hits = ask(QUESTION, collection, self.gemini).retrieved
        quote = hits[0].chunk.paragraphs[0]
        valid = {"source": 1, "quote": quote}
        invalid = (
            {"source": 1, "quote": "The printer requires a factory reset."},
            {"source": 1, "quote": quote.split(". ")[1]},
            {"source": 2, "quote": quote},
            {"source": 5, "quote": quote},
        )
        for item in invalid:
            with self.subTest(item=item):
                self.assertEqual(verify_excerpts({"excerpts": [valid, item]}, hits), ())

    @patch("maintenance_rag.gemini.requests.post", return_value=Mock(status_code=429))
    def test_api_quota_error_is_safe_to_display(self, _post):
        with self.assertRaisesRegex(GeminiError, "quota or rate limit"):
            self.gemini.embed_query(QUESTION)

    def test_streamlit_cold_start_defers_chroma_import(self):
        check = """
import sys
from streamlit.testing.v1 import AppTest

app = AppTest.from_file("app.py").run()
assert not app.exception, app.exception
assert app.title[0].value == "Maintenance Desk"
assert "chromadb" not in sys.modules
"""
        result = subprocess.run(
            [sys.executable, "-c", check], cwd=ROOT, capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
    @patch("maintenance_rag.gemini.requests.post", side_effect=gemini_fixture)
    def test_streamlit_shows_answer_and_retrieval_trace(self, _post):
        def temporary_index(_path, *args):
            return open_index(self.index_path, *args)

        with patch("maintenance_rag.index.open_index", side_effect=temporary_index):
            app = AppTest.from_file(str(ROOT / "app.py")).run()
            next(button for button in app.button if button.label == "Blank printer labels").click().run()
            self.assertEqual(app.text_input[0].value, QUESTION)
            next(button for button in app.button if button.label == "Ask the knowledge base").click().run()
            self.assertFalse(app.exception)
            self.assertIn("Retrieved passages", [heading.value for heading in app.subheader])
            self.assertTrue(any("Blank labels · Cited" in panel.label for panel in app.expander))

            app.text_input[0].set_value("What is the elevator inspection interval?")
            next(button for button in app.button if button.label == "Ask the knowledge base").click().run()
            self.assertFalse(app.exception)
            self.assertIn(NO_ANSWER, [message.value for message in app.info])


if __name__ == "__main__":
    unittest.main()
