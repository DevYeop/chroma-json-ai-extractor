from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol


DEFAULT_MODEL = "models/gemini-2.5-flash"
DEFAULT_EMBEDDING_MODEL = "models/text-embedding-004"
DEFAULT_CHROMA_PATH = "chroma_db"
DEFAULT_COLLECTION_NAME = "json_documents"


class Retriever(Protocol):
    def invoke(self, query: str) -> Iterable[Any]:
        """Return documents that are relevant to the query."""


class LLM(Protocol):
    def invoke(self, prompt: str) -> Any:
        """Return an LLM response for the prompt."""


def load_api_key(env_path: str | Path = ".env") -> str:
    """Load the Gemini API key from .env without hard-coding secrets."""
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise RuntimeError(
            "python-dotenv is required. Install dependencies with `pip install -r requirements.txt`."
        ) from exc

    load_dotenv(dotenv_path=env_path)
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is missing. Add it to .env.")
    return api_key


def parse_json_response(response: Any) -> dict[str, Any]:
    """Parse JSON from a Gemini/LangChain response."""
    text = _response_to_text(response).strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM response was not valid JSON: {text}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("LLM response JSON must be an object.")
    return parsed


@dataclass
class JsonValueExtractor:
    """Compare user input with JSON documents from Chroma and extract the best value."""

    retriever: Retriever
    llm: LLM

    def extract(self, user_input: str) -> dict[str, Any]:
        documents = list(self.retriever.invoke(user_input))
        prompt = build_extraction_prompt(user_input=user_input, documents=documents)
        return parse_json_response(self.llm.invoke(prompt))


def build_extraction_prompt(user_input: str, documents: Iterable[Any]) -> str:
    context = "\n\n".join(_format_document(index, doc) for index, doc in enumerate(documents, start=1))
    if not context:
        context = "No related JSON documents were found in Chroma DB."

    return f"""You are an AI that compares a user's input with JSON documents retrieved from Chroma DB.

User input:
{user_input}

Retrieved JSON documents:
{context}

Select the most appropriate value from the retrieved JSON for the user input.
Return only valid JSON with this shape:
{{
  "selected_value": object | string | number | null,
  "reason": "short explanation",
  "confidence": number
}}
"""


def create_extractor(
    chroma_path: str = DEFAULT_CHROMA_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    model: str = DEFAULT_MODEL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    search_k: int = 4,
) -> JsonValueExtractor:
    """Create a production extractor backed by Chroma DB and Gemini."""
    api_key = load_api_key()

    from langchain_chroma import Chroma
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

    embeddings = GoogleGenerativeAIEmbeddings(model=embedding_model, google_api_key=api_key)
    vector_store = Chroma(
        collection_name=collection_name,
        persist_directory=chroma_path,
        embedding_function=embeddings,
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": search_k})
    llm = ChatGoogleGenerativeAI(model=model, google_api_key=api_key, temperature=0)

    return JsonValueExtractor(retriever=retriever, llm=llm)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract an appropriate JSON value using Chroma DB and Gemini.")
    parser.add_argument("user_input", help="Input text to compare with JSON documents in Chroma DB.")
    parser.add_argument("--chroma-path", default=DEFAULT_CHROMA_PATH, help="Persisted Chroma DB directory.")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION_NAME, help="Chroma collection name.")
    parser.add_argument("--search-k", type=int, default=4, help="Number of Chroma documents to retrieve.")
    args = parser.parse_args()

    extractor = create_extractor(
        chroma_path=args.chroma_path,
        collection_name=args.collection,
        search_k=args.search_k,
    )
    result = extractor.extract(args.user_input)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    # TODO: Send this result JSON to the backend or another AI model
    # once the integration target and API contract are decided.


def _format_document(index: int, doc: Any) -> str:
    content = getattr(doc, "page_content", str(doc))
    metadata = getattr(doc, "metadata", None)
    metadata_text = f"\nmetadata: {json.dumps(metadata, ensure_ascii=False)}" if metadata else ""
    return f"[document {index}]\n{content}{metadata_text}"


def _response_to_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, list):
        return "\n".join(str(part) for part in content)
    return str(content)


if __name__ == "__main__":
    main()
