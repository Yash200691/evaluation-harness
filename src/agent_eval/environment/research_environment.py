"""Deterministic local document-research tools for cross-environment evaluation."""

from __future__ import annotations

from typing import Any

from src.agent_eval.evaluation.tool_registry import ToolArgumentSpec, ToolRegistry, ToolSpec


class DocumentResearchEnvironment:
    """A small in-memory document corpus; it performs no network access."""

    def __init__(self, documents: dict[str, str] | None = None):
        self.documents = documents or {
            "doc_solar": "Solar generation was 42 GWh in 2024. The report attributes growth to new rooftop installations.",
            "doc_wind": "Wind generation was 31 GWh in 2024. New turbines increased output in the northern region.",
            "doc_storage": "Battery storage capacity reached 12 GWh in 2024, supporting evening demand.",
        }

    def search_documents(self, query: str) -> dict[str, Any]:
        terms = {term.lower() for term in query.split() if len(term) > 2}
        matches = [
            {"document_id": document_id, "snippet": content[:120]}
            for document_id, content in self.documents.items()
            if not terms or any(term in (document_id + " " + content).lower() for term in terms)
        ]
        return {"documents": matches}

    def read_document(self, document_id: str) -> dict[str, Any]:
        content = self.documents.get(document_id)
        return {"document": {"document_id": document_id, "content": content}} if content is not None else {"error": f"Document {document_id} not found"}

    def extract_information(self, document_id: str, question: str) -> dict[str, Any]:
        content = self.documents.get(document_id)
        if content is None:
            return {"error": f"Document {document_id} not found"}
        return {"document_id": document_id, "question": question, "evidence": content}

    def summarize_document(self, document_id: str) -> dict[str, Any]:
        content = self.documents.get(document_id)
        if content is None:
            return {"error": f"Document {document_id} not found"}
        return {"document_id": document_id, "summary": content}

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        handlers = {
            "search_documents": self.search_documents,
            "read_document": self.read_document,
            "extract_information": self.extract_information,
            "summarize_document": self.summarize_document,
        }
        if tool_name not in handlers:
            return {"error": f"Unknown document research tool: {tool_name}"}
        try:
            return handlers[tool_name](**arguments)
        except TypeError as exc:
            return {"error": f"Invalid arguments for {tool_name}: {exc}"}


RESEARCH_TOOL_REGISTRY = ToolRegistry(tools=[
    ToolSpec(
        name="search_documents", description="Search the local document corpus.",
        arguments={"query": ToolArgumentSpec(value_type="string", required=True)},
        useful_result_path="documents", useful_result_kind="nonempty_collection",
        emitted_identifier_paths=["documents[].document_id"],
    ),
    ToolSpec(
        name="read_document", description="Read one document returned by search.",
        arguments={"document_id": ToolArgumentSpec(value_type="string", required=True)},
        reference_argument="document_id", dependencies=["search_documents"],
        useful_result_path="document.content", emitted_identifier_paths=["document.document_id"],
    ),
    ToolSpec(
        name="extract_information", description="Extract evidence for a question from a document.",
        arguments={"document_id": ToolArgumentSpec(value_type="string", required=True), "question": ToolArgumentSpec(value_type="string", required=True)},
        reference_argument="document_id", dependencies=["read_document"], useful_result_path="evidence",
    ),
    ToolSpec(
        name="summarize_document", description="Summarize one document.",
        arguments={"document_id": ToolArgumentSpec(value_type="string", required=True)},
        reference_argument="document_id", dependencies=["read_document"], useful_result_path="summary",
    ),
])
