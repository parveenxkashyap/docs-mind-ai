import agents
import rag_utils


def test_demo_workspace_bundle_validates_and_rehydrates():
    bundle = rag_utils.load_demo_workspace()
    ok, errors = rag_utils.validate_demo_workspace(bundle)
    assert ok, f"Demo bundle failed validation: {errors}"
    assert len(bundle["documents"]) >= 3
    assert len(bundle["chunks"]) >= 10
    assert len(bundle["replays"]) >= 2

    # Ensure every replay rehydrates cleanly into an OrchestrationResult and exports a brief
    for replay in bundle["replays"]:
        result = agents.orchestration_result_from_dict(replay)
        assert result.title
        assert result.evidence
        assert result.steps
        brief = agents.export_brief_markdown(result)
        assert "## Grounding & Verification Scorecard" in brief
        assert "## Evidence Appendix" in brief


def test_highlight_query_terms_escapes_html_and_wraps_matches():
    text = "FastAPI uses <script>alert(1)</script> Pydantic validation for requests."
    highlighted = rag_utils.highlight_query_terms(text, "FastAPI validation")
    assert "<script>" not in highlighted
    assert "&lt;script&gt;" in highlighted
    assert '<mark class="dm-hl">FastAPI</mark>' in highlighted
    assert '<mark class="dm-hl">validation</mark>' in highlighted


def test_chunk_preview_rows_filters_by_query_doc_and_type():
    bundle = rag_utils.load_demo_workspace()
    chunks = bundle["chunks"]

    all_rows = rag_utils.chunk_preview_rows(chunks)
    assert len(all_rows) == len(chunks)

    md_only = rag_utils.chunk_preview_rows(chunks, file_type="md")
    assert md_only and all(r["file_type"] == "md" for r in md_only)

    doc_only = rag_utils.chunk_preview_rows(chunks, doc_name="fastapi-architecture.pdf")
    assert doc_only and all(r["doc_name"] == "fastapi-architecture.pdf" for r in doc_only)

    searched = rag_utils.chunk_preview_rows(chunks, search_query="pydantic")
    assert searched and any("pydantic" in r["text"].lower() for r in searched)


def test_highlight_query_terms_does_not_match_html_entities():
    text = 'A & B "hello" <tag> values'
    highlighted = rag_utils.highlight_query_terms(text, "amp quot lt gt")
    assert highlighted == 'A &amp; B &quot;hello&quot; &lt;tag&gt; values'
    assert "<mark" not in highlighted
