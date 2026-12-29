import agents
import rag_utils
import ui_theme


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


def test_ui_theme_uses_data_uri_logos_and_proper_disabled_css():
    sidebar_html = ui_theme.render_sidebar_brand()
    header_html = ui_theme.render_header(indexed=True, file_count=3, demo_mode=True)

    # No raw <svg> passed to st.html() sanitizer
    assert "<svg" not in sidebar_html
    assert "<svg" not in header_html
    assert "data:image/svg+xml;base64," in sidebar_html
    assert "data:image/svg+xml;base64," in header_html
    assert "SAMPLE WORKSPACE" in header_html

    # Disabled primary buttons must be explicitly excluded from the glowing CTA rule
    assert 'button[kind="primary"]:not(:disabled)' in ui_theme.STUDIO_CSS
    assert 'button[kind="primary"]:disabled' in ui_theme.STUDIO_CSS


def test_agent_dag_html_renders_svg_and_revision_loop():
    state = ui_theme.default_pipeline_state()
    state["analyst"] = {"status": "revised", "meta": "Revised draft v2"}
    state["verifier"] = {"status": "ok", "meta": "PASS · grounding 94%"}
    dag_html = ui_theme.render_agent_dag_html(
        state, overall_status="PASS", elapsed_ms=2840, revisions_used=1
    )
    assert "<svg" in dag_html
    assert "REVISE LOOP · 1 RETRY" in dag_html
    assert "animateMotion" in dag_html
    assert "2.84s" in dag_html
    assert "ROUTER" in dag_html
    assert "SYNTHESIZER" in dag_html


def test_render_empty_state_escapes_content():
    card = ui_theme.render_empty_state("No <items>", "Add & upload files", badge="TEST")
    assert "No &lt;items&gt;" in card
    assert "Add &amp; upload files" in card
    assert "TEST" in card


def test_agent_dag_html_escapes_closing_script_tag_in_nodes_json():
    state = ui_theme.default_pipeline_state()
    state["router"] = {"status": "warn", "meta": "</script><script>alert(1)</script>"}
    dag_html = ui_theme.render_agent_dag_html(state, overall_status="WARN")
    # Extract the inline JS assignment line and confirm no literal </script> breakout exists
    js_line = next(ln for ln in dag_html.splitlines() if ln.strip().startswith("const nodes = "))
    assert "</script>" not in js_line
    assert "<\\/script>" in js_line


def test_highlight_query_terms_does_not_match_html_entities():
    text = 'A & B "hello" <tag> values'
    highlighted = rag_utils.highlight_query_terms(text, "amp quot lt gt")
    assert highlighted == 'A &amp; B &quot;hello&quot; &lt;tag&gt; values'
    assert "<mark" not in highlighted


def test_app_cmd_meta_escapes_selected_model():
    from pathlib import Path

    source = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")
    assert "import html" in source
    assert "html.escape(str(selected_model))" in source
