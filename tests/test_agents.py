import json

import agents


def _sample_docs(query, k, use_mmr, doc_filter):
    return [
        {
            "chunk_id": "doc-p1-c0",
            "doc_name": "fastapi.pdf",
            "page": 1,
            "section": "Validation",
            "score": 0.86,
            "text": "FastAPI uses Pydantic models to validate incoming request payloads.",
        },
        {
            "chunk_id": "doc-p2-c1",
            "doc_name": "fastapi.pdf",
            "page": 2,
            "section": "Errors",
            "score": 0.72,
            "text": "Validation errors automatically return HTTP 422 JSON responses.",
        },
    ][:k]


def _make_mock_llm(responses):
    calls = []

    def _llm(system_prompt, user_prompt, temperature, role_name):
        calls.append({"role": role_name, "temperature": temperature, "user": user_prompt})
        resp = responses.get(role_name)
        if callable(resp):
            return resp(len([c for c in calls if c["role"] == role_name]))
        return resp

    return _llm, calls


def test_agent_team_happy_path_runs_all_five_agents_and_emits_handoffs():
    llm_fn, calls = _make_mock_llm(
        {
            "manager": json.dumps(
                {
                    "intent": "qa",
                    "sub_queries": ["FastAPI request validation", "validation errors HTTP status"],
                    "use_mmr": True,
                    "k_per_query": 2,
                    "criteria": ["Explain Pydantic usage", "Mention HTTP status code"],
                }
            ),
            "analyst": json.dumps(
                {
                    "summary": "FastAPI relies on Pydantic.",
                    "draft_markdown": "FastAPI validates inputs using Pydantic [S1] and returns HTTP 422 on error [S2].",
                    "claims": [{"claim": "Uses Pydantic", "source_ids": ["S1"]}],
                    "gaps": [],
                }
            ),
            "reviewer": json.dumps(
                {
                    "verdict": "PASS",
                    "grounding_score": 0.94,
                    "issues": [],
                    "revision_instructions": "",
                }
            ),
            "formatter": json.dumps(
                {
                    "title": "FastAPI Validation Overview",
                    "final_markdown": "**Validation**: Uses Pydantic [S1]. **Errors**: Returns 422 [S2].",
                    "follow_ups": ["How to customize 422 errors?", "What about query params?", "Nested models?"],
                }
            ),
        }
    )

    result = agents.run_agent_team("How does FastAPI validate requests?", _sample_docs, llm_fn)

    assert [s.agent for s in result.steps] == ["manager", "researcher", "analyst", "reviewer", "formatter"]
    assert len(result.handoffs) == 4
    assert result.review.verdict == "PASS"
    assert result.review.grounding_score == 0.94
    assert result.revisions_used == 0
    assert result.title == "FastAPI Validation Overview"
    assert len(result.evidence) == 2
    assert len(result.follow_ups) == 3
    assert [c["role"] for c in calls] == ["manager", "analyst", "reviewer", "formatter"]


def test_agent_team_revise_loop_triggers_once_and_respects_cap():
    llm_fn, calls = _make_mock_llm(
        {
            "manager": json.dumps({"intent": "qa", "sub_queries": ["validation"], "criteria": ["Cite sources"]}),
            "analyst": lambda n: json.dumps(
                {
                    "summary": "Draft",
                    "draft_markdown": (
                        "Initial draft missing citation."
                        if n == 1
                        else "Revised draft using Pydantic [S1]."
                    ),
                    "claims": [],
                    "gaps": [],
                }
            ),
            "reviewer": lambda n: json.dumps(
                {
                    "verdict": "REVISE" if n == 1 else "PASS",
                    "grounding_score": 0.55 if n == 1 else 0.91,
                    "issues": ["Missing [S1] citation"] if n == 1 else [],
                    "revision_instructions": "Add [S1]." if n == 1 else "",
                }
            ),
            "formatter": json.dumps(
                {
                    "title": "Revised Brief",
                    "final_markdown": "Revised draft using Pydantic [S1].",
                    "follow_ups": ["Q1?", "Q2?", "Q3?"],
                }
            ),
        }
    )

    result = agents.run_agent_team(
        "Explain validation",
        _sample_docs,
        llm_fn,
        config=agents.OrchestrationConfig(max_revisions=1),
    )

    assert result.revisions_used == 1
    assert result.review.verdict == "PASS"
    assert [s.agent for s in result.steps] == [
        "manager",
        "researcher",
        "analyst",
        "reviewer",
        "analyst",
        "reviewer",
        "formatter",
    ]
    assert len(calls) == 6  # manager + analyst + reviewer + analyst + reviewer + formatter


def test_agent_team_empty_evidence_short_circuits_cleanly():
    llm_fn, calls = _make_mock_llm(
        {"manager": json.dumps({"intent": "qa", "sub_queries": ["missing topic"]})}
    )

    result = agents.run_agent_team(
        "What about quantum teleportation?",
        lambda q, k, mmr, flt: [],
        llm_fn,
    )

    assert result.evidence == []
    assert result.confidence["level"] == "none"
    assert result.title == "Insufficient Evidence"
    assert [c["role"] for c in calls] == ["manager"]  # analyst/reviewer/formatter skipped


def test_reviewer_catches_hallucinated_citation_id_mechanically():
    llm_fn, _ = _make_mock_llm(
        {
            "manager": json.dumps({"intent": "qa", "sub_queries": ["validation"]}),
            "analyst": json.dumps(
                {
                    "summary": "Bad citation",
                    "draft_markdown": "FastAPI uses Pydantic [S1] and magic [S99].",
                    "claims": [],
                    "gaps": [],
                }
            ),
            "reviewer": json.dumps(
                {
                    "verdict": "PASS",  # Even if LLM says PASS, mechanical check forces REVISE
                    "grounding_score": 0.99,
                    "issues": [],
                    "revision_instructions": "",
                }
            ),
            "formatter": json.dumps(
                {
                    "title": "Check",
                    "final_markdown": "FastAPI uses Pydantic [S1] and magic [S99].",
                    "follow_ups": ["Q1?"],
                }
            ),
        }
    )

    result = agents.run_agent_team(
        "Explain",
        _sample_docs,
        llm_fn,
        config=agents.OrchestrationConfig(max_revisions=0),
    )

    assert result.review.verdict == "REVISE"
    assert "S99" in result.review.invalid_citations
    assert result.review.grounding_score <= 0.6
    assert any("S99" in i for i in result.review.issues)


def test_malformed_json_from_manager_and_formatter_degrades_gracefully():
    llm_fn, _ = _make_mock_llm(
        {
            "manager": "Sorry, I cannot output JSON right now.",
            "analyst": "Plain prose analysis citing [S1].",
            "reviewer": "not json",
            "formatter": "also not json",
        }
    )

    result = agents.run_agent_team("Explain", _sample_docs, llm_fn)

    assert result.steps[0].status == "warn"
    assert "Plain prose analysis citing [S1]." in result.final_markdown
    assert len(result.follow_ups) == 3  # default fallback follow-ups


def test_on_event_callback_order_matches_pipeline_stages():
    events = []
    llm_fn, _ = _make_mock_llm(
        {
            "manager": json.dumps({"intent": "summarize", "sub_queries": ["overview"]}),
            "analyst": json.dumps({"draft_markdown": "Summary [S1].", "claims": [], "gaps": []}),
            "reviewer": json.dumps({"verdict": "PASS", "grounding_score": 0.9, "issues": []}),
            "formatter": json.dumps({"title": "Sum", "final_markdown": "Summary [S1].", "follow_ups": ["More?"]}),
        }
    )

    agents.run_agent_team(
        "Summarize",
        _sample_docs,
        llm_fn,
        on_event=lambda et, payload: events.append(et),
    )

    assert events[0] == "step_start"
    assert "handoff" in events
    assert events[-1] == "step_done"
    assert events.count("step_start") == 5
    assert events.count("step_done") == 5


def test_export_brief_markdown_contains_scorecard_and_evidence_appendix():
    llm_fn, _ = _make_mock_llm(
        {
            "manager": json.dumps({"intent": "qa", "sub_queries": ["validation"]}),
            "analyst": json.dumps({"draft_markdown": "Uses Pydantic [S1].", "claims": [], "gaps": []}),
            "reviewer": json.dumps({"verdict": "PASS", "grounding_score": 0.92, "issues": []}),
            "formatter": json.dumps(
                {
                    "title": "Validation Brief",
                    "final_markdown": "Uses Pydantic [S1].",
                    "follow_ups": ["How are errors formatted?"],
                }
            ),
        }
    )
    result = agents.run_agent_team("How does validation work?", _sample_docs, llm_fn)
    brief = agents.export_brief_markdown(result)

    assert "# Validation Brief" in brief
    assert "## Grounding & Verification Scorecard" in brief
    assert "**92%**" in brief
    assert "## Evidence Appendix" in brief
    assert "[S1] fastapi.pdf · Page 1 · Validation" in brief
    assert "How are errors formatted?" in brief
