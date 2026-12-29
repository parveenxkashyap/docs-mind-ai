"""Pure-Python, stdlib-only 5-agent RAG orchestration engine for DocMind Studio."""

from dataclasses import dataclass, field
import json
import re
import time
from typing import Any, Callable

import rag_utils


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)

AGENT_COLORS: dict[str, str] = {
    "manager": "#22D3EE",     # Cyan (Router)
    "researcher": "#38BDF8",  # Sky (Retriever)
    "analyst": "#818CF8",     # Indigo
    "reviewer": "#34D399",    # Emerald (Verifier)
    "formatter": "#A78BFA",   # Violet (Synthesizer)
}

AGENT_LABELS: dict[str, str] = {
    "manager": "Router / Manager",
    "researcher": "Researcher",
    "analyst": "Analyst",
    "reviewer": "Verifier / Critic",
    "formatter": "Synthesizer",
}


@dataclass(frozen=True)
class OrchestrationConfig:
    """Bounds and retrieval knobs for a single Multi-Agent Studio run."""

    max_sub_queries: int = 4
    k_per_query: int = 4
    max_evidence_items: int = 10
    max_revisions: int = 1
    min_score: float = 0.30
    use_mmr: bool = True
    doc_filter: tuple[str, ...] = ()


@dataclass
class EvidenceItem:
    """Single retrieved passage registered in the Evidence Pack as [S1]..[Sn]."""

    source_id: str
    chunk_id: str
    doc_name: str
    page: int | None
    section: str | None
    score: float
    text: str
    matched_query: str

    def display_label(self) -> str:
        parts = [self.doc_name]
        if isinstance(self.page, int):
            parts.append(f"Page {self.page}")
        if self.section:
            parts.append(self.section)
        return " · ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "chunk_id": self.chunk_id,
            "doc_name": self.doc_name,
            "page": self.page,
            "section": self.section,
            "score": round(self.score, 4),
            "text": self.text,
            "matched_query": self.matched_query,
            "label": self.display_label(),
        }


@dataclass
class Handoff:
    """Explicit structured transfer between two agents."""

    from_agent: str
    to_agent: str
    summary: str
    payload_preview: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentStep:
    """Structured execution record for one stage of the orchestration pipeline."""

    agent: str
    label: str
    status: str  # "ok" | "revised" | "warn" | "error"
    duration_ms: int
    summary: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReviewVerdict:
    """Deterministic + LLM grounding audit result emitted by the Verifier/Critic."""

    verdict: str  # "PASS" | "REVISE"
    grounding_score: float
    valid_citations: list[str]
    invalid_citations: list[str]
    issues: list[str]
    revision_instructions: str


@dataclass
class OrchestrationResult:
    """Complete output of a Multi-Agent Studio run."""

    question: str
    title: str
    final_markdown: str
    evidence: list[EvidenceItem]
    confidence: dict[str, Any]
    review: ReviewVerdict
    steps: list[AgentStep]
    handoffs: list[Handoff]
    follow_ups: list[str]
    revisions_used: int
    total_duration_ms: int
    intent: str = "qa"


def extract_json_block(text: str) -> dict[str, Any] | None:
    """Parse a JSON object from raw LLM output, fenced code blocks, or mixed text."""
    raw = (text or "").strip()
    if not raw:
        return None

    candidates = [raw]
    for match in _JSON_FENCE_RE.finditer(raw):
        candidates.append(match.group(1).strip())

    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        candidates.append(raw[start : end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, TypeError):
            continue
    return None


def audit_inline_citations(
    text: str, valid_source_ids: set[str] | list[str]
) -> tuple[list[str], list[str]]:
    """Deterministically verify every [Sx] tag in text against valid evidence IDs."""
    valid_set = set(valid_source_ids)
    cited = rag_utils.extract_cited_ids(text)
    valid_used = [sid for sid in cited if sid in valid_set]
    invalid_used = [sid for sid in cited if sid not in valid_set]
    return valid_used, invalid_used


def _format_evidence_for_prompt(evidence: list[EvidenceItem]) -> str:
    return rag_utils.format_numbered_context([item.to_dict() for item in evidence])


def _emit(
    on_event: Callable[[str, dict[str, Any]], None] | None,
    event_type: str,
    payload: dict[str, Any],
) -> None:
    if on_event is not None:
        on_event(event_type, payload)


def _elapsed_ms(start: float) -> int:
    return max(0, int(round((time.perf_counter() - start) * 1000)))


def _build_manager_prompt(question: str, max_sub_queries: int) -> tuple[str, str]:
    system_prompt = (
        "You are the Router/Manager agent in a grounded document analysis system. "
        "Return ONLY valid JSON with keys: "
        '{"intent": "qa|compare|summarize|audit", '
        '"sub_queries": ["..."], '
        '"use_mmr": true, '
        '"k_per_query": 4, '
        '"criteria": ["..."]}. '
        f"Provide between 1 and {max_sub_queries} focused search sub-queries."
    )
    user_prompt = f"User question:\n{question}\n\nPlan the retrieval strategy."
    return system_prompt, user_prompt


def _build_analyst_prompt(
    question: str,
    evidence_text: str,
    criteria: list[str],
    revision_instructions: str = "",
) -> tuple[str, str]:
    system_prompt = (
        "You are the Analyst agent. Answer strictly from the provided Evidence Pack. "
        "Attach inline source tags like [S1], [S2] immediately after supported claims. "
        "Never invent source IDs outside the Evidence Pack. "
        "Highlight agreements, contradictions, and explicit gaps. "
        "Return ONLY valid JSON with keys: "
        '{"summary": "...", "draft_markdown": "...", '
        '"claims": [{"claim": "...", "source_ids": ["S1"]}], '
        '"gaps": ["..."]}.'
    )
    criteria_block = "\n".join(f"- {c}" for c in criteria) if criteria else "- Answer accurately with citations."
    rev_block = (
        f"\n\nReviewer Revision Instructions (MUST address):\n{revision_instructions}"
        if revision_instructions
        else ""
    )
    user_prompt = (
        f"Question:\n{question}\n\n"
        f"Acceptance Criteria:\n{criteria_block}\n\n"
        f"Evidence Pack:\n{evidence_text}"
        f"{rev_block}"
    )
    return system_prompt, user_prompt


def _build_reviewer_prompt(
    question: str,
    evidence_text: str,
    draft_markdown: str,
    invalid_citations: list[str],
    criteria: list[str],
) -> tuple[str, str]:
    system_prompt = (
        "You are the Verifier/Critic agent. Audit the Analyst draft against the raw Evidence Pack. "
        "Check for unsupported claims, overstatements, missed contradictions, invalid citations, "
        "and unanswered criteria. Return ONLY valid JSON with keys: "
        '{"verdict": "PASS|REVISE", "grounding_score": 0.0, '
        '"issues": ["..."], "revision_instructions": "..."}.'
    )
    invalid_note = (
        f"\nMechanical citation check flagged INVALID tags: {', '.join(invalid_citations)}"
        if invalid_citations
        else "\nMechanical citation check: all [Sx] tags exist in Evidence Pack."
    )
    criteria_block = "\n".join(f"- {c}" for c in criteria) if criteria else "- Grounded answer with valid citations."
    user_prompt = (
        f"Question:\n{question}\n\n"
        f"Criteria:\n{criteria_block}\n"
        f"{invalid_note}\n\n"
        f"Evidence Pack:\n{evidence_text}\n\n"
        f"Analyst Draft:\n{draft_markdown}"
    )
    return system_prompt, user_prompt


def _build_formatter_prompt(
    question: str,
    intent: str,
    draft_markdown: str,
    grounding_score: float,
    issues: list[str],
) -> tuple[str, str]:
    system_prompt = (
        "You are the Synthesizer/Formatter agent. Polish the verified analysis into a clear, "
        "scannable final answer matching the intent. Preserve ALL [S1], [S2] tags verbatim. "
        "Include a brief caveat if grounding_score < 0.75. "
        "Generate 3 concise, document-grounded follow-up questions. "
        "Return ONLY valid JSON with keys: "
        '{"title": "...", "final_markdown": "...", "follow_ups": ["...", "...", "..."]}.'
    )
    issues_block = "\n".join(f"- {i}" for i in issues) if issues else "None."
    user_prompt = (
        f"Intent: {intent}\n"
        f"Grounding Score: {grounding_score:.2f}\n"
        f"Reviewer Notes:\n{issues_block}\n\n"
        f"Original Question:\n{question}\n\n"
        f"Verified Draft:\n{draft_markdown}"
    )
    return system_prompt, user_prompt


def _collect_evidence(
    sub_queries: list[str],
    retrieve_fn: Callable[[str, int, bool, tuple[str, ...]], list[dict[str, Any]]],
    cfg: OrchestrationConfig,
    use_mmr: bool,
    k_per_query: int,
) -> tuple[list[EvidenceItem], dict[str, Any], list[str]]:
    """Run multi-query retrieval, deduplicate by chunk_id/text, rank, and assign [S1]..[Sn]."""
    by_key: dict[str, dict[str, Any]] = {}
    queries_run: list[str] = []

    for query in sub_queries:
        q = (query or "").strip()
        if not q:
            continue
        queries_run.append(q)
        raw_docs = retrieve_fn(q, k_per_query, use_mmr, cfg.doc_filter) or []
        for idx, raw in enumerate(raw_docs):
            text = str(raw.get("text") or "").strip()
            if not text:
                continue
            chunk_id = str(raw.get("chunk_id") or f"hash-{rag_utils.short_hash(text)}")
            score = float(raw.get("score", 0.5))
            if score < cfg.min_score:
                continue
            existing = by_key.get(chunk_id)
            if existing is None or score > existing["score"]:
                by_key[chunk_id] = {
                    "chunk_id": chunk_id,
                    "doc_name": str(raw.get("doc_name") or "Document"),
                    "page": raw.get("page") if isinstance(raw.get("page"), int) else None,
                    "section": raw.get("section"),
                    "score": score,
                    "text": text,
                    "matched_query": q,
                    "order": idx,
                }

    ranked = sorted(by_key.values(), key=lambda x: (-x["score"], x["order"]))[: cfg.max_evidence_items]
    items = [
        EvidenceItem(
            source_id=f"S{i}",
            chunk_id=row["chunk_id"],
            doc_name=row["doc_name"],
            page=row["page"],
            section=row["section"],
            score=row["score"],
            text=row["text"],
            matched_query=row["matched_query"],
        )
        for i, row in enumerate(ranked, start=1)
    ]
    confidence = rag_utils.assess_retrieval_confidence(
        [item.score for item in items], min_score=cfg.min_score
    )
    return items, confidence, queries_run


def run_agent_team(
    question: str,
    retrieve_fn: Callable[[str, int, bool, tuple[str, ...]], list[dict[str, Any]]],
    llm_fn: Callable[[str, str, float, str], str],
    *,
    config: OrchestrationConfig | None = None,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
) -> OrchestrationResult:
    """Execute the synchronous 5-agent RAG orchestration pipeline.

    llm_fn signature: (system_prompt, user_prompt, temperature, role_name) -> str
    retrieve_fn signature: (query, k, use_mmr, doc_filter) -> list[dict]
    """
    cfg = config or OrchestrationConfig()
    cleaned_question = (question or "").strip()
    run_start = time.perf_counter()

    steps: list[AgentStep] = []
    handoffs: list[Handoff] = []

    # ── 1. Router / Manager ──────────────────────────────────────────────
    t0 = time.perf_counter()
    _emit(on_event, "step_start", {"agent": "manager", "label": AGENT_LABELS["manager"], "meta": "Planning sub-queries..."})
    intent = "qa"
    sub_queries = [cleaned_question]
    use_mmr = cfg.use_mmr
    k_per_query = cfg.k_per_query
    criteria = ["Answer directly using only retrieved evidence.", "Cite supporting sources inline with [Sx]."]
    manager_status = "ok"

    try:
        sys_p, usr_p = _build_manager_prompt(cleaned_question, cfg.max_sub_queries)
        raw_mgr = llm_fn(sys_p, usr_p, 0.1, "manager")
        parsed_mgr = extract_json_block(raw_mgr)
        if parsed_mgr:
            intent_val = str(parsed_mgr.get("intent") or "qa").lower()
            if intent_val in {"qa", "compare", "summarize", "audit"}:
                intent = intent_val
            raw_qs = parsed_mgr.get("sub_queries")
            if isinstance(raw_qs, list):
                cleaned_qs = [str(q).strip() for q in raw_qs if str(q).strip()]
                if cleaned_qs:
                    sub_queries = cleaned_qs[: cfg.max_sub_queries]
            if isinstance(parsed_mgr.get("use_mmr"), bool):
                use_mmr = parsed_mgr["use_mmr"]
            raw_k = parsed_mgr.get("k_per_query")
            if isinstance(raw_k, int) and 1 <= raw_k <= 10:
                k_per_query = raw_k
            raw_crit = parsed_mgr.get("criteria")
            if isinstance(raw_crit, list):
                cleaned_crit = [str(c).strip() for c in raw_crit if str(c).strip()]
                if cleaned_crit:
                    criteria = cleaned_crit[:4]
        else:
            manager_status = "warn"
    except Exception:
        manager_status = "warn"

    mgr_step = AgentStep(
        agent="manager",
        label=AGENT_LABELS["manager"],
        status=manager_status,
        duration_ms=_elapsed_ms(t0),
        summary=f"Intent: {intent} · {len(sub_queries)} sub-quer{'y' if len(sub_queries) == 1 else 'ies'}",
        details={"intent": intent, "sub_queries": sub_queries, "criteria": criteria, "use_mmr": use_mmr},
    )
    steps.append(mgr_step)
    _emit(on_event, "step_done", {"step": mgr_step})

    mgr_handoff = Handoff(
        from_agent="manager",
        to_agent="researcher",
        summary=f"{len(sub_queries)} sub-quer{'y' if len(sub_queries) == 1 else 'ies'} · {'MMR' if use_mmr else 'Similarity'}",
        payload_preview={"sub_queries": sub_queries, "k_per_query": k_per_query},
    )
    handoffs.append(mgr_handoff)
    _emit(on_event, "handoff", {"handoff": mgr_handoff})

    # ── 2. Researcher / Retriever ────────────────────────────────────────
    t0 = time.perf_counter()
    _emit(on_event, "step_start", {"agent": "researcher", "label": AGENT_LABELS["researcher"], "meta": "Searching index..."})
    evidence, confidence, queries_run = _collect_evidence(
        sub_queries, retrieve_fn, cfg, use_mmr=use_mmr, k_per_query=k_per_query
    )
    # Single broader fallback query when confidence is low
    if confidence["level"] == "low" and len(sub_queries) > 1:
        broader, broader_conf, extra_qs = _collect_evidence(
            [cleaned_question], retrieve_fn, cfg, use_mmr=True, k_per_query=min(8, k_per_query + 2)
        )
        queries_run.extend(extra_qs)
        if broader_conf["top_score"] > confidence["top_score"]:
            evidence, confidence = broader, broader_conf

    res_status = "ok" if evidence else "warn"
    res_step = AgentStep(
        agent="researcher",
        label=AGENT_LABELS["researcher"],
        status=res_status,
        duration_ms=_elapsed_ms(t0),
        summary=f"Matched {len(evidence)} source(s) · confidence: {confidence['level']}",
        details={"queries_run": queries_run, "confidence": confidence, "source_ids": [e.source_id for e in evidence]},
    )
    steps.append(res_step)
    _emit(on_event, "step_done", {"step": res_step})

    # Short-circuit cleanly when no evidence meets the threshold
    if not evidence:
        refusal = (
            "I could not find sufficiently relevant passages in the indexed documents "
            "to answer this question. Try lowering the minimum relevance threshold, "
            "rephrasing your question, or uploading additional source documents."
        )
        review = ReviewVerdict(
            verdict="PASS",
            grounding_score=0.0,
            valid_citations=[],
            invalid_citations=[],
            issues=["No evidence passages met the minimum relevance threshold."],
            revision_instructions="",
        )
        total_ms = _elapsed_ms(run_start)
        return OrchestrationResult(
            question=cleaned_question,
            title="Insufficient Evidence",
            final_markdown=refusal,
            evidence=[],
            confidence=confidence,
            review=review,
            steps=steps,
            handoffs=handoffs,
            follow_ups=[
                "Which documents are currently indexed?",
                "Summarize the main topics available in these files.",
                "What terms appear most often in the uploaded documents?",
            ],
            revisions_used=0,
            total_duration_ms=total_ms,
            intent=intent,
        )

    res_handoff = Handoff(
        from_agent="researcher",
        to_agent="analyst",
        summary=f"Evidence Pack: {len(evidence)} chunks ({confidence['level']} confidence)",
        payload_preview={"source_ids": [e.source_id for e in evidence], "top_score": confidence["top_score"]},
    )
    handoffs.append(res_handoff)
    _emit(on_event, "handoff", {"handoff": res_handoff})

    evidence_text = _format_evidence_for_prompt(evidence)
    valid_ids = {item.source_id for item in evidence}

    # ── 3 & 4. Analyst ↔ Verifier/Critic bounded loop ────────────────────
    revisions_used = 0
    revision_instructions = ""
    draft_markdown = ""
    claims: list[dict[str, Any]] = []
    gaps: list[str] = []
    review = ReviewVerdict(
        verdict="PASS",
        grounding_score=0.75,
        valid_citations=[],
        invalid_citations=[],
        issues=[],
        revision_instructions="",
    )

    while True:
        # 3. Analyst
        t0 = time.perf_counter()
        meta_label = "Revising draft..." if revisions_used > 0 else "Synthesizing evidence..."
        _emit(on_event, "step_start", {"agent": "analyst", "label": AGENT_LABELS["analyst"], "meta": meta_label})
        analyst_status = "revised" if revisions_used > 0 else "ok"
        try:
            sys_p, usr_p = _build_analyst_prompt(
                cleaned_question, evidence_text, criteria, revision_instructions
            )
            raw_analyst = llm_fn(sys_p, usr_p, 0.2, "analyst")
            parsed_analyst = extract_json_block(raw_analyst)
            if parsed_analyst and parsed_analyst.get("draft_markdown"):
                draft_markdown = str(parsed_analyst["draft_markdown"]).strip()
                claims = parsed_analyst.get("claims") if isinstance(parsed_analyst.get("claims"), list) else []
                gaps = parsed_analyst.get("gaps") if isinstance(parsed_analyst.get("gaps"), list) else []
            else:
                draft_markdown = (raw_analyst or "").strip() or "No analysis returned."
                if not parsed_analyst:
                    analyst_status = "warn"
        except Exception as exc:
            draft_markdown = rag_utils.classify_error_message(exc)
            analyst_status = "error"

        valid_cited, invalid_cited = audit_inline_citations(draft_markdown, valid_ids)
        ana_step = AgentStep(
            agent="analyst",
            label=AGENT_LABELS["analyst"],
            status=analyst_status,
            duration_ms=_elapsed_ms(t0),
            summary=f"Drafted answer with {len(valid_cited)} valid citation(s)" + (f" ({len(invalid_cited)} invalid)" if invalid_cited else ""),
            details={"claims_count": len(claims), "gaps": gaps, "valid_citations": valid_cited, "invalid_citations": invalid_cited},
        )
        steps.append(ana_step)
        _emit(on_event, "step_done", {"step": ana_step})

        ana_handoff = Handoff(
            from_agent="analyst",
            to_agent="reviewer",
            summary=f"Draft + {len(valid_cited)} citation(s)" + (" (revised)" if revisions_used > 0 else ""),
            payload_preview={"claims_count": len(claims), "invalid_citations": invalid_cited},
        )
        handoffs.append(ana_handoff)
        _emit(on_event, "handoff", {"handoff": ana_handoff})

        # 4. Reviewer / Critic (deterministic check first, then LLM audit)
        t0 = time.perf_counter()
        _emit(on_event, "step_start", {"agent": "reviewer", "label": AGENT_LABELS["reviewer"], "meta": "Verifying grounding..."})
        rev_status = "ok"
        issues: list[str] = []
        verdict = "PASS"
        grounding_score = 0.85 if valid_cited else 0.55
        next_instructions = ""

        if invalid_cited:
            issues.append(f"Hallucinated/invalid citation tag(s): {', '.join(invalid_cited)}")
            verdict = "REVISE"
            grounding_score = max(0.0, grounding_score - 0.25 * len(invalid_cited))
            next_instructions = (
                f"Remove or replace invalid citation tags ({', '.join(invalid_cited)}) "
                f"using only valid IDs: {', '.join(sorted(valid_ids))}."
            )

        try:
            sys_p, usr_p = _build_reviewer_prompt(
                cleaned_question, evidence_text, draft_markdown, invalid_cited, criteria
            )
            raw_rev = llm_fn(sys_p, usr_p, 0.0, "reviewer")
            parsed_rev = extract_json_block(raw_rev)
            if parsed_rev:
                llm_verdict = str(parsed_rev.get("verdict") or "PASS").upper()
                if llm_verdict in {"PASS", "REVISE"}:
                    verdict = "REVISE" if (llm_verdict == "REVISE" or invalid_cited) else "PASS"
                raw_score = parsed_rev.get("grounding_score")
                if isinstance(raw_score, (int, float)):
                    llm_score = max(0.0, min(1.0, float(raw_score)))
                    if invalid_cited:
                        llm_score = min(llm_score, max(0.0, 0.6 - 0.1 * (len(invalid_cited) - 1)))
                    grounding_score = round(llm_score, 2)
                raw_issues = parsed_rev.get("issues")
                if isinstance(raw_issues, list):
                    for iss in raw_issues:
                        s = str(iss).strip()
                        if s and s not in issues:
                            issues.append(s)
                llm_instr = str(parsed_rev.get("revision_instructions") or "").strip()
                if llm_instr:
                    next_instructions = (
                        f"{next_instructions} {llm_instr}".strip() if next_instructions else llm_instr
                    )
            else:
                rev_status = "warn"
                issues.append("Automated reviewer returned unstructured output; mechanical citation check applied.")
        except Exception:
            rev_status = "warn"
            issues.append("Automated review unavailable; mechanical citation check applied.")

        review = ReviewVerdict(
            verdict=verdict,
            grounding_score=round(grounding_score, 2),
            valid_citations=valid_cited,
            invalid_citations=invalid_cited,
            issues=issues,
            revision_instructions=next_instructions,
        )

        if invalid_cited and rev_status == "ok":
            rev_status = "warn"

        rev_step = AgentStep(
            agent="reviewer",
            label=AGENT_LABELS["reviewer"],
            status=rev_status,
            duration_ms=_elapsed_ms(t0),
            summary=f"{review.verdict} · grounding {int(round(review.grounding_score * 100))}%" + (f" · {len(issues)} issue(s)" if issues else ""),
            details={"verdict": review.verdict, "grounding_score": review.grounding_score, "issues": issues},
        )
        steps.append(rev_step)
        _emit(on_event, "step_done", {"step": rev_step})

        if review.verdict == "REVISE" and revisions_used < cfg.max_revisions:
            revisions_used += 1
            revision_instructions = review.revision_instructions or "Fix unsupported claims and invalid citations."
            rev_loop_handoff = Handoff(
                from_agent="reviewer",
                to_agent="analyst",
                summary=f"REVISE ({len(issues)} issue(s)) — retry {revisions_used}/{cfg.max_revisions}",
                payload_preview={"revision_instructions": revision_instructions},
            )
            handoffs.append(rev_loop_handoff)
            _emit(on_event, "handoff", {"handoff": rev_loop_handoff})
            continue
        break

    rev_handoff = Handoff(
        from_agent="reviewer",
        to_agent="formatter",
        summary=f"{review.verdict} · grounding {int(round(review.grounding_score * 100))}%",
        payload_preview={"grounding_score": review.grounding_score, "issues_count": len(review.issues)},
    )
    handoffs.append(rev_handoff)
    _emit(on_event, "handoff", {"handoff": rev_handoff})

    # ── 5. Synthesizer / Formatter ───────────────────────────────────────
    t0 = time.perf_counter()
    _emit(on_event, "step_start", {"agent": "formatter", "label": AGENT_LABELS["formatter"], "meta": "Formatting brief..."})
    title = "Analysis Brief"
    final_markdown = draft_markdown
    follow_ups: list[str] = []
    fmt_status = "ok"

    try:
        sys_p, usr_p = _build_formatter_prompt(
            cleaned_question, intent, draft_markdown, review.grounding_score, review.issues
        )
        raw_fmt = llm_fn(sys_p, usr_p, 0.1, "formatter")
        parsed_fmt = extract_json_block(raw_fmt)
        if parsed_fmt and parsed_fmt.get("final_markdown"):
            title = str(parsed_fmt.get("title") or title).strip()
            final_markdown = str(parsed_fmt["final_markdown"]).strip()
            raw_fups = parsed_fmt.get("follow_ups")
            if isinstance(raw_fups, list):
                follow_ups = [str(f).strip()[:120] for f in raw_fups if str(f).strip()][:3]
        else:
            fmt_status = "warn"
            if raw_fmt and raw_fmt.strip() and not parsed_fmt:
                final_markdown = draft_markdown
    except Exception:
        fmt_status = "warn"
        final_markdown = draft_markdown

    if not follow_ups:
        follow_ups = [
            "Show the exact excerpts supporting the main claim.",
            "Are there any contradictions across the documents?",
            "List concrete action items or recommendations.",
        ]

    fmt_step = AgentStep(
        agent="formatter",
        label=AGENT_LABELS["formatter"],
        status=fmt_status,
        duration_ms=_elapsed_ms(t0),
        summary=f"Formatted '{title}' · {len(follow_ups)} follow-ups",
        details={"title": title, "follow_ups": follow_ups},
    )
    steps.append(fmt_step)
    _emit(on_event, "step_done", {"step": fmt_step})

    total_ms = _elapsed_ms(run_start)
    return OrchestrationResult(
        question=cleaned_question,
        title=title,
        final_markdown=final_markdown,
        evidence=evidence,
        confidence=confidence,
        review=review,
        steps=steps,
        handoffs=handoffs,
        follow_ups=follow_ups,
        revisions_used=revisions_used,
        total_duration_ms=total_ms,
        intent=intent,
    )


def export_brief_markdown(result: OrchestrationResult) -> str:
    """Export an OrchestrationResult as a polished standalone Research Brief in Markdown."""
    grounding_pct = int(round(result.review.grounding_score * 100))
    lines: list[str] = [
        f"# {result.title}",
        "",
        f"> **Question:** {result.question}",
        "",
        "## Grounding & Verification Scorecard",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Intent | `{result.intent}` |",
        f"| Verdict | `{result.review.verdict}` |",
        f"| Grounding Score | **{grounding_pct}%** |",
        f"| Retrieval Confidence | `{result.confidence.get('level', 'unknown')}` (top: {result.confidence.get('top_score', 0.0):.2f}) |",
        f"| Evidence Sources | {len(result.evidence)} |",
        f"| Revisions Used | {result.revisions_used} |",
        f"| Total Runtime | {result.total_duration_ms} ms |",
        "",
        "## Synthesis",
        "",
        result.final_markdown,
        "",
        "## Reviewer Audit",
        "",
    ]

    if result.review.issues:
        for iss in result.review.issues:
            lines.append(f"- {iss}")
    else:
        lines.append("- No grounding or citation issues flagged.")

    lines.extend(["", "## Agent Execution Trace", "", rag_utils.format_agent_trace_markdown(result.steps), ""])

    if result.handoffs:
        lines.append("### Handoffs")
        lines.append("")
        for h in result.handoffs:
            lines.append(f"- `{h.from_agent}` -> `{h.to_agent}`: {h.summary}")
        lines.append("")

    lines.extend(["## Evidence Appendix", ""])
    if result.evidence:
        for item in result.evidence:
            lines.append(f"### [{item.source_id}] {item.display_label()} (score: {item.score:.2f})")
            lines.append("")
            lines.append(item.text)
            lines.append("")
    else:
        lines.append("_No evidence passages retrieved._")
        lines.append("")

    if result.follow_ups:
        lines.append("## Suggested Follow-Up Questions")
        lines.append("")
        for q in result.follow_ups:
            lines.append(f"- {q}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def orchestration_result_from_dict(data: dict[str, Any]) -> OrchestrationResult:
    """Rehydrate a serialized replay dict into a real OrchestrationResult instance."""
    evidence = [
        EvidenceItem(
            source_id=str(e.get("source_id") or f"S{i}"),
            chunk_id=str(e.get("chunk_id") or f"chunk-{i}"),
            doc_name=str(e.get("doc_name") or "Document"),
            page=e.get("page") if isinstance(e.get("page"), int) else None,
            section=e.get("section"),
            score=float(e.get("score", 0.0)),
            text=str(e.get("text") or ""),
            matched_query=str(e.get("matched_query") or ""),
        )
        for i, e in enumerate(data.get("evidence") or [], start=1)
    ]
    rev_data = data.get("review") or {}
    review = ReviewVerdict(
        verdict=str(rev_data.get("verdict") or "PASS"),
        grounding_score=float(rev_data.get("grounding_score", 0.0)),
        valid_citations=list(rev_data.get("valid_citations") or []),
        invalid_citations=list(rev_data.get("invalid_citations") or []),
        issues=list(rev_data.get("issues") or []),
        revision_instructions=str(rev_data.get("revision_instructions") or ""),
    )
    steps = [
        AgentStep(
            agent=str(s.get("agent") or "manager"),
            label=str(s.get("label") or AGENT_LABELS.get(str(s.get("agent") or ""), "Agent")),
            status=str(s.get("status") or "ok"),
            duration_ms=int(s.get("duration_ms", 0)),
            summary=str(s.get("summary") or ""),
            details=dict(s.get("details") or {}),
        )
        for s in (data.get("steps") or [])
    ]
    handoffs = [
        Handoff(
            from_agent=str(h.get("from_agent") or ""),
            to_agent=str(h.get("to_agent") or ""),
            summary=str(h.get("summary") or ""),
            payload_preview=dict(h.get("payload_preview") or {}),
        )
        for h in (data.get("handoffs") or [])
    ]
    return OrchestrationResult(
        question=str(data.get("question") or ""),
        title=str(data.get("title") or "Analysis Brief"),
        final_markdown=str(data.get("final_markdown") or ""),
        evidence=evidence,
        confidence=dict(data.get("confidence") or {"level": "high", "top_score": 0.9, "mean_score": 0.85, "kept_count": len(evidence)}),
        review=review,
        steps=steps,
        handoffs=handoffs,
        follow_ups=list(data.get("follow_ups") or []),
        revisions_used=int(data.get("revisions_used", 0)),
        total_duration_ms=int(data.get("total_duration_ms", 0)),
        intent=str(data.get("intent") or "qa"),
    )
