# -*- coding: utf-8 -*-
"""
Main Pipeline: Parse → Detect → Slice → Review → Aggregate

Orchestrates the AST-guided LLM code review process.
"""

from __future__ import annotations

import time
import logging

from .models import ReviewReport
from .analysis.parser import parse_source
from .analysis.detectors import run_all_detectors
from .slicing import compute_slice
from .agents import get_agent_for_category
from .aggregation import aggregate_verdicts
from .tools import ReviewTools
from .rag import KnowledgeBase
from .cot_verifier import verify_cot
from .memory import ReviewMemory
from .config import config

logger = logging.getLogger(__name__)

# =========================================================
# SINGLETONS
# =========================================================

_kb = None
_memory = None


def _get_kb():

    global _kb

    if _kb is None:
        _kb = KnowledgeBase(
            config.knowledge_base_path
        )

    return _kb


def _get_memory():

    global _memory

    if _memory is None:
        _memory = ReviewMemory(
            config.memory_dir
        )

    return _memory


# =========================================================
# MAIN REVIEW FUNCTION
# =========================================================

def review_source(
    source: str,
    filename: str = "<stdin>",
    llm_client=None
) -> ReviewReport:

    """
    Run the full AST-guided review pipeline.
    """

    start = time.time()

    total_llm_calls = 0

    # =====================================================
    # STAGE 1 — PARSE
    # =====================================================

    ctx = parse_source(
        source,
        filename
    )

    logger.info(
        f"Parsed {filename}: "
        f"{ctx.line_count} lines"
    )

    # =====================================================
    # LOAD KNOWLEDGE BASE + MEMORY
    # =====================================================

    kb = _get_kb()

    memory = (
        _get_memory()
        if config.enable_memory
        else None
    )

    # =====================================================
    # STAGE 2 — DETECT
    # =====================================================

    suspicions = run_all_detectors(ctx)

    logger.info(
        f"{len(suspicions)} suspicions detected"
    )

    if not suspicions:

        return ReviewReport(
            filename=filename,
            findings=[],
            total_suspicions=0,
            total_llm_calls=0,
            elapsed_seconds=time.time() - start,
            metadata={}
        )

    # =====================================================
    # FILTER KNOWN FALSE POSITIVES
    # =====================================================

    if memory:

        filtered = []

        for s in suspicions:

            try:

                if memory.is_known_fp(
                    s.category.value,
                    s.pattern,
                    s.code_snippet
                ):

                    logger.info(
                        f"Skipping known FP: "
                        f"{s.category.value}"
                    )

                    continue

            except Exception:
                pass

            filtered.append(s)

        suspicions = filtered

    # =====================================================
    # BUILD MAP
    # =====================================================

    suspicion_map = {
        s.id: s
        for s in suspicions
    }

    # =====================================================
    # STAGE 3 + 4
    # =====================================================

    tools = ReviewTools(ctx)

    verdicts = []

    for s in suspicions:

        # =================================================
        # CODE SLICE
        # =================================================

        code_slice = compute_slice(
            ctx,
            s,
            depth=1
        )

        # =================================================
        # RAG ENRICHMENT
        # =================================================

        if config.enable_rag:

            try:

                kb_entries = kb.query(
                    s.category.value,
                    s.pattern
                )

                if kb_entries:

                    s.context_hint += (
                        "\nRelevant patterns: "
                        f"{kb_entries[0].get('title', '')}"
                    )

            except Exception:
                pass

        # =================================================
        # AGENT REVIEW
        # =================================================

        agent = get_agent_for_category(
            s.category
        )

        verdict = agent.review(
            s,
            code_slice,
            tools,
            llm_client
        )

        # =================================================
        # REAL OPENAI ANALYSIS
        # =================================================

                # =================================================
        # REAL OPENAI ANALYSIS
        # =================================================

        if llm_client is not None:

            try:

                # Count attempt
                total_llm_calls += 1

                prompt = f"""
You are an expert Python static analyzer.

Analyze this detected issue carefully.

BUG CATEGORY:
{s.category.value}

FILE:
{filename}

LINE:
{s.location.line}

PATTERN:
{s.pattern}

CONTEXT:
{s.context_hint}

CODE SLICE:
{code_slice}

Provide:
1. Whether this is a real bug
2. Why it is dangerous
3. Suggested fix
4. Security impact
5. Confidence level
"""

                response = (
                    llm_client
                    .chat
                    .completions
                    .create(

                        model=config.openai_model,

                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "You are an expert "
                                    "software security "
                                    "researcher and "
                                    "static analysis expert."
                                )
                            },
                            {
                                "role": "user",
                                "content": prompt
                            }
                        ],

                        temperature=0.1,
                        max_tokens=500
                    )
                )

                llm_text = (
                    response
                    .choices[0]
                    .message
                    .content
                )

                # Safely update reasoning
                try:
                    verdict.reasoning = llm_text
                except Exception:
                    pass

                logger.info(
                    f"LLM analysis complete "
                    f"for line {s.location.line}"
                )

            except Exception as e:

                error_msg = (
                    f"LLM analysis failed: {e}"
                )

                try:
                    verdict.reasoning = error_msg
                except Exception:
                    pass

                logger.error(error_msg)

            try:

                prompt = f"""
You are an expert Python static analyzer.

Analyze this detected issue carefully.

BUG CATEGORY:
{s.category.value}

FILE:
{filename}

LOCATION:
Line {s.location.line}

PATTERN:
{s.pattern}

CONTEXT:
{s.context_hint}

CODE SLICE:
{code_slice}

Provide:
1. Whether this is a real bug
2. Why it is dangerous
3. Suggested fix
4. Security impact
5. Confidence
"""

                response = (
                    llm_client
                    .chat
                    .completions
                    .create(
                        model=config.openai_model,

                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "You are an expert "
                                    "software security "
                                    "researcher and "
                                    "static analysis expert."
                                )
                            },
                            {
                                "role": "user",
                                "content": prompt
                            }
                        ],

                        temperature=0.1,
                        max_tokens=500
                    )
                )

                llm_text = (
                    response
                    .choices[0]
                    .message
                    .content
                )

                verdict.reasoning = llm_text

                total_llm_calls += 1

            except Exception as e:

                verdict.reasoning = (
                    f"LLM analysis failed: {e}"
                )

                logger.error(
                    f"LLM failure: {e}"
                )

        # =================================================
        # CHAIN OF THOUGHT VERIFICATION
        # =================================================

        if config.enable_cot:

            try:
                verdict = verify_cot(verdict)

            except Exception:
                pass

        verdicts.append(verdict)

    # =====================================================
    # STAGE 5 — AGGREGATION
    # =====================================================

    findings = aggregate_verdicts(
        verdicts,
        suspicion_map
    )

    elapsed = time.time() - start

    # =====================================================
    # FINAL REPORT
    # =====================================================

    return ReviewReport(
        filename=filename,
        findings=findings,
        total_suspicions=len(suspicions),
        total_llm_calls=total_llm_calls,
        elapsed_seconds=elapsed,
        metadata={
            "llm_enabled": (
                llm_client is not None
            ),
            "rag_enabled": config.enable_rag,
            "memory_enabled": config.enable_memory,
            "cot_enabled": config.enable_cot
        }
    )