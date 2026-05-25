# -*- coding: utf-8 -*-
"""
Stage 4: Specialized Review Agents

Multi-agent system: each agent has domain-specific expertise.
- Simulation mode: deterministic evidence-based reasoning (free)
- LLM mode: GPT-4 powered analysis with tool calling

6 Specialist Agents + MetaReviewAgent for cross-validation.
"""

from __future__ import annotations
import json
import logging
from abc import ABC, abstractmethod
from typing import Optional

from ..models import (
    Suspicion, CodeSlice, AgentVerdict, BugCategory,
    Verdict, Severity,
)
from ..tools import ReviewTools
from ..config import config

logger = logging.getLogger(__name__)


class BaseReviewAgent(ABC):
    name: str = "base"
    category: BugCategory

    @property
    @abstractmethod
    def system_prompt(self) -> str:
        ...

    def review(self, suspicion, code_slice, tools, llm_client=None):
        if llm_client and config.use_llm:
            return self._llm_review(suspicion, code_slice, tools, llm_client)
        return self._simulate_verdict(suspicion, code_slice, tools)

    def _llm_review(self, suspicion, code_slice, tools, llm_client):
        prompt = self._build_prompt(suspicion, code_slice)
        evidence = []
        var_info = tools.get_variable_definitions(suspicion.variable)
        evidence.append(f"Variable info: {var_info}")
        if suspicion.category == BugCategory.NONE_DEREF:
            guard_info = tools.check_none_guard(suspicion.variable, suspicion.location.line)
            evidence.append(f"Guard check: {guard_info}")
        cf_info = tools.get_control_flow_path(suspicion.location.line)
        evidence.append(f"Control flow: {cf_info}")

        full_prompt = (
            f"{prompt}\n\nEvidence gathered:\n" +
            "\n".join(f"- {e}" for e in evidence) +
            '\n\nRespond with JSON: {"verdict": "likely_bug"|"false_positive"|"uncertain", '
            '"confidence": 0.0-1.0, "reasoning": "...", "suggested_fix": "..."}'
        )

        try:
            response = llm_client.chat.completions.create(
                model=config.model_name,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": full_prompt},
                ],
            )
            content = response.choices[0].message.content
            return self._parse_llm_response(content, suspicion, code_slice, tools)
        except Exception as e:
            logger.warning(f"LLM review failed: {e}, falling back to simulation")
            return self._simulate_verdict(suspicion, code_slice, tools)

    def _build_prompt(self, suspicion, code_slice):
        numbered = "\n".join(f"{ln}: {code}" for ln, code in sorted(code_slice.lines.items()))
        return (
            f"Analyze this potential {suspicion.category.value} bug:\n\n"
            f"```python\n{numbered}\n```\n\n"
            f"Suspicion: {suspicion.description}\n"
            f"Line: {suspicion.location.line}\n"
            f"Detector confidence: {suspicion.detector_confidence:.0%}\n"
            f"Pattern: {suspicion.pattern}\n"
        )

    def _parse_llm_response(self, content, suspicion, code_slice, tools):
        try:
            clean = content.strip()
            if clean.startswith("```"):
                clean = clean.split("\n", 1)[1]
                if clean.endswith("```"):
                    clean = clean[:-3]
            data = json.loads(clean)
            verdict_map = {"likely_bug": Verdict.LIKELY_BUG, "false_positive": Verdict.FALSE_POSITIVE, "uncertain": Verdict.UNCERTAIN}
            verdict = verdict_map.get(data.get("verdict", "uncertain"), Verdict.UNCERTAIN)
            confidence = float(data.get("confidence", 0.5))
            return AgentVerdict(
                suspicion_id=suspicion.id, agent_name=self.name,
                category=suspicion.category, verdict=verdict,
                raw_confidence=confidence,
                severity=Severity.HIGH if confidence > 0.8 else Severity.MEDIUM,
                reasoning=data.get("reasoning", ""),
                suggested_fix=data.get("suggested_fix", ""),
                evidence=[], slice_depth_used=code_slice.depth,
                tool_calls_made=tools.call_count,
            )
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"Failed to parse LLM response: {e}")
            return self._simulate_verdict(suspicion, code_slice, tools)

    def _simulate_verdict(self, suspicion, code_slice, tools):
        evidence = []
        confidence = suspicion.detector_confidence
        verdict = Verdict.UNCERTAIN
        code = code_slice.raw_code.lower() if code_slice.raw_code else ""

        if suspicion.category == BugCategory.NONE_DEREF:
            var_info = tools.get_variable_definitions(suspicion.variable)
            if "could_be_none=True" in var_info:
                evidence.append("variable_can_be_none")
                confidence = max(confidence, 0.7)
            guard_info = tools.check_none_guard(suspicion.variable, suspicion.location.line)
            if "NO None guard" in guard_info:
                evidence.append("no_none_guard_found")
                confidence = min(confidence + 0.15, 0.95)
            else:
                evidence.append("none_guard_present")
                confidence = 0.2
                verdict = Verdict.FALSE_POSITIVE

        elif suspicion.category == BugCategory.DIV_BY_ZERO:
            if "max(" in code and ", 1)" in code:
                evidence.append("max_guard_present")
                confidence = 0.15
                verdict = Verdict.FALSE_POSITIVE
            else:
                # Check for actual guard lines (not comprehension filters)
                has_guard = False
                for ln in range(max(0, suspicion.location.line - 6), suspicion.location.line):
                    if ln < len(tools.ctx.source_lines):
                        src = tools.ctx.source_lines[ln].strip()
                        if (src.startswith("if ") or src.startswith("elif ")):
                            if (" > 0" in src or " != 0" in src or " == 0" in src):
                                has_guard = True
                                break
                        if "except" in src and "ZeroDivisionError" in src:
                            has_guard = True
                            break
                if has_guard:
                    evidence.append("zero_guard_present")
                    confidence = 0.2
                    verdict = Verdict.FALSE_POSITIVE
                else:
                    var_info = tools.get_variable_definitions(suspicion.variable)
                    if "len(" in var_info or "count(" in var_info:
                        evidence.append("divisor_from_len_could_be_zero")
                        confidence = max(confidence, 0.75)

        elif suspicion.category == BugCategory.INDEX_OOB:
            has_guard = False
            for ln in range(max(0, suspicion.location.line - 6), suspicion.location.line):
                if ln < len(tools.ctx.source_lines):
                    src = tools.ctx.source_lines[ln].strip()
                    if "if " in src and ("len(" in src or suspicion.variable in src):
                        has_guard = True
                        evidence.append("bounds_guard_present")
                        break
            if has_guard:
                confidence = 0.2
                verdict = Verdict.FALSE_POSITIVE
            else:
                pattern = suspicion.pattern
                if pattern in ("split_unpack", "hardcoded_index", "sorted_index"):
                    confidence = max(confidence, 0.75)
                    evidence.append(f"risky_pattern:{pattern}")
                elif pattern in ("negative_index_empty", "index_on_possibly_empty"):
                    confidence = max(confidence, 0.65)
                    evidence.append(f"pattern:{pattern}")
                else:
                    confidence = max(confidence, 0.6)
                    evidence.append("index_without_bounds_check")

        elif suspicion.category == BugCategory.DATA_LEAKAGE:
            if suspicion.pattern in ("fit_before_split", "target_leakage"):
                evidence.append(f"pattern:{suspicion.pattern}")
                confidence = max(confidence, 0.85)
            elif suspicion.pattern == "stat_before_split":
                evidence.append("stat_before_split")
                confidence = max(confidence, 0.75)
            elif suspicion.pattern == "fit_no_split_visible":
                evidence.append("fit_without_visible_split")
                confidence = max(confidence, 0.6)

        elif suspicion.category == BugCategory.RESOURCE_LEAK:
            if suspicion.pattern == "anonymous_resource":
                evidence.append("anonymous_file_handle")
                confidence = max(confidence, 0.8)
            elif suspicion.pattern == "no_context_manager":
                evidence.append("no_context_manager")
                confidence = max(confidence, 0.7)

        elif suspicion.category == BugCategory.SHAPE_MISMATCH:
            evidence.append("shape_operation_flagged")
            confidence = max(confidence, 0.5)

        if verdict != Verdict.FALSE_POSITIVE:
            if confidence >= 0.55:
                verdict = Verdict.LIKELY_BUG
            else:
                verdict = Verdict.UNCERTAIN

        return AgentVerdict(
            suspicion_id=suspicion.id, agent_name=self.name,
            category=suspicion.category, verdict=verdict,
            raw_confidence=confidence,
            severity=(Severity.HIGH if confidence > 0.8
                      else Severity.MEDIUM if confidence > 0.6
                      else Severity.LOW),
            reasoning=f"[Simulation] Evidence: {evidence}. Confidence: {confidence:.0%}",
            suggested_fix="", evidence=evidence,
            slice_depth_used=code_slice.depth,
            tool_calls_made=tools.call_count,
        )


class NullSafetyAgent(BaseReviewAgent):
    name = "NullSafetyAgent"
    category = BugCategory.NONE_DEREF
    @property
    def system_prompt(self):
        return "You are an expert Python code reviewer specializing in None-safety. Respond with JSON: {\"verdict\": \"likely_bug\"|\"false_positive\"|\"uncertain\", \"confidence\": 0.0-1.0, \"reasoning\": \"...\", \"suggested_fix\": \"...\"}"


class DivisionSafetyAgent(BaseReviewAgent):
    name = "DivisionSafetyAgent"
    category = BugCategory.DIV_BY_ZERO
    @property
    def system_prompt(self):
        return "You are an expert Python code reviewer specializing in division safety. Respond with JSON: {\"verdict\": \"likely_bug\"|\"false_positive\"|\"uncertain\", \"confidence\": 0.0-1.0, \"reasoning\": \"...\", \"suggested_fix\": \"...\"}"


class BoundsCheckAgent(BaseReviewAgent):
    name = "BoundsCheckAgent"
    category = BugCategory.INDEX_OOB
    @property
    def system_prompt(self):
        return "You are an expert Python code reviewer specializing in bounds checking. Respond with JSON: {\"verdict\": \"likely_bug\"|\"false_positive\"|\"uncertain\", \"confidence\": 0.0-1.0, \"reasoning\": \"...\", \"suggested_fix\": \"...\"}"


class DataLeakageAgent(BaseReviewAgent):
    name = "DataLeakageAgent"
    category = BugCategory.DATA_LEAKAGE
    @property
    def system_prompt(self):
        return "You are an ML expert specializing in data leakage detection. Respond with JSON: {\"verdict\": \"likely_bug\"|\"false_positive\"|\"uncertain\", \"confidence\": 0.0-1.0, \"reasoning\": \"...\", \"suggested_fix\": \"...\"}"


class ShapeMismatchAgent(BaseReviewAgent):
    name = "ShapeMismatchAgent"
    category = BugCategory.SHAPE_MISMATCH
    @property
    def system_prompt(self):
        return "You are a deep learning expert on tensor shapes. Respond with JSON: {\"verdict\": \"likely_bug\"|\"false_positive\"|\"uncertain\", \"confidence\": 0.0-1.0, \"reasoning\": \"...\", \"suggested_fix\": \"...\"}"


class ResourceLeakAgent(BaseReviewAgent):
    name = "ResourceLeakAgent"
    category = BugCategory.RESOURCE_LEAK
    @property
    def system_prompt(self):
        return "You are an expert on Python resource management. Respond with JSON: {\"verdict\": \"likely_bug\"|\"false_positive\"|\"uncertain\", \"confidence\": 0.0-1.0, \"reasoning\": \"...\", \"suggested_fix\": \"...\"}"


_AGENT_MAP = {
    BugCategory.NONE_DEREF: NullSafetyAgent(),
    BugCategory.DIV_BY_ZERO: DivisionSafetyAgent(),
    BugCategory.INDEX_OOB: BoundsCheckAgent(),
    BugCategory.DATA_LEAKAGE: DataLeakageAgent(),
    BugCategory.SHAPE_MISMATCH: ShapeMismatchAgent(),
    BugCategory.RESOURCE_LEAK: ResourceLeakAgent(),
}


def get_agent_for_category(category):
    return _AGENT_MAP.get(category, NullSafetyAgent())
