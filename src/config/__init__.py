# -*- coding: utf-8 -*-
"""Configuration for the AST-Guided LLM Code Review framework."""

from __future__ import annotations
from dataclasses import dataclass
import os


@dataclass
class Config:
    """Global configuration."""

    # OpenAI
    openai_api_key: str = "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"
    openai_model: str = "gpt-4o-mini"

    # LLM settings
    temperature: float = 0.1
    max_tokens: int = 2048
    use_llm: bool = False

    # Review settings
    min_confidence_threshold: float = 0.5
    max_slice_depth: int = 3

    # Features
    enable_cot: bool = True
    enable_cross_file: bool = False
    enable_rag: bool = True
    enable_memory: bool = True

    # Calibration
    calibration_enabled: bool = True
    correlation_enabled: bool = True

    # Storage
    memory_dir: str = "data/memory"
    knowledge_base_path: str = "knowledge_base/builtin_bugs.json"

    def __post_init__(self):
        """
        Load API key from environment variable
        if not manually provided.
        """
        if not self.openai_api_key:
            self.openai_api_key = os.environ.get(
                "OPENAI_API_KEY",
                ""
            )


# Global config instance
config = Config()