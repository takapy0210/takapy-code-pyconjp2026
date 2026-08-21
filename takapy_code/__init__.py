"""takapy_code — フレームワークに頼らず、標準ライブラリと最小限の
LLM SDK だけで実装したコーディングエージェント。
"""

from .types import (
    FinishReason,
    GenerateParams,
    GenerateTextResult,
    JsonSchema,
    LanguageModel,
    LLMApiError,
    Message,
    Provider,
    Tool,
    ToolCall,
    ToolResult,
    Usage,
)
from .core.generate_text import generate_text
from .core.agent import Agent, AgentConfig
from .core.approval import request_approval

__all__ = [
    "FinishReason",
    "GenerateParams",
    "GenerateTextResult",
    "JsonSchema",
    "LanguageModel",
    "LLMApiError",
    "Message",
    "Provider",
    "Tool",
    "ToolCall",
    "ToolResult",
    "Usage",
    "generate_text",
    "Agent",
    "AgentConfig",
    "request_approval",
]
