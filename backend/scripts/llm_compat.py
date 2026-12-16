"""
Compatibility shim for strict OpenAI-compatible APIs (e.g. Mistral).

camel keeps assistant turns with neither content nor tool_calls in the agent
history. OpenAI tolerates them; Mistral rejects the whole request with
HTTP 400 ("Assistant message must have either content or tool_calls").
We drop those empty turns before every request.
"""

from camel.models.openai_model import OpenAIModel

_PATCHED = False


def _is_empty(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, list):
        return len(value) == 0
    return False


def sanitize_messages(messages):
    cleaned = []
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            if _is_empty(msg.get("tool_calls")):
                if _is_empty(msg.get("content")):
                    continue
                if "tool_calls" in msg:
                    msg = {k: v for k, v in msg.items() if k != "tool_calls"}
        cleaned.append(msg)
    return cleaned


def apply():
    """Patch camel's OpenAIModel once per process."""
    global _PATCHED
    if _PATCHED:
        return
    original_run = OpenAIModel._run
    original_arun = OpenAIModel._arun

    def _run(self, messages, *args, **kwargs):
        return original_run(self, sanitize_messages(messages), *args, **kwargs)

    async def _arun(self, messages, *args, **kwargs):
        return await original_arun(self, sanitize_messages(messages), *args, **kwargs)

    OpenAIModel._run = _run
    OpenAIModel._arun = _arun
    _PATCHED = True
