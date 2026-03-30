def __getattr__(name):
    if name == "LLM":
        from .llm import LLM
        return LLM
    raise AttributeError(f"module 'lllm' has no attribute {name!r}")
