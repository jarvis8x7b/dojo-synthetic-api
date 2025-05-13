from langfuse.client import ModelUsage
from langfuse.decorators import langfuse_context


def _get_llm_usage(completion):
    usage: ModelUsage = {
        "unit": "TOKENS",
        "input": completion.usage.prompt_tokens,
        "output": completion.usage.completion_tokens,
        "total_cost": None,
        "total": None,
        "input_cost": None,
        "output_cost": None,
    }
    return usage


def log_to_langfuse(kwargs: dict, response_model, raw_response):
    """
    updates langfuse observation for the given kwargs
    @dev kwargs.pop() will modify the original kwargs dict. If we need the original kwargs, make a copy.
    """
    kwargs["response_model"] = kwargs["response_model"].model_json_schema()
    langfuse_context.update_current_observation(
        input=kwargs.pop("messages"),
        model=kwargs.pop("model"),
        output=response_model.model_dump(),
        usage=_get_llm_usage(raw_response),
        metadata={
            **kwargs,
        },
    )
