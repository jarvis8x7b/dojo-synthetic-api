"""
takes in a question and answer,
uses an LLM to judge how adaquately the answer implements the question as a floating point.

to-do:
- decide and implement multiple models for ground truth. Currently using only gemini 2.5 pro
- make ground truth generation concurrent?
"""

import random

from instructor import AsyncInstructor
from langfuse.decorators import observe
from loguru import logger

from commons.ground_truth.prompts import _build_ground_truth_prompt
from commons.ground_truth.types import GroundTruth
from commons.llm import call_llm
from commons.types import CodeAnswer
from commons.utils.logging import log_to_langfuse


class GroundTruthGenerator:
    def __init__(self, client: AsyncInstructor, models: list[str]):
        self.client: AsyncInstructor = client
        self.models = models

    @observe(as_type="generation", capture_input=True, capture_output=True)
    async def get_ground_truth(self, question: str, code: CodeAnswer) -> GroundTruth:
        messages = [
            {
                "role": "system",
                "content": _build_ground_truth_prompt(question, code),
            },
        ]
        try:
            model = random.choice(self.models)
            kwargs = {
                "response_model": GroundTruth,
                "model": model,
                "messages": messages,
                "temperature": 0.0,
                "top_p": 0.1,
            }
            result, completion = await call_llm(self.client, kwargs)
            kwargs["question"] = question
            kwargs["code"] = code
            log_to_langfuse(kwargs, result, completion)
            logger.info(f"Ground truth: {result.ground_truth} for {model}")
            if not isinstance(result, GroundTruth):
                raise ValueError(
                    "Invalid response from LLM when generating ground truth"
                )
            return result
        except Exception as e:
            logger.error(f"error generating ground truth: {e}")
            raise e
