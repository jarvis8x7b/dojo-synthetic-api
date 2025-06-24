"""
takes in a question and answer,
uses an LLM to judge how adaquately the answer implements the question as a floating point.

to-do:
- decide and implement multiple models for ground truth. Currently using only gemini 2.5 pro
- make ground truth generation concurrent?
"""

import asyncio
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

    async def get_mean_ground_truth(
        self, question: str, code: CodeAnswer
    ) -> GroundTruth:
        """
        concurrently generates ground truths using each model
        returns a weighted average ground truth value.
        """

        # concurrently generate ground truths with each model
        tasks = [
            self.get_single_ground_truth(question, code, model) for model in self.models
        ]

        gts = await asyncio.gather(*tasks)

        # apply a weight bias to the strongest model
        strongest_weight = random.uniform(0.25, 0.38)
        remainder = 1.0 - strongest_weight
        other_weights = [remainder / 3.0 for _ in range(3)]
        weights = [strongest_weight] + other_weights

        avg_ground_truth = sum(
            gt.ground_truth * weight for gt, weight in zip(gts, weights, strict=True)
        )
        logger.info(f"Average ground truth: {avg_ground_truth}")
        return GroundTruth(ground_truth=int(avg_ground_truth))

    @observe(as_type="generation", capture_input=True, capture_output=True)
    async def get_single_ground_truth(
        self, question: str, code: CodeAnswer, model: str
    ) -> GroundTruth:
        messages = [
            {
                "role": "system",
                "content": _build_ground_truth_prompt(question, code),
            },
        ]
        try:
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
