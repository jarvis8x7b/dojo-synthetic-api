import asyncio
import random
from typing import TypedDict

from instructor import AsyncInstructor
from langfuse.decorators import observe
from loguru import logger

from commons.ground_truth.prompts import (
    _build_relative_ground_truth_prompt,
)
from commons.ground_truth.types import GroundTruth
from commons.llm import call_llm
from commons.types import GeneratedAnswer
from commons.utils.logging import log_to_langfuse


class ModelScore(TypedDict):
    model: str
    score: int


class GroundTruthGenerator:
    def __init__(self, client: AsyncInstructor, models: list[str]):
        self.client: AsyncInstructor = client
        self.models = models

    async def run_get_rgt(self, question: str, codes: list[GeneratedAnswer]):
        """
        concurrently generates relative ground truths with all models
        """
        logger.info("generating dynamic ground truths ...")
        tasks = [
            self._get_relative_gt_per_model(question, codes, model)
            for model in self.models
        ]
        relative_ground_truths_per_model = await asyncio.gather(*tasks)
        logger.trace(
            f"relative_ground_truths_per_model: {relative_ground_truths_per_model}"
        )

        # get the weighted average score for each answer, with a higher weight for strongest model.
        weights = {"google/gemini-2.5-pro-preview": random.uniform(1.25, 2.0)}
        weighted_avg_ground_truth = calculate_weighted_average_scores(
            relative_ground_truths_per_model, weights
        )
        # logger.trace(f"weighted_avg_ground_truth: {weighted_avg_ground_truth}")
        return weighted_avg_ground_truth

    @observe(as_type="generation", capture_input=True, capture_output=True)
    async def _get_relative_gt_per_model(
        self, question: str, answers: list[GeneratedAnswer], model: str
    ):
        """
        uses 1 x model to get score for each answer.
        """
        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": _build_relative_ground_truth_prompt(question, answers),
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
            kwargs["answer_ids"] = [code.id for code in answers]
            log_to_langfuse(kwargs, result, completion)
            # logger.info(f"Relative ground truths: {result.ground_truth} for {model}")
            return {model: result.ground_truth}
        except Exception as e:
            logger.error(f"error generating relative ground truths: {e}")
            raise e


def calculate_weighted_average_scores(
    scores_from_models: list[dict[str, dict[str, int]]], weights: dict[str, float]
) -> dict[str, int]:
    """
    Calculates the weighted average score for each unique ID from a list of model scores.

    Args:
        scores_from_models: A list of dictionaries, where each dictionary
                            contains model-wise scores for different IDs.
                            Example: [{'model_name': {'id_1': score, 'id_2': score}}]
        weights: A dictionary mapping model names to their desired weight.
                 Models not in this dictionary are given a default weight of 1.

    Returns:
        A dictionary where keys are the unique IDs and values are their
        weighted average scores.
    """
    scores_by_id: dict[str, list[ModelScore]] = {}
    for model_scores_dict in scores_from_models:
        for model_name, id_scores in model_scores_dict.items():
            for an_id, score in id_scores.items():
                if an_id not in scores_by_id:
                    scores_by_id[an_id] = []
                scores_by_id[an_id].append({"model": model_name, "score": score})

    weighted_averages: dict[str, int] = {}
    for an_id, scores_list in scores_by_id.items():
        total_score = 0.0
        total_weight = 0.0
        for item in scores_list:
            model = item["model"]
            score = item["score"]
            weight = weights.get(model, 1.0)
            total_score += score * weight
            total_weight += weight
        if total_weight > 0:
            weighted_averages[an_id] = int(round(total_score / total_weight))
        else:
            weighted_averages[an_id] = 0

    return weighted_averages
