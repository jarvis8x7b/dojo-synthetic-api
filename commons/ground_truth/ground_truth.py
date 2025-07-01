import asyncio
import random

from instructor import AsyncInstructor
from langfuse.decorators import observe
from loguru import logger

from commons.ground_truth.prompts import (
    _build_relative_ground_truth_prompt,
)
from commons.ground_truth.types import (
    STRONGEST_MODEL,
    GroundTruth,
    _GetGroundTruthResponse,
    _ModelScore,
)
from commons.llm import call_llm
from commons.types import GeneratedAnswer
from commons.utils.logging import log_to_langfuse


class GroundTruthGenerator:
    def __init__(self, client: AsyncInstructor, models: list[str]):
        self.client: AsyncInstructor = client
        self.models = models

    async def run(self, question: str, answers: list[GeneratedAnswer]) -> GroundTruth:
        """
        concurrently generates dynamic ground truths with all models
        @param question: the coding question that will be assessed against
        @param answers: list of generated code answers that will be assessed
        @returns: the weighted average score produced by each model, for each code answer.
        """
        logger.info("generating dynamic ground truths ...")
        tasks = [
            self._get_ground_truth(question, answers, model) for model in self.models
        ]
        ground_truths = await asyncio.gather(*tasks)
        # logger.trace(f"dynamic ground_truths: {ground_truths}")

        # get the weighted average ground truth value for each answer. Apply a randomly higher weight for strongest model.
        weights = {STRONGEST_MODEL: random.uniform(1.25, 2.0)}
        weighted_avg_ground_truth = _get_weighted_average_score(ground_truths, weights)
        # logger.trace(f"weighted_avg_ground_truth: {weighted_avg_ground_truth}")

        return GroundTruth(ground_truth=weighted_avg_ground_truth)

    @observe(as_type="generation", capture_input=True, capture_output=True)
    async def _get_ground_truth(
        self, question: str, answers: list[GeneratedAnswer], model: str
    ) -> _GetGroundTruthResponse:
        """
        uses 1 x model to get 4 ground truth value for 4 answers.
        assuming len(answers) == 4.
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
            # logger.info(f"ground truths: {result.ground_truth} for {model}")
            return _GetGroundTruthResponse(gt={model: result.ground_truth})
        except Exception as e:
            logger.error(f"error generating relative ground truths: {e}")
            raise e


def _get_weighted_average_score(
    scores_from_models: list[_GetGroundTruthResponse], weights: dict[str, float]
) -> dict[str, int]:
    """
    calculates the weighted average score for each unique ID from a list of model scores.

    @param scores_from_models: list of dicts, each dict contains model-wise scores for different answerIDs.
    @param weights: A dictionary mapping model names to their desired weight.
                    Models not in this dictionary are given a default weight of 1.

    Returns:
        A dictionary where keys are the unique IDs and values are their
        weighted average scores.
    """

    # regroup scores by answer instead of by model.
    scores_by_id: dict[str, list[_ModelScore]] = {}
    for model_scores_dict in scores_from_models:
        for model_name, id_scores in model_scores_dict.gt.items():
            for an_id, score in id_scores.items():
                if an_id not in scores_by_id:
                    scores_by_id[an_id] = []
                scores_by_id[an_id].append({"model": model_name, "score": score})

    # perform weighted average calculations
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
