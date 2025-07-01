"""
Augmenter generates necessary augments concurrently. Used by synthetic.py
"""

import asyncio
import random
import uuid

from instructor import AsyncInstructor
from langfuse.decorators import observe
from loguru import logger

from commons.augmenter.corruptor import introduce_syntax_error
from commons.augmenter.prompts import (
    _build_answer_augment_prompt,
    _build_question_augment_prompt,
)
from commons.augmenter.types import (
    AnswerAugmentation,
    AugmentQuestionResponse,
    QuestionAugmentation,
)
from commons.linter.linter import lint_and_fix_code
from commons.llm import call_llm
from commons.types import (
    CodeAnswer,
    CodeQuestion,
    GeneratedAnswer,
    Topics,
)
from commons.utils.logging import log_to_langfuse
from commons.utils.utils import get_html_from_code_answer


class Augmenter:
    def __init__(self, client: AsyncInstructor, model: str):
        self.client: AsyncInstructor = client
        self.model = model

    async def run_augment_question(
        self,
        base_question: str,
        topic: Topics,
    ):
        """
        concurrently create all question augmentations
        input: base_question, topic
        output: list of 4 x augmented questions
        """

        augmented_questions = [
            self.augment_question(base_question, augmentation_level, topic)
            for augmentation_level in QuestionAugmentation
        ]
        return await asyncio.gather(*augmented_questions)

    async def run_augment_answer(
        self, base_question: str, base_answer: CodeAnswer
    ) -> list[GeneratedAnswer]:
        """
        concurrently create all answer augmentations
        input: question, answer
        output: list of augmentations
        """
        augmentations = [
            self.augment_answer(base_question, base_answer, augmentation)
            for augmentation in AnswerAugmentation
        ]
        return await asyncio.gather(*augmentations)

    @observe(as_type="generation", capture_input=True, capture_output=True)
    async def augment_answer(
        self,
        base_question: str,
        base_answer: CodeAnswer,
        augmentation: AnswerAugmentation,
        retry: bool = False,
    ) -> GeneratedAnswer:
        """
        returns a single augmentation
        """

        # early return the original answer
        if augmentation == AnswerAugmentation.ORIGINAL:
            return GeneratedAnswer(
                model=self.model,
                augment=augmentation.value,
                answer=base_answer,
                id=str(uuid.uuid4()),
            )

        # @dev: id should identify a given output.
        id = str(uuid.uuid4())

        # build prompt
        messages = [
            {
                "role": "system",
                "content": _build_answer_augment_prompt(
                    base_answer, base_question, augmentation
                ),
            },
        ]

        # query LLM
        kwargs = {
            "response_model": CodeAnswer,
            "model": self.model,
            "messages": messages,
            "temperature": random.uniform(0, 0.1),
            "max_tokens": 64000,
            "top_p": random.uniform(0, 0.6),
            "response_format": {
                "type": "json_object",
                "response_schema": CodeAnswer.model_json_schema(),
                "enforce_validation": True,
            },
        }

        try:
            result, completion = await call_llm(self.client, kwargs)

            # log to langfuse
            kwargs["question"] = base_question
            kwargs["augmentation_level"] = augmentation
            log_to_langfuse(kwargs, result, completion)

            # apply linting and fix syntax errors
            result = await lint_and_fix_code(self.client, self.model, result, id)

            # check if generated code is same as base answer. If true then retry generation.
            if result.files == base_answer.files:
                if not retry:
                    logger.error(
                        f" {id} {augmentation} answer generated is same as base_answer. Retrying ..."
                    )
                    return await self.augment_answer(
                        base_question, base_answer, augmentation, retry=True
                    )
                # if unique augment is not generated then throw exception.
                elif retry:
                    logger.error(
                        f"{id} {augmentation} failed to generate unique augment"
                    )
                    raise Exception(
                        f"{id} {augmentation} failed to generate unique augment"
                    )

            logger.info(f" {id} {augmentation} answer generated")
            return GeneratedAnswer(
                model=self.model,
                augment=augmentation.value,
                answer=result,
                id=id,
            )
        except Exception as e:
            logger.error(f"{id} failed to generate augmented answer: {e}")
            raise e

    @observe(as_type="generation", capture_input=True, capture_output=True)
    async def augment_question(
        self,
        question: str,
        augmentation_level: QuestionAugmentation,
        topic: Topics,
    ) -> AugmentQuestionResponse:
        """Augment the question with the given model and augmentation level."""

        # early return the original question.
        if augmentation_level == QuestionAugmentation.ORIGINAL:
            return AugmentQuestionResponse(
                question=question,
                augmentation_level=augmentation_level,
            )

        kwargs = {
            "response_model": CodeQuestion,
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": _build_question_augment_prompt(
                        question, augmentation_level, topic
                    ),
                }
            ],
            "temperature": random.uniform(0, 1),
            "max_tokens": 8192,
            "top_p": random.uniform(0, 0.6),
        }

        if self.model.startswith("openai"):
            kwargs["seed"] = random.randint(0, int(1e9))  # needed for OpenAI
        try:
            response_model, completion = await call_llm(self.client, kwargs)

            # logging
            kwargs["question"] = question
            kwargs["augmentation_level"] = augmentation_level
            log_to_langfuse(kwargs, response_model, completion)
            logger.info(f"{augmentation_level} Completed")
            return AugmentQuestionResponse(
                question=response_model.question,
                augmentation_level=augmentation_level,
            )
        except Exception as e:
            logger.error(f"{augmentation_level}: failed to augment question: {e}")
            raise

    def generate_decoy(self, base_answer: CodeAnswer) -> CodeAnswer:
        """
        generates 1 decoy answer containing a bug.
        """
        # get the html file from the base answer
        # logger.info("@@@ generating decoy .. ")  # @dev remove in prod
        html_file = get_html_from_code_answer(base_answer)
        corrupted_html = introduce_syntax_error(html_file)

        copy_answer = base_answer
        # replace base_answer html file with corrupted html
        for file in copy_answer.files:
            if file.filename == "index.html":
                file.content = corrupted_html
                break

        return copy_answer

    # def generate_many_decoys(
    #     self, base_answers: list[GeneratedAnswer], num_decoys: int = 4
    # ) -> list[GeneratedAnswer]:
    #     """
    #     generates many decoy answers containing bugs.
    #     """
    #     # answers_to_use = random.sample(base_answers, num_decoys)
    #     modified_answers = base_answers
    #     for i, ans in enumerate(base_answers):
    #         if i <= num_decoys - 1:
    #             modified_answers[i] = self.generate_decoy(ans.answer)

    #     # return [
    #     #     self.generate_decoy(base_answer.answer) for base_answer in answers_to_use
    #     # ]

    #     return modified_answers

    # @observe(as_type="generation", capture_input=True, capture_output=True)
    # async def generate_decoy(
    #     self, base_answer: CodeAnswer, retry: bool = False
    # ) -> GeneratedAnswer:
    #     """
    #     generates 1 decoy answer containing a bug.
    #     """

    #     kwargs = {
    #         "response_model": CodeAnswer,
    #         # "model": "x-ai/grok-3-mini-beta",
    #         "model": self.model,
    #         "messages": [
    #             {
    #                 "role": "system",
    #                 "content": _build_decoy_prompt(base_answer),
    #             }
    #         ],
    #         "temperature": random.uniform(0, 1),
    #         "max_tokens": 64000,
    #         "top_p": random.uniform(0, 0.6),
    #     }

    #     try:
    #         response_model, completion = await call_llm(self.client, kwargs)

    #         # log_to_langfuse(kwargs, response_model, completion)
    #         if response_model.files == base_answer.files:
    #             if not retry:
    #                 return await self.generate_decoy(base_answer, retry=True)
    #             # if unique augment is not generated then throw exception.
    #             elif retry:
    #                 logger.error("failed to generate unique decoy")
    #                 raise Exception("failed to generate unique decoy")

    #     except Exception as e:
    #         logger.error(f"failed to generate decoy: {e}")
    #         raise

    #     return GeneratedAnswer(
    #         model=self.model,
    #         augment=4,  # placeholder
    #         answer=response_model,
    #         id=str(uuid.uuid4()),
    #     )

    # async def generate_many_decoys(
    #     self, base_answers: list[GeneratedAnswer], num_decoys: int = 4
    # ) -> list[GeneratedAnswer]:
    #     logger.info(f"@@@ generating {num_decoys} decoys .. ")  # @dev remove in prod
    #     answers_to_use = random.sample(base_answers, num_decoys)
    #     return await asyncio.gather(
    #         *[self.generate_decoy(answer.answer) for answer in answers_to_use]
    #     )
