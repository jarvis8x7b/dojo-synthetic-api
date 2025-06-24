"""
main logic for generating js/html question-answer pairs.
"""

import asyncio
import os
import random
import uuid
from enum import Enum
from typing import cast

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from instructor import AsyncInstructor
from langfuse.decorators import observe
from loguru import logger
from openai import AuthenticationError, PermissionDeniedError
from tenacity import (
    AsyncRetrying,
    stop_after_attempt,
)

from commons.augmenter import Augmenter
from commons.config import ANSWER_MODELS, GENERATOR_MODELS
from commons.dataset.personas import get_random_persona
from commons.ground_truth import GroundTruthGenerator
from commons.ground_truth.types import GROUND_TRUTH_MODELS
from commons.linter import lint_and_fix_code
from commons.llm import call_llm, get_llm_api_client
from commons.prompt_builders import (
    additional_notes_for_question_prompt,
    build_code_answer_prompt,
    build_code_generation_question_prompt,
)
from commons.types import (
    CodeAnswer,
    CodeQuestion,
    GeneratedAnswer,
    Topics,
)
from commons.utils.logging import log_to_langfuse

load_dotenv()


class AugmentStrategy(Enum):
    CHANGE_QUESTIONS = 0
    CHANGE_ANSWERS = 1


@observe(as_type="generation", capture_input=True, capture_output=True)
async def generate_question(
    client: AsyncInstructor,
    model: str,
    _topic: Topics,
    persona: str,
):
    try:
        kwargs = {
            "response_model": CodeQuestion,
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": build_code_generation_question_prompt(
                        random.choices([2, 3], weights=[0.5, 0.5])[0],
                        topic=_topic,
                        persona=persona,
                    ),
                }
            ],
            "temperature": random.uniform(0, 1),
            "max_tokens": 64000,
            "max_retries": AsyncRetrying(stop=stop_after_attempt(1), reraise=True),
            "top_p": random.uniform(0, 0.8),
            "seed": random.randint(0, int(1e9)),  # needed for OpenAI
        }
        response_model, completion = await call_llm(client, kwargs)
        coding_question = response_model.question

        # retry if generated question is under 100 tokens
        # @dev WARNING: if question generation persistently fails (eg. model provider is down), syn-API will spam attempts to generate questions.
        if completion.usage.completion_tokens < 100:
            raise Exception("Incomplete generation, question is under 100 tokens")
        coding_question = additional_notes_for_question_prompt(coding_question)

        kwargs["topic"] = _topic.name
        log_to_langfuse(kwargs, response_model, completion)
        logger.info("Base Question Generation Completed")
        return coding_question
    except Exception as e:
        logger.error(f"Error occurred while generating question: {e}")
        raise


@observe(as_type="generation", capture_input=True, capture_output=True)
async def generate_answer(
    client: AsyncInstructor,
    model: str,
    question: str,
    topic: Topics,
    augment: int | None = None,
) -> GeneratedAnswer:
    """Generates a coding question answer for a given coding question."""

    ans_id = str(uuid.uuid4())
    # this is a hack because CodeAnswer.model_json_schema cannot be imported by prompt_builders without a ciruclar import error.add()
    # need to move where these types are declared during refactor.
    _answer_format = CodeAnswer.model_json_schema()
    messages = [
        {
            "role": "system",
            "content": build_code_answer_prompt(
                question,
                True,
                topic=topic,
                answer_format=_answer_format,
            ),
        },
    ]

    kwargs = {
        "response_model": CodeAnswer,
        "model": model,
        "messages": messages,
        "max_retries": AsyncRetrying(stop=stop_after_attempt(1), reraise=True),
        "temperature": random.uniform(0, 0.1),
        "max_tokens": 64000,
        "top_p": random.uniform(0, 0.6),
        "response_format": {
            "type": "json_object",
            "response_schema": CodeAnswer.model_json_schema(),
            "enforce_validation": True,
        },
    }
    if model.startswith("openai"):
        kwargs["seed"] = random.randint(0, cast(int, 1e9))  # needed for OpenAI

    try:
        response_model, completion = await call_llm(client, kwargs)
        kwargs["question"] = question
        kwargs["ans_id"] = ans_id
        log_to_langfuse(kwargs, response_model, completion)
        logger.info(f"{ans_id} Answer Generation Completed ")

        # execute auto-linting and use LLm to fix syntax errors if any. Will modify the response_model in place.
        response_model = await lint_and_fix_code(client, model, response_model, ans_id)

        return GeneratedAnswer(
            model=model, answer=response_model, id=ans_id, augment=augment
        )
    except Exception as e:
        logger.error(f"Error while generating {ans_id} answer: {e}")
        raise


def _build_single_index_html(ans: CodeAnswer) -> CodeAnswer:
    file_extensions = set(os.path.splitext(file.filename)[1] for file in ans.files)
    logger.trace(f"found file extensions from CodeAnswer: {file_extensions}")
    has_js = ".js" in file_extensions
    has_css = ".css" in file_extensions
    has_html = ".html" in file_extensions

    if not has_html:
        raise ValueError("No HTML file found in the CodeAnswer")

    index_html_file = [
        f for f in ans.files if os.path.splitext(f.filename)[1] == ".html"
    ]
    assert len(index_html_file) == 1
    index_html = index_html_file[0]
    soup = BeautifulSoup(index_html.content, "html.parser")

    # Ensure we have html and head tags
    html_tag = soup.find("html")
    if not html_tag:
        html_tag = soup.new_tag("html")
        soup.append(html_tag)

    head_tag = soup.find("head")
    if not head_tag:
        head_tag = soup.new_tag("head")
        html_tag.insert(0, head_tag)

    body_tag = soup.find("body")
    if not body_tag:
        body_tag = soup.new_tag("body")
        html_tag.append(body_tag)

    if has_css:
        index_css_file = [
            f for f in ans.files if os.path.splitext(f.filename)[1] == ".css"
        ]
        assert len(index_css_file) == 1
        index_css = index_css_file[0]
        style_tag = soup.new_tag("style")
        style_tag.string = index_css.content
        head_tag.append(style_tag)

    if has_js:
        index_js_file = [
            f for f in ans.files if os.path.splitext(f.filename)[1] == ".js"
        ]
        assert len(index_js_file) == 1
        index_js = index_js_file[0]
        script_tag = soup.new_tag("script")
        script_tag.string = index_js.content
        body_tag.append(script_tag)

    # Keep only the HTML file, removing JS and CSS files
    new_files = [
        f for f in ans.files if os.path.splitext(f.filename)[1] not in [".js", ".css"]
    ]
    # Update the content of the HTML file
    for file in new_files:
        if file.filename == "index.html":
            file.content = str(soup)

    return CodeAnswer(files=new_files)


# merges output index.js into index.html
def merge_js_and_html(result: CodeAnswer) -> CodeAnswer:
    ans_with_index_html = _build_single_index_html(result)
    html_file = next(
        (file for file in ans_with_index_html.files if file.filename == "index.html"),
        None,
    )
    if html_file:
        pass
    else:
        raise ValueError("No index.html file found in the answer")

    # replace whole CodeAnswer with a single final_html file
    result.files = [file for file in result.files if file.filename == "index.html"]

    # replace old html with updated html with inlined JS and CSS.
    if result.files:
        # result.files[0].content = final_html
        result.files[0].content = html_file.content
    else:
        raise ValueError("No index.html file found in the result")
    return result


# use trace to avoid double dipping cost logging on nested observations
@observe(as_type="trace")
async def build_prompt_responses_pair():
    augment_strategy = random.choices(
        population=[
            AugmentStrategy.CHANGE_QUESTIONS,
            AugmentStrategy.CHANGE_ANSWERS,
        ],
        weights=[0.5, 0.5],
    )[0]
    client = get_llm_api_client()
    question_model = random.choice(GENERATOR_MODELS)
    answer_models = random.choice(ANSWER_MODELS)

    # @dev make augmenter class change model based on the augment_strategy instead of making 2 augmenters
    ans_augmenter = Augmenter(client, answer_models)
    qns_augmenter = Augmenter(client, question_model)
    final_answers: list[GeneratedAnswer] = []

    # 1. get random persona from hugging face
    persona = get_random_persona()

    # 2. randomly select a topic. change weights accordingly to choose what topic of Tasks to generate.
    selected_topic = random.choices(list(Topics), weights=[0.4, 0.3, 0.3], k=1)[0]
    question_prompt = ""
    try:
        # 3. generate a question using the topic
        question_prompt = await generate_question(
            client, question_model, selected_topic, persona
        )
        if question_prompt is None:
            raise ValueError("generate_question() returned null")

        if augment_strategy == AugmentStrategy.CHANGE_ANSWERS:
            ### Augments Answer ###
            # generate base answer
            base_answer = await generate_answer(
                client=client,
                model=answer_models,
                question=question_prompt,
                topic=selected_topic,
            )
            if base_answer is None:
                raise ValueError("generate_answer() returned None for CodeAnswer")

            # generate answer augments
            final_answers = await ans_augmenter.run_augment_answer(
                question_prompt, base_answer.answer
            )
        elif augment_strategy == AugmentStrategy.CHANGE_QUESTIONS:
            ### Question Augmentation ###
            # generates augmented questions. Will also contain the original question.
            augmented_questions = await qns_augmenter.run_augment_question(
                question_prompt, selected_topic
            )

            # concurrently generate answers for all questions
            answers = []
            for qn in augmented_questions:
                answers.append(
                    generate_answer(
                        client,
                        answer_models,
                        qn.question,
                        selected_topic,
                        qn.augmentation_level.value,
                    )
                )
            final_answers = await asyncio.gather(*answers)
    except (AuthenticationError, PermissionDeniedError) as e:
        logger.error(f"Fatal Error when generating question-answer pair: {e}")
        raise e
    except Exception as e:
        raise e

    # parse QA pairs, format and return response.
    responses = []
    synthetic_ground_truth: dict[str, int] = {}
    ground_truth_generator = GroundTruthGenerator(client, GROUND_TRUTH_MODELS)

    # @dev apply decoy generation here.
    num_decoys = 0
    if random.random() >= 0.9:
        num_decoys = random.choice([2, 3, 4])

    for ans in final_answers:
        if not ans:
            raise RuntimeError("Error generating prompt-response pair")
        # generate ground truth
        logger.info(f"Generating ground truth for {ans.id}")
        gt = await ground_truth_generator.get_ground_truth(question_prompt, ans.answer)
        synthetic_ground_truth[ans.id] = gt.ground_truth

        # merge generated JS code into HTML file
        result = merge_js_and_html(ans.answer)

        # set ground truth
        if ans.augment is not None:
            synthetic_ground_truth[ans.id] = ans.augment

        if num_decoys > 0:
            result = ans_augmenter.generate_decoy(result)
            num_decoys -= 1
            # set decoy groundtruth to lowest
            synthetic_ground_truth[ans.id] = 3
            # @dev when we merge this w dynamic-ground-truth branch, set decoy truth to 1/100

        formatted_files = [
            {"filename": file.filename, "content": file.content}
            for file in result.files
        ]

        responses.append(
            {
                "model": ans.model,
                "completion": {"files": formatted_files},
                "cid": ans.id,
            }
        )

    # this is the return payload from the task creation API route
    # @dev the commented fields are not injested by dojo.
    return {
        "prompt": question_prompt,
        # "question_model": question_model,
        "responses": responses,
        "ground_truth": synthetic_ground_truth,
        # "augmented_prompts": augmented_prompts,
        # "topic": selected_topic.name,
        # "persona": persona,
        "metadata": {
            "augment_type": augment_strategy.name,
        },
    }
