import asyncio
import os

from dotenv import load_dotenv
from loguru import logger

from commons.dataset.personas import get_random_persona, load_persona_dataset
from commons.llm import get_llm_api_client
from commons.synthetic import (
    generate_answer,
    generate_question,
    merge_js_and_html,
)
from commons.types import Topics

load_dotenv()

"""
    model_lab.py is an EXPERIMENTAL script to test syn-api features. This is not production code.
    1. generate a question from each topic
    2. send each question to each model
    3. save all results as a json file

    instructions
    - edit the question_model and answer_models variables with the desired models
    - question_model will be used to generate the question
    - each answer model will generate code for that question.
    - to run the script: python -m commons.model_lab.model_lab
    - output will be saved to whatever is defined in the OUTPUT_FILE variable
"""

# get model names from openrouter website

question_model = "anthropic/claude-3.5-sonnet"
question_model = "google/gemini-2.5-flash-preview"

answer_models = [
    # "deepseek/deepseek-r1",
    # "deepseek/deepseek-r1:free",
    # "deepseek/deepseek-chat-v3-0324",
    # "google/gemini-2.5-flash-preview",
    "google/gemini-2.5-flash-preview-05-20",
    "anthropic/claude-sonnet-4",
    "google/gemini-2.5-pro-preview",
    # # "anthropic/claude-3.7-sonnet",
    # # "anthropic/claude-3.5-sonnet",
    # "anthropic/claude-3.5-haiku",
    # "anthropic/claude-3.5-haiku:beta",
]
OUTPUT_FILE = "syn-gen-trials.json"
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))


async def gen_default_qa_tasks(format: str = "json") -> list:
    """
    generates questions for each topic, and then generates answers for each question with each answer_model
    """
    if format not in ["json", "redis"]:
        raise ValueError("Invalid format")

    logger.info("Starting standalone synthetic data generation")

    load_persona_dataset()

    client = get_llm_api_client()

    try:
        # 1. generate questions from all topics concurrently
        question_tasks = []
        for topic in Topics:
            logger.info(f"generating {topic.name} question ...")
            persona = get_random_persona()
            task = generate_question(client, question_model, topic, persona)
            question_tasks.append(task)

        # Wait for all questions to be generated
        question_results = await asyncio.gather(*question_tasks)
        questions = [
            {"topic": topic, "question": question}
            for topic, question in zip(Topics, question_results, strict=False)
        ]

        # 2. generate answers for all questions concurrently
        answer_tasks = []
        for model in answer_models:
            for q in questions:
                logger.info(
                    f"generating {q['topic'].name} answer with model: {model} ..."
                )
                task = generate_answer(client, model, q["question"], q["topic"])
                answer_tasks.append((model, q, task))

        # Wait for all answers to be generated
        answer_results = await asyncio.gather(
            *[task for _, _, task in answer_tasks], return_exceptions=True
        )

        # Group answers by question
        question_to_answers = {}
        for q in questions:
            question_to_answers[q["question"]] = []

        # Process results, handling any exceptions
        for (model, q, _), result in zip(answer_tasks, answer_results, strict=False):
            if isinstance(result, Exception):
                logger.error(
                    f"Error generating {q['topic'].name} answer with model: {model}: {result}"
                )
                continue

            # Only process successful results (result is GeneratedAnswer)
            from commons.types import GeneratedAnswer

            if not isinstance(result, GeneratedAnswer):
                logger.error(
                    f"Unexpected result type for {q['topic'].name} answer with model: {model}"
                )
                continue

            logger.success(f"Generated {q['topic'].name} answer with model: {model}")
            # merge generated index.js into index.html
            merged_answer = merge_js_and_html(result.answer)

            # save and format to redis
            if format == "redis":
                # upload to redis process:
                formatted_files = [
                    {"filename": file.filename, "content": file.content}
                    for file in merged_answer.files
                ]
                answer_data = {
                    "model": result.model,
                    "completion": {"files": formatted_files},
                    "cid": result.id,
                }
                question_to_answers[q["question"]].append(answer_data)

            elif format == "json":
                # save and format to local json file
                answer_data = {
                    "name": f"{model}_{q['topic'].name}",
                    "answer": merged_answer,
                    "question": q["question"],
                }
                question_to_answers[q["question"]].append(answer_data)

        # Format for return based on format
        if format == "redis":
            # Return list of prompt-responses pairs for Redis upload
            result = []
            for question, answers in question_to_answers.items():
                if not answers:  # Skip questions with no answers
                    continue

                # Create ground truth using cid from each answer as keys
                ground_truth = {answer["cid"]: i for i, answer in enumerate(answers)}

                result.append(
                    {
                        "prompt": question,
                        "responses": answers,
                        "ground_truth": ground_truth,
                        "metadata": {"augment_type": "model_lab"},
                    }
                )
            return result
        else:
            # Keep existing JSON format
            result = []
            for _question, answers in question_to_answers.items():
                for ans in answers:
                    result.append(
                        {
                            "files": [
                                {
                                    "tag": ans["name"],
                                    "filename": file.filename,
                                    "content": file.content,
                                    "question": ans["question"],
                                }
                                for file in ans["answer"].files
                            ]
                        }
                    )
            return result

    except Exception as e:
        logger.error(f"Error running model_lab.py: {e}")
        raise e


async def upload_experiments_to_redis(prompt_response_pairs: list) -> bool:
    """
    uploads outputs to redis. Use dojo/scripts/create_synthetic_task.py to push to dojo front-end.
    Each upload contains: {"prompt": str, "responses": [list of answers with cid fields]}
    """
    try:
        from commons.cache import RedisCache

        r = RedisCache()

        # Upload each prompt-response pair separately
        for pair in prompt_response_pairs:
            await r.enqueue(pair)

        return True
    except Exception as e:
        logger.error(f"Error uploading experiments to redis: {e}")
        return False


async def driver():
    format = "redis"
    if format not in ["json", "redis"]:
        raise ValueError("format must be either json or redis")
    answers = await gen_default_qa_tasks(format=format)
    if format == "redis":
        await upload_experiments_to_redis(answers)
    elif format == "json":
        # 3. save answers to file
        result = []
        for ans in answers:
            # Convert each CodeAnswer to dict and add to result list
            result.append(
                {
                    "files": [
                        {
                            "tag": ans["name"],
                            "filename": file.filename,
                            "content": file.content,
                            "question": ans["question"],
                        }
                        for file in ans["answer"].files
                    ]
                }
            )

        # Save to file in the current directory
        output_path = os.path.join(CURRENT_DIR, OUTPUT_FILE)
        import json

        with open(output_path, "w") as f:
            json.dump(result, f, indent=2)
        logger.info(f"Results saved to {output_path}")


if __name__ == "__main__":
    # asyncio.run(main())
    asyncio.run(driver())
    # asyncio.run(run_reasoning_generation())
