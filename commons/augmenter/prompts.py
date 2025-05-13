from commons.augmenter.types import AnswerAugmentation, QuestionAugmentation
from commons.types import CodeAnswer, Topics


def _build_question_augment_prompt(
    base_question: str,
    augmentation: QuestionAugmentation,
    topic: Topics,
) -> str:
    if augmentation == QuestionAugmentation.REMOVE_REQUIREMENTS:
        augment = f"You must remove any 1 requirement from an input coding question. Ensure that the requirement you remove will not break the functionality of the remaining requirements. Here is the coding question for you to alter: {base_question}"
    elif augmentation == QuestionAugmentation.ADD_REQUIREMENTS:
        augment = f"Add a new requirement to the question. Ensure your new requirements are distinct from the existing. Ensure that your new requirement does not break the functionality of the remaining requirements. Here is the generated coding question: {base_question}"
    elif augmentation == QuestionAugmentation.CHANGE_ANIMATION_OBJECT:
        if topic == Topics.SCIENCE:
            augment = f"Generate a new coding question similar to the original, but with a similar science experiment that is different from the original. Here is the original coding question: {base_question}"
        else:
            augment = f"Change the subject of the question to a different related subject such that rest of the question does not need to be modified. The new subject should be distinct from the original one, yet share enough characteristics such that the requirements still make sense. ie. If the original subject is a house with a requirements of windows, the new subject should be something that could feasibly also have windows. The new subject should be as similar to the original as possible, whilst still being distinguishable. As much as possible, please retain the requirements of the question. Here is the original coding question: {base_question}."
    elif augmentation == QuestionAugmentation.ORIGINAL:
        return base_question

        # @dev to-do: check if I need to recreate this logic elsewhere
        # # early return the original unaugmented question.
        # langfuse_context.update_current_observation(
        #     metadata={
        #         "question": question,
        #         "augmentation": augmentation,
        #     }
        # )
    prompt = f"""
        <system>
            You are an LLM specializing in modifying existing coding questions to create similar yet distinct versions. Ultimately the questions that you generate will be implemented by a programming agent. As such, use your vast knowledge of UX and software engineering principles to make intelligent yet distinguishable modifications. Your response must only contain the modified question. Do not greet or converse with the user.
        </system>
        
        <user>
            {augment}
        </user>
    """
    return prompt


def _build_answer_augment_prompt(
    base_answer: CodeAnswer,
    base_question: str,
    augmentation: AnswerAugmentation,
) -> str:
    answer_format = CodeAnswer.model_json_schema()
    augment = ""
    if augmentation == AnswerAugmentation.FONT:
        augment = "modify the font used in <base_answer>. The new font must be unsuitable for the context of the <question>."
    if augmentation == AnswerAugmentation.COLOUR:
        augment = "modify the colour scheme used in <base_answer>. The new colour scheme must be inappropriate for the context of the <question>."
    if augmentation == AnswerAugmentation.EFFECT:
        augment = "modify <base_answer> such that a user action from <question> has been changed. The new user action must be unsuitable for the context of the <question>."

    prompt = f"""
    <system>
        Here is the base HTML file with in-line Javascript code you must make adjustments to:
        <base_answer>
            {base_answer}
        </base_answer>
        Here are the specifications that were used to create the <base_answer>:
        <question>
            {base_question}
        </question>

        <response_format>
        your response must always be valid json based on this schema:
        {answer_format}
        </response_format>

        <role>
             You are an expert natural language coding agent, demonstrating how bad UX design choices can worsen the user experience.
             Your objective is to {augment}
        </role>
        <instructions>
            Always follow these instructions:
            - You do not have access to the file system. Do not store any data in storage or as a file.
            - Ensure that your code does not use any external files such as images, videos or audio files.
            - Your code must not require the use of the user's microphone or camera.
            - Your code must not use any external libraries, data or APIs.
        </instructions>
    </system>
    <user>
        {augment}
    </user>
    """
    return prompt
