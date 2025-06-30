from commons.ground_truth.types import GroundTruth
from commons.types import CodeAnswer, GeneratedAnswer


def _build_ground_truth_prompt(question: str, code: CodeAnswer) -> str:
    prompt = f"""
    <system>
        <question>
            {question}
        </question>
        <answer>
            {code}
        </answer>
        <role>
            You are an expert natural language coding agent.
            Your task is to judge how correctly and accurately the <answer> implements the specifications from the <question>.
            You must penalize any bugs or errors in the code.
            You must penalize any unrequested features.
            You must penalize any missing features.
            You must return a score between 1 and 100.
        </role>
        <reponse_format>
            your response must always be valid json based on this schema:
            {GroundTruth.model_json_schema()}
        </response_format>
        <user>
            Here is the question:
            <question>
                {question}
            </question>
            Here is the code:
            <answer>
                {code}
            </answer>

            Return a score between 1 and 100 to indicate how effectively the <answer> implements the <question>.
        </user>
    </system>
    """

    return prompt


def _build_relative_ground_truth_prompt(
    question: str, codes: list[GeneratedAnswer]
) -> str:
    if len(codes) != 4:
        raise ValueError("Relative ground truth requires exactly 4 answers")
    prompt = f"""
    <system>
        <question>
            {question}
        </question>
        <answers>
            <{codes[0].id}>
                {codes[0].answer}
            </{codes[0].id}>
            <{codes[1].id}>
                {codes[1].answer}
            </{codes[1].id}>
            <{codes[2].id}>
                {codes[2].answer}
            </{codes[2].id}>
            <{codes[3].id}>
                {codes[3].answer}
            </{codes[3].id}>
        </answers>
        <role>
            You are an expert natural language coding agent.
            Your task is to judge how correctly and accurately each answer in <answers> implements the specifications from the <question>.
            You must penalize any bugs or errors in the code.
            You must penalize any unrequested features.
            You must penalize any missing features.
            You must return a score between 1 and 100 for each answer. 100 is the best score, 1 is the worst.
            Each score must be unique. Do not assign the same score to multiple answers.
        </role>
        <reponse_format>
            your response must always be valid json based on this schema:
            {GroundTruth.model_json_schema()}
        </response_format>
        <user>
            Return a list of scores between 1 and 100 for each answer in <answers> based on how effectively each answer implements the <question>.
        </user>
    </system>
    """

    return prompt
