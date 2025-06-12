from commons.ground_truth.types import GroundTruth
from commons.types import CodeAnswer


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
            Your task is to judge how adaquately the <answer> implements the specifications from the <question>.
            You must return a score between 0 and 10.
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

            Return a score between 0 and 10 to indicate how effectively the <answer> implements the <question>.
        </user>
    </system>

    """

    return prompt
