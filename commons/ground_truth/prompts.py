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
