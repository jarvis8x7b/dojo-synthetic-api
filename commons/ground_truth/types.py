from pydantic import BaseModel, Field

GROUND_TRUTH_MODELS = [
    "google/gemini-2.5-pro-preview",
    "deepseek/deepseek-r1-0528",
    "deepseek/deepseek-r1-0528-qwen3-8b",
    "qwen/qwen3-235b-a22b",
]


class GroundTruth(BaseModel):
    ground_truth: int = Field(
        description="a score between 1 and 100, that measures how effectively the code implements the specifications of a given question."
    )
