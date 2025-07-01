from dataclasses import dataclass
from typing import TypedDict

from pydantic import BaseModel, Field

GROUND_TRUTH_MODELS = [
    "google/gemini-2.5-pro-preview",
    "deepseek/deepseek-r1-0528",
    "deepseek/deepseek-r1-0528-qwen3-8b",
    "qwen/qwen3-235b-a22b",
]

STRONGEST_MODEL = "google/gemini-2.5-pro-preview"


class GroundTruth(BaseModel):
    ground_truth: dict[str, int] = Field(
        description="a dictionary of answer_ids and scores between 1 and 100, that measures how effectively the answer implements the specifications of a given question."
    )


@dataclass
class _GetGroundTruthResponse:
    gt: dict[str, dict[str, int]]


class _ModelScore(TypedDict):
    model: str
    score: int
