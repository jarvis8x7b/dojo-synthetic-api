from pydantic import BaseModel, Field

GROUND_TRUTH_MODELS = [
    "google/gemini-2.5-pro-preview",
    "google/gemini-2.5-flash-preview-05-20",
]


class GroundTruth(BaseModel):
    ground_truth: int = Field(
        description="a score between 0 and 10, that measures how effectively the code implements the specifications of a given question."
    )
