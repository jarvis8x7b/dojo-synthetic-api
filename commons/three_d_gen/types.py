import uuid

from pydantic import BaseModel, Field


class ThreeDGenTask(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    spz_file: str
    augment: int = Field(default=0)
