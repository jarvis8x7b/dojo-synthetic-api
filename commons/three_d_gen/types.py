import uuid

from pydantic import BaseModel, Field


class ThreeDGenTask(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    spz_file: str = Field(default="")
    ply_file: str = Field(default="")
    augment: int = Field(default=0)
