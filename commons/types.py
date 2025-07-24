from dataclasses import dataclass
from enum import Enum
from typing import List

from pydantic import BaseModel, Field


class Topics(Enum):
    ANIMATION = 0
    # LANDSCAPES = 1
    SCIENCE = 1
    # THREE_D = 3
    GAMES = 2
    EDUCATION = 3


class FileObject(BaseModel):
    filename: str = Field(description="Name of the file")
    content: str = Field(description="The code contents of the file.")


class CodeAnswer(BaseModel):
    files: List[FileObject] = Field(
        description="Array of FileObject, that are part of the code solution. Must include index.html, and index.js a Javascript solution"
    )


class CodeQuestion(BaseModel):
    question: str = Field(
        description="Coding question to be solved by a software engineer"
    )


EduTopics = [
    "Diversity of living and non-living things (General characteristics and classification)",
    "Diversity of materials",
    "Cycles in plants and animals (Life cycles)",
    "Interaction of forces (Magnets)",
    "Plant system (Plant parts and functions)",
    "Human system (Digestive system)",
    "Cycles in matter and water (Matter)",
    "Energy forms and uses (Light)",
    "Energy forms and uses (Heat)",
    "Cycles in plants and animals (Reproduction)",
    "Cycles in matter and water (Water)",
    "Plant system (Respiratory and circulatory systems)",
    "Human system (Respiratory and circulatory systems)",
    "Electrical system",
    "Energy forms and uses (Photosynthesis)",
    "Energy conversion",
    "Interaction of forces (Frictional force, gravitational force, elastic spring force)",
    "Interactions within the environment",
]


@dataclass
class GeneratedAnswer:
    id: str
    model: str
    augment: int | None
    answer: CodeAnswer
