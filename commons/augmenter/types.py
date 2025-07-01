from dataclasses import dataclass
from enum import Enum


class QuestionAugmentation(Enum):
    ORIGINAL = 0
    REMOVE_REQUIREMENTS = 1
    ADD_REQUIREMENTS = 2
    CHANGE_ANIMATION_OBJECT = 3


class AnswerAugmentation(Enum):
    ORIGINAL = 0
    STYLE = 1
    UX = 2
    ERROR = 3


@dataclass
class AugmentQuestionResponse:
    question: str
    augmentation_level: QuestionAugmentation
