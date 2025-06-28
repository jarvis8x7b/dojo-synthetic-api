from dataclasses import dataclass
from enum import Enum

from commons.types import QuestionAugmentation


class AnswerAugmentation(Enum):
    ORIGINAL = 0
    STYLE = 1
    UX = 2
    ERROR = 3


class PerformanceAugmentation(Enum):
    ORIGINAL = 0
    UNRESPONSIVE_UI = 1
    INEFFICIENT_ANIMATION = 2
    VISUAL_GLITCH = 3


@dataclass
class AugmentQuestionResponse:
    question: str
    augmentation_level: QuestionAugmentation
