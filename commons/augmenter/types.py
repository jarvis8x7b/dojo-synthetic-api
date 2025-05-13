from dataclasses import dataclass
from enum import Enum

from commons.types import QuestionAugmentation


class AnswerAugmentation(Enum):
    ORIGINAL = 0
    FONT = 1
    COLOUR = 2
    EFFECT = 3


@dataclass
class AugmentQuestionResponse:
    question: str
    augmentation_level: QuestionAugmentation
