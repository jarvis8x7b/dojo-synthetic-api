"""
human_feedback.py is the route for receiving human feedback requests from dojo.

It receives and returns relevant human feedback data to dojo.

2 endpoints:
1 to recieve request and start generating response
1 to return the resposne back to dojo which will poll redis for completed tasks
"""

from asyncio import sleep
from typing import List

from fastapi import APIRouter
from loguru import logger
from pydantic import BaseModel, Field

from commons.three_d_gen.entrypoint import generate_three_d_gen_augmentation
from commons.three_d_gen.types import ThreeDGenTask

three_d_gen_router = APIRouter(prefix="/api")


class ThreeDGenAugmentationResponse(BaseModel):
    success: bool
    body: List[ThreeDGenTask]
    error: str | None = None


class ThreeDGenAugmentationRequest(BaseModel):
    num_augmentations: List[int] = Field(default_factory=lambda: [0, 1, 2, 3])
    spz_file: str | None = Field(default=None)


@three_d_gen_router.get("/get-three-d-gen-augmentation")
async def get_request_three_d_gen_augmentation(
    num_augmentations: int = 1,
) -> ThreeDGenAugmentationResponse:
    await sleep(10)
    logger.info(
        f"Received 3D gen augmentation request for {num_augmentations} augmentations"
    )

    try:
        result = generate_three_d_gen_augmentation(num_augmentations=num_augmentations)
        return ThreeDGenAugmentationResponse(success=True, body=[result], error=None)
    except Exception as e:
        return ThreeDGenAugmentationResponse(success=False, body=[], error=str(e))


@three_d_gen_router.post("/three-d-gen-augmentation")
async def post_request_three_d_gen_augmentation(
    request: ThreeDGenAugmentationRequest,
) -> ThreeDGenAugmentationResponse:
    await sleep(10)
    logger.info(
        f"Received 3D gen augmentation request for {request.num_augmentations} augmentations"
    )
    try:
        # TODO: Uncomment below for integration/production testing
        # if request.spz_file is None:
        #     raise ValueError("Either ply_file_input or spz_file_input must be provided")

        results = []
        for num_augmentation in request.num_augmentations:
            result = generate_three_d_gen_augmentation(
                spz_file=request.spz_file,
                num_augmentations=num_augmentation,
            )
            results.append(result)

        return ThreeDGenAugmentationResponse(success=True, body=results, error=None)
    except Exception as e:
        return ThreeDGenAugmentationResponse(success=False, body=[], error=str(e))
