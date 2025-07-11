"""
human_feedback.py is the route for receiving human feedback requests from dojo.

It receives and returns relevant human feedback data to dojo.

2 endpoints:
1 to recieve request and start generating response
1 to return the resposne back to dojo which will poll redis for completed tasks
"""

from asyncio import sleep

from fastapi import APIRouter
from loguru import logger
from pydantic import BaseModel

from commons.three_d_gen.entrypoint import generate_three_d_gen_augmentation

three_d_gen_router = APIRouter(prefix="/api")


class ThreeDGenAugmentationResponse(BaseModel):
    success: bool
    body: dict | None = None
    error: str | None = None


## TODO: change this to a post request to allow for the input of the spz file
@three_d_gen_router.get("/three-d-gen-augmentation")
async def request_three_d_gen_augmentation(
    num_augmentations: int = 1,
) -> ThreeDGenAugmentationResponse:
    await sleep(10)
    logger.info(
        f"Received 3D gen augmentation request for {num_augmentations} augmentations"
    )

    try:
        result = generate_three_d_gen_augmentation(num_augmentations=num_augmentations)
        return ThreeDGenAugmentationResponse(success=True, body=result, error=None)
    except Exception as e:
        return ThreeDGenAugmentationResponse(success=False, body={}, error=str(e))
