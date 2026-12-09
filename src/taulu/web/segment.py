from cv2.typing import MatLike

from ..config import TauluConfig
from ..error import TauluException
from ..types import Point
from .app import RpcError


def segment_preview(config: TauluConfig, image: MatLike) -> list[list[Point]]:
    """
    Segment `image` with `config` and return the grid points.

    All web UIs segment through this function, so the annotator's test button
    and the parameter tuner show the same result as `taulu <image>`.
    """
    from ..taulu import Taulu

    try:
        return Taulu.from_config(config).segment_table(image).points
    except TauluException as e:
        raise RpcError(e.message) from e
