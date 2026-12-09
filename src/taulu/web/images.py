import base64

import cv2 as cv
from cv2.typing import MatLike


def encode_image(img: MatLike, max_side: int | None = None, quality: int = 90) -> dict:
    """
    Encode an image for the frontend.

    Returns:
        `{"url": <data URL>, "width", "height", "scale"}` where `width` and
        `height` are the size of the original image and `scale` is the factor
        from original to encoded pixels (1.0 when not downscaled). The frontend
        always works in original image pixels.
    """
    h, w = img.shape[:2]
    scale = 1.0
    if max_side is not None and max(h, w) > max_side:
        scale = max_side / max(h, w)
        img = cv.resize(img, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)

    ok, buf = cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("could not encode image")
    data = base64.b64encode(buf.tobytes()).decode("ascii")
    return {
        "url": f"data:image/jpeg;base64,{data}",
        "width": w,
        "height": h,
        "scale": scale,
    }
