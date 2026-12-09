import base64

import cv2 as cv
from cv2.typing import MatLike


def encode_image(
    img: MatLike,
    max_side: int | None = None,
    quality: int = 90,
    size: tuple[int, int] | None = None,
) -> dict:
    """
    Encode an image for the frontend.

    Args:
        size: `(width, height)` to report, when `img` is a downscaled version
            of a larger image (for example a detector stage at detection
            scale); the frontend then draws it at that size.

    Returns:
        `{"url": <data URL>, "width", "height", "scale"}` where `width` and
        `height` are the size of the original image and `scale` is the factor
        from original to encoded pixels (1.0 when not downscaled). The frontend
        always works in original image pixels.
    """
    pixels_h, pixels_w = img.shape[:2]
    if max_side is not None and max(pixels_h, pixels_w) > max_side:
        factor = max_side / max(pixels_h, pixels_w)
        img = cv.resize(img, None, fx=factor, fy=factor, interpolation=cv.INTER_AREA)
    w, h = size if size is not None else (pixels_w, pixels_h)

    ok, buf = cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("could not encode image")
    data = base64.b64encode(buf.tobytes()).decode("ascii")
    return {
        "url": f"data:image/jpeg;base64,{data}",
        "width": w,
        "height": h,
        "scale": img.shape[1] / w,
    }
