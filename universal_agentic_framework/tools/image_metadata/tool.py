"""Image metadata tool — extract EXIF and file metadata from images using Pillow."""

import io
import json
import math
import numbers
from pathlib import Path
from typing import Optional

import httpx
import structlog
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from universal_agentic_framework.tools.vision_utils import (
    _resolve_local_image,
    afetch_image_url,
    fetch_image_url,
)

logger = structlog.get_logger()

# EXIF keeps most photo data in two sub-directories; the main one only points to them.
_EXIF_PHOTO_IFD = 0x8769  # capture date, exposure, lens
_EXIF_GPS_IFD = 0x8825
_EXIF_SKIPPED_TAGS = {
    _EXIF_PHOTO_IFD,
    _EXIF_GPS_IFD,
    0xA005,  # pointer to the interoperability directory
    0x927C,  # MakerNote: large vendor-specific binary data
    0x02BC,  # embedded XMP document
}


def _named_tags(tags: dict, names: dict) -> dict:
    return {
        names.get(tag_id, str(tag_id)): _safe_value(value)
        for tag_id, value in tags.items()
        if tag_id not in _EXIF_SKIPPED_TAGS
    }


def _decimal_degrees(dms, ref) -> Optional[float]:
    """Degrees, minutes and seconds plus N/S/E/W as a signed decimal number."""
    try:
        degrees, minutes, seconds = (float(part) for part in dms)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    value = degrees + minutes / 60 + seconds / 3600
    if not math.isfinite(value):
        return None
    return round(-value if str(ref).upper() in ("S", "W") else value, 6)


def _decode_exif(exif_data) -> dict:
    """Convert Pillow EXIF data to a serializable dict, GPS position under "GPS"."""
    try:
        from PIL.ExifTags import GPSTAGS, TAGS
    except ImportError:
        return {}

    if not exif_data:
        return {}

    result = _named_tags(dict(exif_data.items()), TAGS)
    result.update(_named_tags(exif_data.get_ifd(_EXIF_PHOTO_IFD), TAGS))

    gps = _named_tags(exif_data.get_ifd(_EXIF_GPS_IFD), GPSTAGS)
    if gps:
        latitude = _decimal_degrees(gps.get("GPSLatitude"), gps.get("GPSLatitudeRef"))
        longitude = _decimal_degrees(gps.get("GPSLongitude"), gps.get("GPSLongitudeRef"))
        if latitude is not None and longitude is not None:
            gps = {"latitude": latitude, "longitude": longitude, **gps}
        result["GPS"] = gps

    return result


def _safe_value(v):
    """Return a JSON-serializable representation of an EXIF value."""
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace").strip("\x00")
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    if isinstance(v, tuple):
        return [_safe_value(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _safe_value(val) for k, val in v.items()}
    if isinstance(v, numbers.Rational):  # Pillow's IFDRational
        try:
            number = float(v)
        except (ZeroDivisionError, ValueError):
            return None
        return number if math.isfinite(number) else None
    return str(v)


def _extract_metadata(image_bytes: bytes, filename: str) -> dict:
    """Open image bytes with Pillow and extract file + EXIF metadata."""
    try:
        from PIL import Image
    except ImportError:
        return {"error": "Pillow is not installed. Run: poetry add Pillow"}

    with Image.open(io.BytesIO(image_bytes)) as img:
        meta: dict = {
            "filename": filename,
            "format": img.format,
            "mode": img.mode,
            "width": img.width,
            "height": img.height,
        }
        dpi = img.info.get("dpi")
        if dpi:
            meta["dpi"] = list(dpi)

        exif = img.getexif()
        if exif:
            decoded = _decode_exif(exif)
            if decoded:
                meta["exif"] = decoded
        else:
            meta["exif"] = {}

    return meta


class ImageMetadataInput(BaseModel):
    """Input for image metadata extraction."""

    image_source: str = Field(
        description="Image URL (http/https) or absolute local file path from an uploaded attachment.",
    )


class ImageMetadataTool(BaseTool):
    """Extract EXIF and file metadata from images using Pillow. No vision model required."""

    name: str = "image_metadata_tool"
    description: str = (
        "Extract metadata from an image file — file format, dimensions, DPI, and EXIF data "
        "such as camera model, capture date, GPS coordinates. "
        "Accepts an image URL (http/https) or a local file path from an uploaded attachment. "
        "Does NOT use the vision model; metadata is read directly from the file. "
        "Use when the user asks about when a photo was taken, where it was taken, "
        "what camera was used, what resolution it is, or EXIF information. "
        "Trigger phrases: when was this photo taken, where was this taken, what camera, "
        "what resolution, photo metadata, EXIF, GPS location of photo, "
        "wann wurde das Foto aufgenommen, welche Kamera, Bildgröße, GPS-Daten."
    )
    args_schema: type[BaseModel] = ImageMetadataInput

    attachments_base_dir: str = "/tmp/steuermann-ai/chat-workspaces"
    max_image_bytes: int = 10 * 1024 * 1024

    def _run(self, image_source: str, **kwargs) -> str:
        """Extract image metadata synchronously."""
        try:
            if image_source.startswith(("http://", "https://")):
                with httpx.Client(timeout=30.0) as client:
                    image_bytes, _ = fetch_image_url(client, image_source, self.max_image_bytes)
                filename = Path(image_source.split("?")[0]).name or "image"
            else:
                image_bytes, _ = _resolve_local_image(image_source, self.attachments_base_dir)
                filename = Path(image_source).name

            if len(image_bytes) > self.max_image_bytes:
                return f"Error: Image is too large ({len(image_bytes):,} bytes; limit is {self.max_image_bytes:,} bytes)."

            meta = _extract_metadata(image_bytes, filename)
            return json.dumps(meta, ensure_ascii=False, indent=2)

        except Exception as exc:
            logger.error("image_metadata_tool failed", error=str(exc), image_source=image_source)
            return f"Error extracting metadata: {exc}"

    async def _arun(self, image_source: str, **kwargs) -> str:
        """Extract image metadata asynchronously."""
        try:
            if image_source.startswith(("http://", "https://")):
                async with httpx.AsyncClient(timeout=30.0) as client:
                    image_bytes, _ = await afetch_image_url(client, image_source, self.max_image_bytes)
                filename = Path(image_source.split("?")[0]).name or "image"
            else:
                image_bytes, _ = _resolve_local_image(image_source, self.attachments_base_dir)
                filename = Path(image_source).name

            if len(image_bytes) > self.max_image_bytes:
                return f"Error: Image is too large ({len(image_bytes):,} bytes; limit is {self.max_image_bytes:,} bytes)."

            meta = _extract_metadata(image_bytes, filename)
            return json.dumps(meta, ensure_ascii=False, indent=2)

        except Exception as exc:
            logger.error("image_metadata_tool failed", error=str(exc), image_source=image_source)
            return f"Error extracting metadata: {exc}"
