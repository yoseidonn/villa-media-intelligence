"""EXIF metadata reader for villa images.

Extracts camera make, model, lens, focal length, exposure settings,
GPS coordinates (if available), and capture date from JPEG EXIF data.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS


def _get_if_exist(data: dict, key: str) -> str | None:
    """Safely get a value from EXIF dict."""
    if key in data:
        val = data[key]
        if isinstance(val, bytes):
            try:
                # Replace all null bytes, not just strip ends
                return val.decode("utf-8", errors="replace").replace("\x00", "").strip()
            except UnicodeDecodeError:
                return str(val)
        result = str(val)
        # Clean null bytes from strings too
        return result.replace("\x00", "").strip()
    return None


def _convert_to_degrees(value) -> float | None:
    """Convert GPS coordinates tuple to decimal degrees."""
    if not value or len(value) < 3:
        return None
    try:
        d = float(value[0])
        m = float(value[1])
        s = float(value[2])
        return d + (m / 60.0) + (s / 3600.0)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _parse_gps(exif_data: dict) -> dict | None:
    """Extract GPS coordinates from EXIF GPSInfo."""
    if "GPSInfo" not in exif_data:
        return None

    gps = {}
    for key, val in exif_data["GPSInfo"].items():
        tag = GPSTAGS.get(key, key)
        gps[tag] = val

    lat = _convert_to_degrees(gps.get("GPSLatitude"))
    lat_ref = gps.get("GPSLatitudeRef", "N")
    lon = _convert_to_degrees(gps.get("GPSLongitude"))
    lon_ref = gps.get("GPSLongitudeRef", "E")

    if lat is None or lon is None:
        return None

    if lat_ref == "S":
        lat = -lat
    if lon_ref == "W":
        lon = -lon

    return {
        "latitude": round(lat, 6),
        "longitude": round(lon, 6),
        "altitude": _get_if_exist(gps, "GPSAltitude"),
    }


def read_exif(file_path: str | Path) -> dict:
    """Read EXIF metadata from a JPEG image file.

    Returns a dict with camera info, exposure settings, GPS, and date.
    Empty dict if no EXIF data exists.
    """
    file_path = Path(file_path)
    result = {
        "has_exif": False,
        "camera_make": None,
        "camera_model": None,
        "lens": None,
        "focal_length": None,
        "focal_length_35mm": None,
        "aperture": None,
        "shutter_speed": None,
        "iso": None,
        "exposure_mode": None,
        "white_balance": None,
        "flash": None,
        "gps": None,
        "date_taken": None,
        "software": None,
        "image_description": None,
        "artist": None,
        "copyright": None,
        "orientation": 1,
    }

    try:
        img = Image.open(file_path)
        exif_raw = img._getexif()

        if exif_raw is None:
            return result

        result["has_exif"] = True

        # Decode EXIF tags
        exif = {}
        for tag_id, value in exif_raw.items():
            tag_name = TAGS.get(tag_id, tag_id)
            exif[tag_name] = value

        # Camera
        result["camera_make"] = _get_if_exist(exif, "Make")
        result["camera_model"] = _get_if_exist(exif, "Model")
        result["software"] = _get_if_exist(exif, "Software")
        result["image_description"] = _get_if_exist(exif, "ImageDescription")
        result["artist"] = _get_if_exist(exif, "Artist")
        result["copyright"] = _get_if_exist(exif, "Copyright")

        # Lens
        result["lens"] = (
            _get_if_exist(exif, "LensModel")
            or _get_if_exist(exif, "LensMake")
        )

        # Exposure
        result["focal_length"] = _parse_number(exif.get("FocalLength"))
        result["focal_length_35mm"] = _parse_number(exif.get("FocalLengthIn35mmFilm"))
        result["aperture"] = _parse_number(exif.get("FNumber"))
        result["shutter_speed"] = _get_if_exist(exif, "ExposureTime")
        result["iso"] = _parse_number(exif.get("ISOSpeedRatings"))
        result["exposure_mode"] = _get_if_exist(exif, "ExposureMode")
        result["white_balance"] = _get_if_exist(exif, "WhiteBalance")
        result["flash"] = _parse_number(exif.get("Flash"))
        result["orientation"] = _parse_number(exif.get("Orientation"), default=1)

        # GPS
        result["gps"] = _parse_gps(exif)

        # Date
        date_str = _get_if_exist(exif, "DateTimeOriginal") or _get_if_exist(exif, "DateTime")
        if date_str:
            try:
                result["date_taken"] = datetime.strptime(date_str, "%Y:%m:%d %H:%M:%S").isoformat()
            except ValueError:
                pass

        img.close()
        return result

    except Exception:
        return result


def _parse_number(value, default=None) -> float | int | None:
    """Safely parse an EXIF numeric value that may be a tuple, Fraction, or string."""
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, tuple):
        try:
            return float(value[0]) / float(value[1]) if len(value) == 2 else float(value[0])
        except (ZeroDivisionError, ValueError, TypeError):
            return default
    try:
        return float(str(value))
    except (ValueError, TypeError):
        return default
