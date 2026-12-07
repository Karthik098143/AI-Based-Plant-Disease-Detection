"""Secure image upload, clipboard/web-URL import, validation, and storage utilities."""

import base64
from dataclasses import dataclass
import hashlib
import io
import ipaddress
import mimetypes
import os
import socket
from urllib.parse import parse_qs, urlparse
import uuid

from PIL import Image, UnidentifiedImageError
import requests
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename


ALLOWED_FORMATS = {"JPEG", "MPO", "PNG", "WEBP", "BMP", "TIFF"}
FORMAT_TO_MIME = {"JPEG": "image/jpeg", "PNG": "image/png"}
FORMAT_TO_EXT = {"JPEG": "jpg", "PNG": "png"}

_WEB_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


@dataclass
class SavedImageInfo:
    """Metadata returned after validating and saving an uploaded leaf image."""

    original_filename: str
    stored_filename: str
    file_path: str
    mime_type: str
    file_size_bytes: int
    width: int
    height: int
    sha256_hash: str


class ImageValidationError(ValueError):
    """Raised when an uploaded file fails security or image integrity checks."""


def _unwrap_search_image_url(raw_url: str) -> str:
    """Extract direct image URL from Google/Bing image viewer wrapper links when present."""
    parsed = urlparse(raw_url.strip())
    qs = parse_qs(parsed.query)
    if "google." in parsed.netloc.lower() and parsed.path.startswith("/imgres"):
        if qs.get("imgurl"):
            return qs["imgurl"][0]
    if "bing.com" in parsed.netloc.lower() and qs.get("mediaurl"):
        return qs["mediaurl"][0]
    return raw_url.strip()


def _validate_public_http_url(url: str) -> str:
    """Verify URL uses http/https and resolves strictly to public global IPs (SSRF guard)."""
    clean_url = _unwrap_search_image_url(url)
    parsed = urlparse(clean_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ImageValidationError("Please provide a valid http:// or https:// image URL.")

    hostname = parsed.hostname.strip().lower()
    if hostname in {"localhost", "ip6-localhost"} or hostname.endswith(".local"):
        raise ImageValidationError("Local or private network URLs are not permitted.")

    try:
        addr_infos = socket.getaddrinfo(hostname, None)
    except socket.gaierror as exc:
        raise ImageValidationError("Could not resolve image host domain.") from exc

    for info in addr_infos:
        ip_str = info[4][0].split("%")[0]
        ip_obj = ipaddress.ip_address(ip_str)
        if not ip_obj.is_global:
            raise ImageValidationError("Private or non-public network addresses are blocked.")

    return clean_url


def decode_data_uri_bytes(data_uri: str, max_bytes: int) -> tuple[bytes, str]:
    """Decode base64 data:image/... URI into raw image bytes and synthetic filename."""
    raw = (data_uri or "").strip()
    if not raw.startswith("data:image/") or ";base64," not in raw:
        raise ImageValidationError("Invalid pasted data:image payload.")

    header, b64_payload = raw.split(";base64,", 1)
    mime_part = header[5:].lower()
    ext = mimetypes.guess_extension(mime_part) or ".png"
    ext = ".jpg" if ext == ".jpe" else ext
    try:
        raw_bytes = base64.b64decode(b64_payload, validate=True)
    except Exception as exc:
        raise ImageValidationError("Corrupted base64 image data.") from exc

    if len(raw_bytes) == 0:
        raise ImageValidationError("Pasted image data is empty.")
    if len(raw_bytes) > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        raise ImageValidationError(f"Image exceeds maximum allowed size of {max_mb:.1f} MB.")
    return raw_bytes, f"pasted_web_leaf{ext}"


def fetch_image_bytes_from_url(url: str, max_bytes: int, timeout: float = 12.0) -> tuple[bytes, str]:
    """Safely download image bytes from a public http/https URL (Google Images / websites)."""
    safe_url = _validate_public_http_url(url)
    parsed = urlparse(safe_url)
    headers = {
        "User-Agent": _WEB_USER_AGENT,
        "Accept": "image/avif,image/webp,image/png,image/jpeg,image/*,*/*;q=0.8",
        "Referer": f"{parsed.scheme}://{parsed.netloc}/",
    }

    try:
        with requests.get(safe_url, headers=headers, stream=True, timeout=timeout, allow_redirects=True) as resp:
            if resp.status_code >= 400:
                raise ImageValidationError(
                    f"Website returned HTTP {resp.status_code}. Try right-click -> 'Copy image' and press Ctrl+V."
                )
            _validate_public_http_url(resp.url)
            chunks = []
            total = 0
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    max_mb = max_bytes / (1024 * 1024)
                    raise ImageValidationError(f"Remote image exceeds {max_mb:.1f} MB limit.")
                chunks.append(chunk)
    except ImageValidationError:
        raise
    except requests.RequestException as exc:
        raise ImageValidationError(
            "Could not fetch image from that website URL. Right-click -> 'Copy image' and paste with Ctrl+V instead."
        ) from exc

    raw_bytes = b"".join(chunks)
    if not raw_bytes:
        raise ImageValidationError("Downloaded image payload was empty.")

    path_name = os.path.basename(urlparse(safe_url).path) or "web_leaf_image.jpg"
    clean_name = secure_filename(path_name) or "web_leaf_image.jpg"
    return raw_bytes, clean_name


def normalize_image_bytes_to_clean_payload(
    raw_bytes: bytes, max_bytes: int
) -> tuple[bytes, str, int, int]:
    """Verify image payload via Pillow and normalize to clean RGB JPEG or PNG bytes."""
    size_bytes = len(raw_bytes)
    if size_bytes == 0:
        raise ImageValidationError("Uploaded file is empty.")
    if size_bytes > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        raise ImageValidationError(f"Image exceeds maximum allowed size of {max_mb:.1f} MB.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            detected_format = (img.format or "").upper()
            width, height = img.size
            if detected_format not in ALLOWED_FORMATS:
                raise ImageValidationError(
                    "Invalid image payload. Only genuine JPEG, PNG, WebP, BMP, or TIFF leaf images are accepted."
                )
            if width < 64 or height < 64:
                raise ImageValidationError(
                    "Image resolution is too small (minimum 64x64 pixels required)."
                )
            output_fmt = "PNG" if detected_format == "PNG" else "JPEG"
            rgb_img = img.convert("RGB")
            out_buf = io.BytesIO()
            rgb_img.save(out_buf, format=output_fmt, quality=92)
            return out_buf.getvalue(), output_fmt, width, height
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError(
            "Uploaded file is corrupted or not a valid image."
        ) from exc


def save_validated_image_bytes(
    raw_bytes: bytes,
    original_name: str,
    upload_folder: str,
    max_bytes: int,
) -> SavedImageInfo:
    """Validate raw image bytes, strip metadata via re-encoding, and persist cleanly to disk."""
    clean_bytes, output_fmt, width, height = normalize_image_bytes_to_clean_payload(
        raw_bytes, max_bytes=max_bytes
    )

    os.makedirs(upload_folder, exist_ok=True)
    safe_ext = FORMAT_TO_EXT[output_fmt]
    stored_filename = f"leaf_{uuid.uuid4().hex}.{safe_ext}"
    dest_path = os.path.join(upload_folder, stored_filename)
    with open(dest_path, "wb") as f:
        f.write(clean_bytes)

    sha256_hash = hashlib.sha256(clean_bytes).hexdigest()
    return SavedImageInfo(
        original_filename=(original_name or f"web_leaf.{safe_ext}")[:255],
        stored_filename=stored_filename,
        file_path=dest_path,
        mime_type=FORMAT_TO_MIME[output_fmt],
        file_size_bytes=len(clean_bytes),
        width=width,
        height=height,
        sha256_hash=sha256_hash,
    )


def validate_and_save_image(
    file_storage: FileStorage,
    upload_folder: str,
    allowed_extensions: set[str],
    max_bytes: int,
) -> SavedImageInfo:
    """Validate extension, size, magic bytes/Pillow integrity, and store safely."""
    if not file_storage or not file_storage.filename:
        raise ImageValidationError("No image file was selected for upload.")

    original_name = secure_filename(file_storage.filename)
    if "." not in original_name:
        raise ImageValidationError("Uploaded file has no valid extension (.jpg, .jpeg, .png, .webp).")

    ext = original_name.rsplit(".", 1)[1].lower()
    if ext not in allowed_extensions:
        raise ImageValidationError(
            f"Unsupported file format '.{ext}'. Please upload a JPG, PNG, WebP, BMP, or TIFF image."
        )

    raw_bytes = file_storage.read()
    file_storage.seek(0)
    return save_validated_image_bytes(
        raw_bytes=raw_bytes,
        original_name=original_name,
        upload_folder=upload_folder,
        max_bytes=max_bytes,
    )
