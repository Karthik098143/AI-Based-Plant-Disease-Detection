"""Secure image upload validation, verification, and storage utilities."""

import hashlib
import os
import uuid
from dataclasses import dataclass
from PIL import Image, UnidentifiedImageError
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename


ALLOWED_FORMATS = {"JPEG", "PNG"}
FORMAT_TO_MIME = {"JPEG": "image/jpeg", "PNG": "image/png"}
FORMAT_TO_EXT = {"JPEG": "jpg", "PNG": "png"}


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
        raise ImageValidationError("Uploaded file has no valid extension (.jpg, .jpeg, .png).")

    ext = original_name.rsplit(".", 1)[1].lower()
    if ext not in allowed_extensions:
        raise ImageValidationError(
            f"Unsupported file format '.{ext}'. Please upload a JPG, JPEG, or PNG image."
        )

    raw_bytes = file_storage.read()
    file_storage.seek(0)

    size_bytes = len(raw_bytes)
    if size_bytes == 0:
        raise ImageValidationError("Uploaded file is empty.")
    if size_bytes > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        raise ImageValidationError(
            f"Image exceeds maximum allowed size of {max_mb:.1f} MB."
        )

    # Verify actual image binary structure using Pillow (prevents spoofed extensions)
    try:
        file_storage.stream.seek(0)
        with Image.open(file_storage.stream) as img:
            img.verify()
        file_storage.stream.seek(0)
        with Image.open(file_storage.stream) as img:
            detected_format = (img.format or "").upper()
            width, height = img.size
            if detected_format not in ALLOWED_FORMATS:
                raise ImageValidationError(
                    "Invalid image payload. Only genuine JPEG and PNG leaf images are accepted."
                )
            if width < 64 or height < 64:
                raise ImageValidationError(
                    "Image resolution is too small (minimum 64x64 pixels required)."
                )
            rgb_img = img.convert("RGB")
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError(
            "Uploaded file is corrupted or not a valid image."
        ) from exc

    os.makedirs(upload_folder, exist_ok=True)
    safe_ext = FORMAT_TO_EXT[detected_format]
    stored_filename = f"leaf_{uuid.uuid4().hex}.{safe_ext}"
    dest_path = os.path.join(upload_folder, stored_filename)

    # Re-encode clean image bytes (strips potentially malicious EXIF/metadata payloads)
    rgb_img.save(dest_path, format=detected_format, quality=92)
    final_size = os.path.getsize(dest_path)
    sha256_hash = hashlib.sha256(open(dest_path, "rb").read()).hexdigest()

    return SavedImageInfo(
        original_filename=original_name[:255],
        stored_filename=stored_filename,
        file_path=dest_path,
        mime_type=FORMAT_TO_MIME[detected_format],
        file_size_bytes=final_size,
        width=width,
        height=height,
        sha256_hash=sha256_hash,
    )
