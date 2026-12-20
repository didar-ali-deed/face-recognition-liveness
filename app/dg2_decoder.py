"""
dg2_decoder.py
--------------
Extracts the raw JPEG / JPEG2000 face image from a DG2 TLV byte structure
as read from an e-Passport NFC chip (ICAO 9303 Part 10).

DG2 structure (simplified):
  75 xx       — DG2 tag + length
    7F61 xx   — Biometric Information Group
      02 xx   — Number of instances
      7F60 xx — Biometric Information Template (one per face)
        A1 xx — Biometric Header Template
          ...   (version, type, subtype, creation date, validity, creator)
        5F2E xx — Biometric Data Block   ← the actual image data lives here
          OR
        7F2E xx — same, alternate tag

Inside the Biometric Data Block (ISO 19794-5 CBEFF wrapping):
  Bytes 0-3:   "FAC\x00"   — Format identifier
  Bytes 4-7:   "010\x00"   — Version
  Bytes 8-11:  uint32 BE   — Record length
  Bytes 12-13: uint16 BE   — Number of faces
  Bytes 14-79: 66-byte Facial Record Header
  Bytes 80+:   Facial Record Data (image data starts with JPEG/JPEG2000 magic)

We parse the TLV tree to find tag 5F2E or 7F2E, then skip the CBEFF header
to find the raw JPEG/JPEG2000 bytes.
"""

import struct
from typing import Optional, Tuple


# ---------------------------------------------------------------------------
# TLV parser
# ---------------------------------------------------------------------------

def _read_length(data: bytes, offset: int) -> Tuple[int, int]:
    """Parse a definite BER length, rejecting truncated and unsupported forms."""
    if offset < 0 or offset >= len(data):
        raise ValueError("Missing BER length.")
    first = data[offset]
    if first < 0x80:
        return first, 1

    num_bytes = first & 0x7F
    if num_bytes == 0:
        raise ValueError("Indefinite BER lengths are not supported.")
    if num_bytes > 4 or offset + 1 + num_bytes > len(data):
        raise ValueError("Invalid or truncated BER length.")

    length = int.from_bytes(data[offset + 1: offset + 1 + num_bytes], "big")
    if length < 0x80:
        raise ValueError("Non-canonical BER length.")
    return length, 1 + num_bytes


def _read_tag(data: bytes, offset: int) -> Tuple[int, int]:
    """Parse a one- or two-byte BER tag; reject unsupported extended tags."""
    if offset < 0 or offset >= len(data):
        raise ValueError("Missing BER tag.")
    first = data[offset]
    if (first & 0x1F) != 0x1F:
        return first, 1
    if offset + 1 >= len(data):
        raise ValueError("Truncated extended BER tag.")
    second = data[offset + 1]
    if second & 0x80:
        raise ValueError("BER tags longer than two bytes are not supported.")
    if (second & 0x7F) == 0:
        raise ValueError("Invalid extended BER tag.")
    return (first << 8) | second, 2


def _find_tag(data: bytes, target_tag: int, depth: int = 0) -> Optional[bytes]:
    """Walk a bounded TLV tree and return a complete target value."""
    if depth > 32:
        return None

    offset = 0
    while offset < len(data):
        try:
            tag, tag_len = _read_tag(data, offset)
            offset += tag_len
            length, length_len = _read_length(data, offset)
            offset += length_len
        except (IndexError, ValueError, struct.error):
            return None

        value_end = offset + length
        if value_end > len(data):
            return None
        value = data[offset:value_end]

        if tag == target_tag:
            return value

        first_byte = (tag >> 8) if tag > 0xFF else tag
        is_constructed = bool(first_byte & 0x20)
        if is_constructed:
            result = _find_tag(value, target_tag, depth + 1)
            if result is not None:
                return result

        offset = value_end

    return None


_JPEG_MAGIC      = b"\xff\xd8\xff"
_JPEG2000_MAGIC  = b"\x00\x00\x00\x0c\x6a\x50\x20\x20"   # JP2 signature box
_JPEG2000_MAGIC2 = b"\xff\x4f\xff\x51"                     # JPEG 2000 codestream


def _extract_image_from_cbeff(data: bytes) -> Optional[bytes]:
    """
    Given the raw content of a 5F2E/7F2E Biometric Data Block,
    scan forward until we find a JPEG or JPEG2000 magic sequence.
    """
    for i in range(len(data) - 4):
        chunk = data[i:]
        if (chunk[:3] == _JPEG_MAGIC
                or chunk[:8] == _JPEG2000_MAGIC
                or chunk[:4] == _JPEG2000_MAGIC2):
            return data[i:]
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def decode_dg2(dg2_bytes: bytes) -> Optional[bytes]:
    """
    Extract the raw JPEG or JPEG2000 face image from a DG2 byte string.

    Args:
        dg2_bytes: Raw bytes of the DG2 data group as read from the NFC chip.
                   May be hex-encoded string or raw bytes.

    Returns:
        Raw image bytes (JPEG or JPEG2000) ready to be decoded by OpenCV,
        or None if extraction failed.
    """
    # Accept hex-encoded string (as React Native may send it)
    if isinstance(dg2_bytes, str):
        try:
            dg2_bytes = bytes.fromhex(dg2_bytes)
        except ValueError:
            import base64
            try:
                dg2_bytes = base64.b64decode(dg2_bytes, validate=True)
            except Exception:
                return None

    if not isinstance(dg2_bytes, (bytes, bytearray)) or len(dg2_bytes) > 10 * 1024 * 1024:
        return None
    dg2_bytes = bytes(dg2_bytes)

    # Try tag 5F2E first (standard), then 7F2E (alternate)
    biometric_data = _find_tag(dg2_bytes, 0x5F2E)
    if biometric_data is None:
        biometric_data = _find_tag(dg2_bytes, 0x7F2E)

    if biometric_data is None:
        return None

    return _extract_image_from_cbeff(biometric_data)


def decode_dg2_to_cv2(dg2_bytes: bytes):
    """
    Extract face image from DG2 and decode it into a BGR numpy array
    suitable for use with OpenCV / MTCNN.

    Returns:
        numpy.ndarray (BGR) or None if extraction/decoding failed.
    """
    import cv2
    import numpy as np
    from io import BytesIO
    from PIL import Image, UnidentifiedImageError

    image_bytes = decode_dg2(dg2_bytes)
    if image_bytes is None:
        return None

    try:
        with Image.open(BytesIO(image_bytes)) as image_header:
            if image_header.width <= 0 or image_header.height <= 0:
                return None
            if image_header.width * image_header.height > 25_000_000:
                return None
            image_header.verify()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return None

    nparr = np.frombuffer(image_bytes, dtype=np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)