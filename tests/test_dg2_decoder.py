import pytest

from app.dg2_decoder import _find_tag, _read_length, decode_dg2


def test_read_short_ber_length():
    assert _read_length(bytes([0x7F]), 0) == (127, 1)


def test_read_long_ber_length():
    assert _read_length(bytes([0x82, 0x01, 0x00]), 0) == (256, 3)


@pytest.mark.parametrize(
    "payload",
    [
        bytes([0x80]),                 # indefinite length
        bytes([0x82, 0x01]),           # truncated length bytes
        bytes([0x81, 0x7F]),           # non-canonical long form
    ],
)
def test_rejects_invalid_ber_lengths(payload):
    with pytest.raises(ValueError):
        _read_length(payload, 0)


def test_finds_face_biometric_data_tag():
    payload = bytes([0x5F, 0x2E, 0x03]) + b"abc"
    assert _find_tag(payload, 0x5F2E) == b"abc"


def test_rejects_truncated_tlv_value():
    payload = bytes([0x5F, 0x2E, 0x05]) + b"ab"
    assert _find_tag(payload, 0x5F2E) is None


def test_rejects_malformed_extended_tag():
    assert _find_tag(bytes([0x5F]), 0x5F2E) is None


def test_does_not_scan_arbitrary_dg2_bytes_for_embedded_jpeg():
    assert decode_dg2(b"untrusted-prefix\xff\xd8\xffpayload") is None


def test_rejects_excessive_tlv_nesting():
    value = bytes([0x5F, 0x2E, 0x00])
    for _ in range(34):
        value = bytes([0x7F, 0x61, len(value)]) + value
    assert _find_tag(value, 0x5F2E) is None


def test_rejects_invalid_base64_input():
    assert decode_dg2("%%%not-base64%%%") is None


def test_rejects_oversized_dg2_input():
    assert decode_dg2(b"x" * (10 * 1024 * 1024 + 1)) is None
