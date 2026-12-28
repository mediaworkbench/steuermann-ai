"""Decoding of text files from users' computers."""

import codecs


def decode_text(data: bytes) -> str:
    """Decode a text file: UTF-8, UTF-16 with a byte order mark, or the Windows encoding
    that older programs (and Excel's CSV export) still write.

    Raises:
        ValueError: If the content is binary
    """
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError as exc:
            raise ValueError("The file is not a valid text file.") from exc
    if b"\x00" in data:
        raise ValueError("Binary content is not allowed for text files.")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    try:
        return data.decode("cp1252")
    except UnicodeDecodeError as exc:
        raise ValueError("The file is not a valid text file.") from exc
