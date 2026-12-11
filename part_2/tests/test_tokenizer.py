import torch
from tokenizer import ByteTokenizer


def test_roundtrip_ascii():
    tok = ByteTokenizer()
    s = "Hello, ByteTok! äö"
    ids = tok.encode(s)
    assert ids.dtype == torch.long
    s2 = tok.decode(ids)
    assert s2 == s


def test_roundtrip_hindi():
    tok = ByteTokenizer()
    hindi_text = "जो सुमिरत सिधि होइ गन नायक करिबर बदन। (रामचरितमानस)"
    ids = tok.encode(hindi_text)
    assert ids.dtype == torch.long
    assert len(ids) > 0
    s2 = tok.decode(ids)
    assert s2 == hindi_text


def test_roundtrip_arabic():
    tok = ByteTokenizer()
    arabic_text = "العلم نور والمعرفة كنز لا يفنى، واللغة أداة الفكر والحضارة."
    ids = tok.encode(arabic_text)
    assert ids.dtype == torch.long
    assert len(ids) > 0
    s2 = tok.decode(ids)
    assert s2 == arabic_text


def test_multilingual_mixed():
    tok = ByteTokenizer()
    mixed = "English: Hello! | Hindi: नमस्ते | Arabic: مرحباً بالعالم | Emoji: 🌍🚀"
    ids = tok.encode(mixed)
    s2 = tok.decode(ids)
    assert s2 == mixed
