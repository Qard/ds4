"""Compare against the pinned checkpoint, using the reference tokenizers environment."""
from pathlib import Path
import subprocess
import sys
from tokenizers import Tokenizer

snapshot = Path(sys.argv[1])
reference = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
cases = (
    "  Hello, 世界!\n", "a<ctrl0>b", "a<mask>b", "🫠\r\na\t b",
    "▁", "a" * 2000, " café e\u0301\u00a0x", "abc\n\n\n\n\nabc",
    "a<ctrl100><ctrl1>", "\ufeff//",
    "System<ctrl0>Follow directions.<ctrl100>\nUser<ctrl0>Hello!<ctrl100>\nAssistant<ctrl0><ctrl1>",
)
output = subprocess.check_output(["./tests/test_ergo_tokenizer", str(snapshot), *cases])
for text in cases:
    expected = reference.encode(text, add_special_tokens=False).ids
    ids, output = output.split(b"\n", 1)
    decoded = reference.decode(expected, skip_special_tokens=False).encode()
    actual, output = output[:len(decoded)], output[len(decoded):]
    assert [int(i) for i in ids.split()] == expected, (text, ids, expected)
    assert actual == decoded, (text, actual, decoded)
    print(f"{text[:32]!r}: PASS", flush=True)
assert not output, output
