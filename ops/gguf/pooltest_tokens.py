"""FP-9 pooltest: fixed token ids (BOS + text, first 192) -> whitespace-separated file."""
import sys
from pathlib import Path

from tokenizers import Tokenizer

TEXT = ("The mixture-of-experts layer routes every token to a few experts. "
        "def merge(a, b):\n    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n"
        "        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n"
        "            out.append(b[j]); j += 1\n    return out + a[i:] + b[j:]\n"
        "La loi de Snell relie les angles d'incidence et de refraction. "
        "Der schnelle braune Fuchs springt ueber den faulen Hund. "
        "In 1687 Newton published the Principia, which stated the laws of motion and universal gravitation. "
        "SELECT name, COUNT(*) FROM orders GROUP BY name HAVING COUNT(*) > 3 ORDER BY 2 DESC; "
        "module counter(input clk, input rst, output reg [7:0] q); always @(posedge clk) q <= rst ? 0 : q + 1; endmodule")
tok = Tokenizer.from_file(str(Path.home() / "models/DeepSeek-V4.1-Flash-1017/tokenizer.json"))
ids = tok.encode(TEXT, add_special_tokens=True).ids[:192]
Path(sys.argv[1]).write_text(" ".join(map(str, ids)) + "\n")
print(f"[pooltest] tokens {len(ids)} first {ids[:4]}")
