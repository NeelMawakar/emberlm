"""Writes tests/data/tok_golden.bin (a small tokenizer) and tests/data/tok_golden.emb (inputs with the ids
reference/bpe.py produces) so the C++ tokenizer is checked against the Python one without PyTorch.
Run from the repository root: python3 -m reference.make_tok_golden. Needs only numpy."""
import numpy as np
from . import bpe, container

# Original text written for this test: repeated words and punctuation so merges form, plus UTF-8.
TEXT = ("the cat and the hat sat on the mat. then the cat and the bat ran at the rat, and that was that! "
        "In 2027 there were 1000 cats and 2000 hats; the café served tea at 5:30. "
        "Thinking, thinking, thinking: the thing is nothing. Anything is something. "
        "\n\nThe end of the story, the end of the day -- the end.\n").encode() * 3
CASES = [b"", b"x", b" ", b"the", b"  the  cat", b" the cat and the hat", b"\n\n\t", b"2027 1000 5:30", b"thinking.thing!thing",
         b"caf\xc3\xa9 \xe2\x80\x94 ok", b"\xff\xfe\x00 raw bytes \x80", b"a" * 300, b"the " * 50, b"zzzz qqqq unseen words"]

if __name__ == "__main__":
    merges = bpe.train(TEXT, 150)
    tok = bpe.Tokenizer(merges)
    tok.save("tests/data/tok_golden.bin")
    t = {}
    for i, c in enumerate(CASES):
        t[f"tok.{i}.text"] = np.frombuffer(c, np.uint8) if c else np.zeros(0, np.uint8)
        t[f"tok.{i}.ids"] = np.array(tok.encode(c), np.int32) if c else np.zeros(0, np.int32)
        assert tok.decode(tok.encode(c)) == c
    container.write("tests/data/tok_golden.emb", t, {"n_cases": len(CASES)})
    print("wrote", len(merges), "merges and", len(CASES), "cases")
