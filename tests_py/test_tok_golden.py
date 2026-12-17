import os
from reference import bpe, make_tok_golden as g

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_committed_golden_files_match_the_python_tokenizer():
    """tests/data is what the C++ tokenizer test reads; it must be what bpe.py produces today."""
    tok = bpe.Tokenizer(bpe.train(g.TEXT, 150))
    assert open(os.path.join(ROOT, "tests/data/tok_golden.bin"), "rb").read() == _saved(tok)
    for i, c in enumerate(g.CASES):
        assert tok.decode(tok.encode(c)) == c


def _saved(tok):
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.bin"); tok.save(p); return open(p, "rb").read()
