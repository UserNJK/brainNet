"""
Tests for the "quieter input" pieces of src/run_passkey.py: the novelty gate, the
per-token drive builders, --fixed-scale parsing and make_text's key_end. Pure
numpy (a stub tokenizer stands in for GPT-2's): no GPU, no model download.

Run directly (`python tests/test_passkey_drive.py`) or with pytest.
"""
import os, sys, re
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
from run_passkey import (novelty_gate, build_drive, parse_fixed_scale, make_text,
                         KEY_TMPL, DRIVE_MODES)

K = 16


def _unit_rows(n, seed=0):
    """n vectors with ||x|| / sqrt(K) = 1, like standardised host vectors."""
    X = np.random.default_rng(seed).standard_normal((n, K))
    return X / np.linalg.norm(X, axis=1, keepdims=True) * np.sqrt(K)


def test_novelty_gate_constant_input_sits_at_the_floor():
    c = _unit_rows(1)[0]
    X = np.tile(c, (12, 1))
    # with alpha = 1 the expected token is the previous token: a repeat has d = 0
    q, d, lo, hi = novelty_gate(X, alpha=1.0, floor=0.1, lo=0.2, hi=0.9)
    assert abs(d[0] - 1.0) < 1e-9, "the first token is compared with m_0 = 0: d = ||x||/sqrt(K)"
    assert q[0] == 1.0, "the first token is novel"
    assert np.allclose(q[1:], 0.1) and np.allclose(d[1:], 0.0)
    # with a slow running mean the gain settles to the floor within a few tokens
    q, d, _, _ = novelty_gate(X, alpha=0.3, floor=0.1, lo=0.2, hi=0.9)
    assert np.all(np.diff(d) < 0), "d must decay toward the constant"
    assert np.allclose(d, 0.7 ** np.arange(12)), "d_t = (1-alpha)^t for a constant input"
    assert np.allclose(q[6:], 0.1), "settled tokens must be at the floor"
    assert q[0] == 1.0 and 0.1 < q[2] < 1.0, "in between, the gain falls with d"


def test_novelty_gate_a_sudden_change_opens_the_gain():
    a, b = _unit_rows(2, seed=1)
    X = np.r_[np.tile(a, (8, 1)), np.tile(b, (4, 1))]            # switch at token 8
    for alpha in (1.0, 0.3):
        q, d, _, _ = novelty_gate(X, alpha=alpha, floor=0.1, lo=0.2, hi=0.9)
        assert q[7] <= 0.1 + 1e-9, f"alpha {alpha}: settled before the switch"
        assert q[8] == 1.0, f"alpha {alpha}: a sudden change must open the gain fully"
    q, _, _, _ = novelty_gate(X, alpha=1.0, floor=0.1, lo=0.2, hi=0.9)
    assert np.allclose(q[9:], 0.1), "alpha 1: the new level is expected again at once"


def test_novelty_gate_defaults_and_shapes():
    """lo, hi default to the 50th / 95th percentile of d over ALL tokens of ALL
    sequences; a single [L, K] sequence and the same one inside a batch agree."""
    X = np.random.default_rng(3).standard_normal((20, 30, K))
    q, d, lo, hi = novelty_gate(X, alpha=0.3, floor=0.1)
    assert q.shape == d.shape == (20, 30)
    assert np.isclose(lo, np.percentile(d, 50)) and np.isclose(hi, np.percentile(d, 95))
    assert q.min() >= 0.1 - 1e-12 and q.max() <= 1.0 + 1e-12
    assert np.isclose((q > 0.1).mean(), (d > lo + 0.1 * (hi - lo)).mean())
    assert np.all((q >= 1.0 - 1e-12) == (d >= hi)), "q is 1 exactly where d reaches hi"
    assert 0.35 < np.mean(d <= lo) < 0.65 and np.mean(d >= hi) < 0.1
    q1, d1, lo1, hi1 = novelty_gate(X[4], alpha=0.3, floor=0.1, lo=lo, hi=hi)
    assert q1.shape == (30,) and np.allclose(q1, q[4]) and np.allclose(d1, d[4])
    q2, _, lo2, hi2 = novelty_gate(X, alpha=0.3, floor=0.0, lo=1.0, hi=1.0)    # degenerate span
    assert np.isfinite(q2).all() and lo2 == hi2 == 1.0
    assert novelty_gate(X, floor=0.25)[0].min() >= 0.25 - 1e-12


def test_build_drive_modes():
    E, L = 5, 10
    key_end = np.array([3, 10, 1, 7, 9])
    d, nov = build_drive('full', (E, L))
    assert d is None and nov == {}, "full must be the unmodified path (no drive at all)"
    d, _ = build_drive('uniform', (E, L), quiet=0.3)
    assert d.shape == (E, L) and d.dtype == np.float32 and np.all(d == np.float32(0.3))
    d, _ = build_drive('oracle', (E, L), key_end=key_end, quiet=0.25)
    for e in range(E):
        assert np.all(d[e, :key_end[e]] == 1.0) and np.all(d[e, key_end[e]:] == 0.25), f"episode {e}"
    d, _ = build_drive('oracle', (E, L), key_end=key_end, quiet=1.0)
    assert np.all(d == 1.0)
    X = np.random.default_rng(5).standard_normal((E, L, K))
    d, nov = build_drive('novelty', (E, L), Xstd=X, alpha=0.4, floor=0.2)
    q, dd, lo, hi = novelty_gate(X, 0.4, 0.2)
    assert d.dtype == np.float32 and np.allclose(d, q) and np.allclose(nov['d'], dd)
    assert nov['lo'] == lo and nov['hi'] == hi
    try:
        build_drive('quiet', (E, L))
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown mode should be refused")
    assert set(DRIVE_MODES) == {'full', 'oracle', 'uniform', 'novelty'}


def test_parse_fixed_scale():
    assert parse_fixed_scale('', ['FROZEN']) == {}
    assert parse_fixed_scale('STP_RES=15.17', ['FROZEN', 'STP_RES']) == {'STP_RES': 15.17}
    assert parse_fixed_scale(' FROZEN = 2 , STP_RES=0.5,', ['FROZEN', 'STP_RES']) == \
        {'FROZEN': 2.0, 'STP_RES': 0.5}
    for bad in ('STP_RES', 'STP_RES=x', 'STP_RES=0', 'STP_RES=-1', 'NOPE=1', 'STP=3'):
        try:
            parse_fixed_scale(bad, ['FROZEN', 'STP_RES'])
        except SystemExit:
            continue
        raise AssertionError(f"{bad!r} should be refused")


class _StubTok:
    """Word-level tokenizer with GPT-2's one-token-per-digit property."""

    def __init__(self):
        self.ids = {}

    def encode(self, s):
        return [self.ids.setdefault(w, len(self.ids)) for w in re.findall(r"\w+|[^\w\s]", s)]


def test_make_text_key_end():
    """key_end is the index just after the key sentence's last token, inside every
    key chunk; the rest of make_text is unchanged by it."""
    tok, L = _StubTok(), 64
    T = make_text(tok, 40, 10, L, 1, 20, seed=0)
    assert T['key_end'].shape == (40,) and T['key_end'].dtype == np.int64
    for e in range(40):
        k = int(T['keys'][e])
        ks = tok.encode(KEY_TMPL.format(k=k))
        end = int(T['key_end'][e])
        assert len(ks) <= end <= L, f"episode {e}: key_end {end} outside the chunk"
        assert list(T['key_ids'][e][end - len(ks):end]) == ks, f"episode {e}: not the key sentence"
        assert T['key_ids'][e][end - 1] == tok.encode('.')[0], "the key sentence ends with a full stop"
        digit = int(np.where(T['key_ids'][e] == T['key_tok'][k])[0][0])
        assert end - len(ks) < digit < end, "the first appearance of the digit is inside the sentence"
    T2 = make_text(_StubTok(), 40, 10, L, 1, 20, seed=0)       # same seed -> same text
    assert np.array_equal(T['key_ids'], T2['key_ids']) and np.array_equal(T['key_end'], T2['key_end'])


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    failed = 0
    for t in tests:
        try:
            t(); print(f"  PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1; print(f"  FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return failed


if __name__ == '__main__':
    sys.exit(1 if _run_all() else 0)
