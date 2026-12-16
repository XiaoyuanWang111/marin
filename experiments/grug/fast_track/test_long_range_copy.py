# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.grug.fast_track.long_range_copy import long_range_copy_mask

VOCAB = 48
ROW = 512
ROWS = 4


def _reference(document: list[int], distance: int, ngram: int) -> np.ndarray:
    """The module docstring's three conditions, checked directly at every position of one document."""
    mask = np.zeros(len(document), dtype=bool)
    for i in range(ngram - 1, len(document) - 1):
        gram = document[i - ngram + 1 : i + 1]
        ends = [j for j in range(ngram - 1, i) if document[j - ngram + 1 : j + 1] == gram]
        copies = any(document[j + 1] == document[i + 1] for j in ends)
        mask[i] = copies and all(j < i - distance for j in ends)
    return mask


def _document(rng: np.random.Generator, length: int) -> np.ndarray:
    """Random tokens with some spans copied from earlier in the document, so that far copies occur."""
    tokens = rng.integers(VOCAB, size=length)
    for _ in range(length // 24):
        span = int(rng.integers(4, 12))
        if length < 2 * span:
            break
        source = int(rng.integers(0, length - 2 * span + 1))
        target = int(rng.integers(source + span, length - span + 1))
        tokens[target : target + span] = tokens[source : source + span]
    return tokens


def _packed_rows(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Documents of 1 to 250 tokens packed back to back; a document that crosses a row end continues in the next row."""
    tokens: list[int] = []
    documents: list[int] = []
    document: int = 0
    while len(tokens) < ROWS * ROW:
        length = int(rng.integers(1, 4)) if rng.random() < 0.25 else int(rng.integers(20, 250))
        tokens += _document(rng, length).tolist()
        documents += [document] * length
        document += 1
    shape = (ROWS, ROW)
    return np.asarray(tokens[: ROWS * ROW]).reshape(shape), np.asarray(documents[: ROWS * ROW]).reshape(shape)


@pytest.mark.parametrize("ngram", [1, 2])
@pytest.mark.parametrize("distance", [8, 64])
def test_packed_rows_match_reference_on_each_document(distance, ngram):
    tokens, segment_ids = _packed_rows(np.random.default_rng(0))
    expected = np.zeros(tokens.shape, dtype=bool)
    for row in range(ROWS):
        for document in np.unique(segment_ids[row]):
            where = np.flatnonzero(segment_ids[row] == document)
            expected[row, where] = _reference(tokens[row, where].tolist(), distance, ngram)

    mask = jax.jit(long_range_copy_mask, static_argnames=("distance", "ngram"))(
        jnp.asarray(tokens), jnp.asarray(segment_ids), distance=distance, ngram=ngram
    )

    assert expected.sum() >= 20
    np.testing.assert_array_equal(np.asarray(mask), expected)


def test_copy_is_long_range_only_beyond_distance_and_within_one_document():
    # token 4 at position 1 is followed by 6 and recurs 8 positions later at 9, again followed by 6
    tokens = jnp.asarray([[3, 4, 6, 10, 11, 12, 13, 14, 15, 4, 6]])
    one_document = jnp.zeros_like(tokens)
    two_documents = one_document.at[0, 5:].set(1)

    far = long_range_copy_mask(tokens, one_document, distance=7, ngram=1)
    near = long_range_copy_mask(tokens, one_document, distance=8, ngram=1)
    split = long_range_copy_mask(tokens, two_documents, distance=7, ngram=1)

    assert np.flatnonzero(far[0]).tolist() == [9]
    assert not near.any()
    assert not split.any()
