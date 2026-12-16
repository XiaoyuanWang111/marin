# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The long-range copy slice of a packed eval batch: next tokens that can be predicted by copying from more than
``distance`` positions back, and not from anything closer.

Position ``i`` of a packed row carries the loss of predicting ``tokens[i + 1]`` (``Transformer.next_token_loss``), so
the mask is indexed by ``i``, like the ``next_token_loss`` arrays ``write_token_dump`` writes. Documents are the runs
of equal ``segment_ids`` (in a batch, ``batch.attn_mask.segment_ids[0]``). ``long_range_copy_mask`` marks ``i`` when

1. ``tokens[i + 1]`` and the ``ngram`` tokens ending at ``i``, ``tokens[i - ngram + 1 .. i]``, lie in one document;
2. an earlier occurrence of that n-gram in the document, ending at some ``j < i``, is followed by ``tokens[i + 1]``;
3. no occurrence of the n-gram ends at ``i - distance .. i - 1``.

Condition 3 makes every occurrence from condition 2 lie more than ``distance`` positions back, so the context
within ``distance`` holds no copy of the next token. With ``ngram = 1`` the evidence is the current token alone, the
pattern an induction head copies.
"""

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Int


def _previous_equal(keys: list[jax.Array], valid: jax.Array) -> jax.Array:
    """For each position, the largest earlier position with the same key tuple; ``-1`` if none or not ``valid``."""
    length = keys[0].shape[0]
    position = jnp.arange(length)
    keys = [jnp.where(valid, key, -1 - position) for key in keys]  # an invalid position matches nothing
    order = jnp.lexsort([position, *reversed(keys)])
    same = jnp.ones(length, dtype=bool)
    for key in keys:
        sorted_key = key[order]
        same &= jnp.concatenate([jnp.zeros(1, dtype=bool), sorted_key[1:] == sorted_key[:-1]])
    previous_sorted = jnp.where(same, jnp.concatenate([jnp.full(1, -1), order[:-1]]), -1)
    previous = jnp.zeros(length, dtype=order.dtype).at[order].set(previous_sorted)
    return jnp.where(valid, previous, -1)


def _row_mask(tokens: jax.Array, segment_ids: jax.Array, distance: int, ngram: int) -> jax.Array:
    position = jnp.arange(tokens.shape[0])
    starts = jnp.concatenate([jnp.ones(1, dtype=bool), segment_ids[1:] != segment_ids[:-1]])
    document = jnp.cumsum(starts)
    document_start = jax.lax.cummax(jnp.where(starts, position, 0))
    next_token = jnp.concatenate([tokens[1:], jnp.full(1, -1, dtype=tokens.dtype)])
    next_in_document = jnp.concatenate([~starts[1:], jnp.zeros(1, dtype=bool)])
    gram_in_document = position - (ngram - 1) >= document_start
    gram = [jnp.roll(tokens, shift) for shift in range(ngram - 1, -1, -1)]  # tokens[i - ngram + 1], ..., tokens[i]
    previous_gram = _previous_equal([document, *gram], gram_in_document)
    previous_copy = _previous_equal([document, *gram, next_token], gram_in_document & next_in_document)
    local = (previous_gram >= 0) & (previous_gram >= position - distance)
    return next_in_document & (previous_copy >= 0) & ~local


def long_range_copy_mask(
    tokens: Int[Array, "B S"], segment_ids: Int[Array, "B S"], distance: int, ngram: int
) -> Bool[Array, "B S"]:
    """Positions whose next token is a long-range copy (module docstring), in ``O(S log S)`` per row: two
    lexicographic sorts of (document, n-gram[, next token], position) and a predecessor comparison."""
    return jax.vmap(lambda t, s: _row_mask(t, s, distance, ngram))(tokens, segment_ids)
