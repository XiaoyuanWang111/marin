# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The hashed bigram table of ``GrugModelConfig.bigram_sparse_rows`` and its sparse row optimizer.

The table (bf16, replicated) is read as an extra AttnRes source. It is not trained by optax: the forward reads it
through ``stop_gradient`` plus a zeros probe added to the gathered rows, so the train step gets the loss gradient
w.r.t. each token's gathered row (``[B, S, D]``) and never a dense table gradient. The step buffers the rows'
ids and gradients for ``BIGRAM_UPDATE_EVERY`` steps, then sums each touched row's gradients and takes one Adam step
with ``beta1 = 0`` and one float32 second moment per row (lazy: only touched rows update their moment, with a
per-row bias correction from each row's own update count). Untouched rows are never read or written.

With ``SparseBigramUpdate.row_axes`` the table, its second moments and counts are split by rows over those mesh axes
in contiguous blocks instead of replicated (``sharded_row_lookup``, ``apply_row_adam_sharded``): each device fetches
the distinct rows its tokens read from their owners by all-to-all, and at an update sends each distinct row's summed
gradient to its owner, which runs the same row Adam on its block. Only touched rows travel, in fixed-size
``[devices, ceil(tokens per step / devices)]`` exchanges (the update in one round per buffered step, each over a
window of block rows); when some device holds more distinct rows of one window than fit, the exchange runs over
windows of that many block rows instead, so no entry is ever dropped.
"""

import dataclasses
import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from jax.sharding import get_abstract_mesh, reshard
from jax.tree_util import register_dataclass
from jaxtyping import Array, Float, Int

BIGRAM_TABLE_LR_MULT = 10.0
"""The table's LR multiple of the Adam LR schedule (X0009's ``BIGRAM_TABLE_LR_MULT``)."""
BIGRAM_UPDATE_EVERY = 4
"""The table takes one update per this many steps, from the summed row gradients of those steps."""
BIGRAM_UPDATE_STEP_MISMATCH = "train/aux/bigram_update_step_mismatch"
"""Train-step metric under ``GrugModelConfig.bigram_sparse_host_update``: 1 when the step the training loop ran (with
or without the table update) is not the one the state's step count calls for (``is_bigram_update_step``), else 0."""

# Pair-combine multiplier and murmur3 finalizer constants of the (previous, current) bigram hash (X0009's).
_BIGRAM_HASH_PAIR = 0x9E3779B1
_MURMUR_C1 = 0x85EBCA6B
_MURMUR_C2 = 0xC2B2AE35


def bigram_hash_ids(
    token_ids: Int[Array, "B S"], segment_ids: Int[Array, "B S"] | None, num_rows: int
) -> Int[Array, "B S"]:
    """Hash each (previous token, token) pair into ``num_rows`` rows. The previous token at position 0 or in an
    earlier document is the sentinel ``num_rows``."""
    prev = jnp.pad(token_ids[:, :-1], ((0, 0), (1, 0)), constant_values=num_rows)
    if segment_ids is not None:
        other_doc = jnp.pad(segment_ids[:, 1:] != segment_ids[:, :-1], ((0, 0), (1, 0)), constant_values=True)
        prev = jnp.where(other_doc, num_rows, prev)
    x = prev.astype(jnp.uint32) * jnp.uint32(_BIGRAM_HASH_PAIR) + token_ids.astype(jnp.uint32)
    x = (x ^ (x >> 16)) * jnp.uint32(_MURMUR_C1)
    x = (x ^ (x >> 13)) * jnp.uint32(_MURMUR_C2)
    x = x ^ (x >> 16)
    return (x % jnp.uint32(num_rows)).astype(jnp.int32)


@register_dataclass
@dataclasses.dataclass(frozen=True)
class SparseBigramState:
    """The table's optimizer state and the buffered row gradients of the steps since its last update."""

    second_moment: Float[Array, " R"]
    """Each row's float32 Adam second moment: the EMA of the mean squared summed row gradient."""
    count: Int[Array, " R"]
    """Each row's number of updates (its Adam bias-correction step)."""
    pending_ids: Int[Array, "K B S"]
    """The bigram row each token read, for each buffered step."""
    pending_grads: Float[Array, "K B S D"]
    """The loss gradient w.r.t. each token's gathered row, for each buffered step."""


@dataclasses.dataclass(frozen=True)
class SparseBigramUpdate:
    """The table's update rule: Adam (``beta1 = 0``) at ``learning_rate(step)``."""

    learning_rate: Callable[[jax.Array], jax.Array]
    beta2: float
    epsilon: float
    row_axes: tuple[str, ...] | None
    """The mesh axes the table, second moments and counts are split over by rows (``apply_row_adam_sharded``), or
    ``None`` for a replicated table (``apply_row_adam``)."""


def init_sparse_bigram_state(
    num_rows: int, batch_size: int, seq_len: int, dim: int, batch_axes, row_axes: tuple[str, ...] | None
) -> SparseBigramState:
    """Zero moments and counts (split by rows over ``row_axes``, replicated if ``None``) and a zero buffer of
    ``BIGRAM_UPDATE_EVERY`` batch-sharded steps."""
    return SparseBigramState(
        second_moment=reshard(jnp.zeros((num_rows,), jnp.float32), P(row_axes)),
        count=reshard(jnp.zeros((num_rows,), jnp.int32), P(row_axes)),
        pending_ids=reshard(jnp.zeros((BIGRAM_UPDATE_EVERY, batch_size, seq_len), jnp.int32), P(None, batch_axes, None)),
        pending_grads=reshard(
            jnp.zeros((BIGRAM_UPDATE_EVERY, batch_size, seq_len, dim), jnp.float32), P(None, batch_axes, None, None)
        ),
    )


def apply_row_adam(
    table: jax.Array,
    second_moment: jax.Array,
    count: jax.Array,
    ids: Int[Array, " N"],
    grads: Float[Array, "N D"],
    learning_rate: jax.Array,
    beta2: float,
    epsilon: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """One Adam step (``beta1 = 0``) on the rows in ``ids``, each with the sum of its ``grads``.

    ``ids`` and ``grads`` are replicated. Duplicate ids are summed by sorting and a segment sum; each unique row
    then updates its second moment ``v = beta2 v + (1 - beta2) mean(G^2)`` and moves by
    ``-lr G / (sqrt(v / (1 - beta2^c)) + eps)``, ``c`` its own update count. The unused segment slots point past the
    table and are dropped."""
    num_rows = table.shape[0]
    n = ids.shape[0]
    order = jnp.argsort(ids)
    sorted_ids = ids[order]
    starts = jnp.concatenate([jnp.ones((1,), jnp.bool_), sorted_ids[1:] != sorted_ids[:-1]])
    segment = jnp.cumsum(starts.astype(jnp.int32)) - 1
    summed = jax.ops.segment_sum(grads[order].astype(jnp.float32), segment, num_segments=n)
    rows = jnp.full((n,), num_rows, jnp.int32).at[segment].set(sorted_ids)
    return _adam_rows(table, second_moment, count, rows, summed, learning_rate, beta2, epsilon)


def _adam_rows(
    table: jax.Array,
    second_moment: jax.Array,
    count: jax.Array,
    rows: Int[Array, " N"],
    summed: Float[Array, "N D"],
    learning_rate: jax.Array,
    beta2: float,
    epsilon: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``apply_row_adam``'s step on distinct ``rows`` with their summed gradients; rows past the table are dropped."""
    row_count = count.at[rows].get(mode="fill", fill_value=0) + 1
    v = beta2 * second_moment.at[rows].get(mode="fill", fill_value=0.0) + (1.0 - beta2) * jnp.mean(
        jnp.square(summed), axis=-1
    )
    v_hat = v / (1.0 - jnp.power(jnp.float32(beta2), row_count.astype(jnp.float32)))
    step = -learning_rate * summed / (jnp.sqrt(v_hat)[:, None] + epsilon)
    table = table.at[rows].add(step.astype(table.dtype), mode="drop")
    second_moment = second_moment.at[rows].set(v, mode="drop")
    count = count.at[rows].set(row_count, mode="drop")
    return table, second_moment, count


def _unique_rows(ids: Int[Array, " N"], fill: int) -> tuple[Int[Array, " N"], Int[Array, " N"]]:
    """The distinct values of ``ids`` in ascending order, padded with ``fill`` to ``ids``' length, and the index of
    each entry's value among them."""
    order = jnp.argsort(ids)
    sorted_ids = ids[order]
    starts = jnp.concatenate([jnp.ones((1,), jnp.bool_), sorted_ids[1:] != sorted_ids[:-1]])
    segment = jnp.cumsum(starts.astype(jnp.int32)) - 1
    unique = jnp.full(ids.shape, fill, jnp.int32).at[segment].set(sorted_ids)
    return unique, jnp.zeros(ids.shape, jnp.int32).at[order].set(segment)


def _num_shards(axes: tuple[str, ...], num_rows: int) -> int:
    """The number of row blocks over ``axes`` of the current mesh, which must divide ``num_rows``."""
    mesh = get_abstract_mesh()
    num_shards = math.prod(mesh.shape[axis] for axis in axes)
    if num_rows % num_shards:
        raise ValueError(f"bigram table rows ({num_rows}) must divide evenly over {axes} ({num_shards} devices)")
    return num_shards


def _routed_windows(
    unique: Int[Array, " N"],
    num_shards: int,
    shard_rows: int,
    capacity: int,
    rounds: int,
    axes: tuple[str, ...],
    exchange_round: Callable,
    carry,
):
    """Run ``exchange_round(positions, block_rows, carry)`` once per window of block rows, every device in step.

    ``unique`` holds a device's distinct global row ids in ascending order (padded past ``num_shards * shard_rows``).
    For each block (owner) ``p``, ``positions[p]`` lists where this window's ids of block ``p`` sit in ``unique``
    (``len(unique)`` in unused slots) and ``block_rows[p]`` the same ids as rows of the block (``shard_rows`` in
    unused slots), both ``[num_shards, capacity]``. The block splits into ``rounds`` windows when no device holds more
    than ``capacity`` distinct ids of one of them; otherwise into windows of ``capacity`` rows, each holding at most
    ``capacity`` distinct ids. Either way every id goes out in exactly one round, and all devices' ids of a row in
    the same one."""
    first_rows = jnp.arange(num_shards, dtype=jnp.int32) * shard_rows
    wide = -(-shard_rows // rounds)
    window_edges = first_rows[:, None] + jnp.minimum(jnp.arange(rounds + 1, dtype=jnp.int32) * wide, shard_rows)
    most = jax.lax.pmax(jnp.max(jnp.diff(jnp.searchsorted(unique, window_edges), axis=1)), axes)
    width = jnp.where(most <= capacity, wide, capacity)
    slot = jnp.arange(capacity, dtype=jnp.int32)

    def one_round(round_index, carry):
        low = round_index * width
        begin = jnp.searchsorted(unique, first_rows + low)
        end = jnp.searchsorted(unique, first_rows + jnp.minimum(low + width, shard_rows))
        positions = begin[:, None] + slot
        used = positions < end[:, None]
        block_rows = unique.at[positions].get(mode="fill", fill_value=0) - first_rows[:, None]
        positions = jnp.where(used, positions, unique.shape[0])
        return exchange_round(positions, jnp.where(used, block_rows, shard_rows), carry)

    return jax.lax.fori_loop(0, (shard_rows + width - 1) // width, one_round, carry)


def _exchange(x: jax.Array, axes: tuple[str, ...]) -> jax.Array:
    """Send ``x[p]`` to device ``p`` of ``axes``; entry ``p`` of the result is what device ``p`` sent here."""
    return jax.lax.all_to_all(x, axes, 0, 0, tiled=False)


def sharded_row_lookup(table: jax.Array, ids: Int[Array, "B S"], axes: tuple[str, ...]) -> Float[Array, "B S D"]:
    """``table[ids]`` for a table split by rows over ``axes`` in contiguous blocks, ``ids`` batch-sharded over the
    same axes.

    Each device asks each block's owner for its distinct rows (``_routed_windows``) and receives them back by a second
    all-to-all, so per device it holds one block and moves ``[devices, ceil(tokens / devices)]`` ids and rows per
    round, never a table-sized array."""
    num_rows, dim = table.shape
    num_shards = _num_shards(axes, num_rows)
    shard_rows = num_rows // num_shards

    def lookup(block: jax.Array, ids: jax.Array) -> jax.Array:
        unique, inverse = _unique_rows(ids.reshape(-1), num_rows)
        capacity = -(-unique.shape[0] // num_shards)

        def exchange_round(positions, block_rows, rows):
            asked = _exchange(block_rows, axes)
            served = block.at[asked].get(mode="fill", fill_value=0)
            received = _exchange(served, axes)
            return rows.at[positions.reshape(-1)].set(received.reshape(-1, dim), mode="drop")

        rows = jax.lax.pcast(jnp.zeros((unique.shape[0], dim), block.dtype), axes, to="varying")
        rows = _routed_windows(unique, num_shards, shard_rows, capacity, 1, axes, exchange_round, rows)
        return rows[inverse].reshape(*ids.shape, dim)

    return jax.shard_map(
        lookup,
        mesh=get_abstract_mesh(),
        in_specs=(P(axes, None), P(axes, None)),
        out_specs=P(axes, None, None),
    )(table, reshard(ids, P(axes, None)))


def apply_row_adam_sharded(
    table: jax.Array,
    second_moment: jax.Array,
    count: jax.Array,
    ids: Int[Array, "K B S"],
    grads: Float[Array, "K B S D"],
    learning_rate: jax.Array,
    beta2: float,
    epsilon: float,
    axes: tuple[str, ...],
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``apply_row_adam`` on a table, second moments and counts split by rows over ``axes`` in contiguous blocks,
    from ``ids`` and ``grads`` batch-sharded over the same axes (dimension 1).

    Each device sums its entries per distinct row in float32 and sends each sum to the row's owner, one window of
    block rows per round and per buffered step (``_routed_windows``); each owner sums what it received per row and
    takes ``apply_row_adam``'s step on its block. A row's entries from all devices arrive in one round, so each
    touched row takes one step. Equal to ``apply_row_adam`` on the gathered entries up to float32 summation order."""
    num_rows, dim = table.shape
    num_shards = _num_shards(axes, num_rows)
    shard_rows = num_rows // num_shards

    def update(block, block_moment, block_count, ids, grads, learning_rate):
        unique, inverse = _unique_rows(ids.reshape(-1), num_rows)
        # One step's worth of slots per round, over one window of block rows per buffered step.
        rounds = ids.shape[0]
        capacity = -(-unique.shape[0] // (num_shards * rounds))
        slots = num_shards * capacity

        def exchange_round(positions, block_rows, carry):
            block, block_moment, block_count = carry
            # Each entry adds straight into its row's send slot; rows outside this window go out in their own round.
            slot_of_unique = jnp.full(unique.shape, slots, jnp.int32)
            slot_of_unique = slot_of_unique.at[positions.reshape(-1)].set(
                jnp.arange(slots, dtype=jnp.int32), mode="drop"
            )
            # Flattened here, not once before the loop: that made the compiled step keep a second copy of the buffer.
            entries = grads.reshape(-1, dim).astype(jnp.float32)
            sent = jax.ops.segment_sum(entries, slot_of_unique[inverse], num_segments=slots)
            received_rows = _exchange(block_rows, axes).reshape(-1)
            received = _exchange(sent.reshape(num_shards, capacity, dim), axes).reshape(-1, dim)
            # Several devices may send the same row: sum them, then step each distinct row once.
            rows, entry_row = _unique_rows(received_rows, shard_rows)
            summed = jax.ops.segment_sum(received, entry_row, num_segments=slots)
            return _adam_rows(block, block_moment, block_count, rows, summed, learning_rate, beta2, epsilon)

        carry = (block, block_moment, block_count)
        return _routed_windows(unique, num_shards, shard_rows, capacity, rounds, axes, exchange_round, carry)

    return jax.shard_map(
        update,
        mesh=get_abstract_mesh(),
        in_specs=(P(axes, None), P(axes), P(axes), P(None, axes, None), P(None, axes, None, None), P()),
        out_specs=(P(axes, None), P(axes), P(axes)),
    )(table, second_moment, count, ids, grads, learning_rate)


def sparse_bigram_step(
    table: jax.Array,
    state: SparseBigramState,
    step: jax.Array,
    ids: Int[Array, "B S"],
    row_grads: Float[Array, "B S D"],
    update: SparseBigramUpdate,
    apply_update: bool | None = None,
) -> tuple[jax.Array, SparseBigramState]:
    """Buffer this step's ``ids`` and ``row_grads``; on every ``BIGRAM_UPDATE_EVERY``-th step, apply the buffer to the
    table (``apply_row_adam``, all ranks' tokens gathered so every replica applies the same update; with
    ``update.row_axes``, ``apply_row_adam_sharded``, each row's gradients sent to its owner).

    ``apply_update`` says at trace time whether this is such a step (``is_bigram_update_step``), so the step holds no
    conditional around the cross-device gather; ``None`` decides inside the step from ``step``."""
    slot = step % BIGRAM_UPDATE_EVERY
    pending_ids = state.pending_ids.at[slot].set(ids.astype(jnp.int32))
    pending_grads = state.pending_grads.at[slot].set(row_grads.astype(jnp.float32))

    def apply(operands):
        table, second_moment, count = operands
        if update.row_axes is not None:
            return apply_row_adam_sharded(
                table,
                second_moment,
                count,
                pending_ids,
                pending_grads,
                update.learning_rate(step),
                update.beta2,
                update.epsilon,
                update.row_axes,
            )
        flat_ids = reshard(pending_ids, P(None, None, None)).reshape(-1)
        flat_grads = reshard(pending_grads, P(None, None, None, None)).reshape(-1, pending_grads.shape[-1])
        return apply_row_adam(
            table,
            second_moment,
            count,
            flat_ids,
            flat_grads,
            update.learning_rate(step),
            update.beta2,
            update.epsilon,
        )

    operands = (table, state.second_moment, state.count)
    if apply_update is None:
        operands = jax.lax.cond(slot == BIGRAM_UPDATE_EVERY - 1, apply, lambda operands: operands, operands)
    elif apply_update:
        operands = apply(operands)
    table, second_moment, count = operands
    return table, SparseBigramState(
        second_moment=second_moment, count=count, pending_ids=pending_ids, pending_grads=pending_grads
    )


def is_bigram_update_step(step: int) -> bool:
    """Whether the train step at ``step`` applies the buffer (``sparse_bigram_step``'s ``apply_update``)."""
    return step % BIGRAM_UPDATE_EVERY == BIGRAM_UPDATE_EVERY - 1
