# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fast_track ``bigram_sparse_rows``: a hashed (previous, current) token-pair table read as an extra AttnRes
source and trained by the train step's sparse row Adam (``sparse_bigram``), never by optax."""

import dataclasses
import itertools
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jmp
import numpy as np
import optax
import pytest
from jax.sharding import AxisType, Mesh, reshard
from jax.sharding import PartitionSpec as P
from levanter.callbacks.watch import WatchConfig
from levanter.data.text.examples import GrugLmExample
from levanter.grug.attention import AttentionMask
from levanter.testing.cpu_devices import run_on_cpu_devices
from levanter.trainer import TrainerConfig

from experiments.grug.fast_track.model import GrugModelConfig
from experiments.grug.fast_track.optimizer import GrugMoeMuonHConfig
from experiments.grug.fast_track.sparse_bigram import (
    BIGRAM_UPDATE_EVERY,
    BIGRAM_UPDATE_STEP_MISMATCH,
    SparseBigramUpdate,
    apply_row_adam,
    bigram_hash_ids,
    init_sparse_bigram_state,
    is_bigram_update_step,
    sharded_row_lookup,
    sparse_bigram_step,
)
from experiments.grug.fast_track.train import (
    GrugRunConfig,
    GrugTrainerConfig,
    _build_train_steps,
    _compile_train_steps,
    _flat_train_step,
    _make_train_step,
    _train_step_at,
    initial_state,
)

_SEQ = 32
_BATCH = 2
_ROWS = 256
_LR = 0.1
_BETA2 = 0.95
_EPS = 1e-8
_MP = jmp.get_policy("params=float32,compute=bfloat16,output=bfloat16")


def _config() -> GrugModelConfig:
    return GrugModelConfig(
        vocab_size=64,
        hidden_dim=32,
        intermediate_dim=16,
        shared_expert_intermediate_dim=16,
        num_shared_experts=1,
        num_experts=8,
        num_experts_per_token=2,
        latent_dim=16,
        num_layers=2,
        num_heads=2,
        num_kv_heads=1,
        local_kv_heads=1,
        global_kv_heads=1,
        head_dim=16,
        max_seq_len=_SEQ,
        sliding_window=_SEQ,
        global_every=2,
        capacity_factor=8.0,
        pooled_transport_capacity_factor=8.0,
        initializer_std=0.5,
        attn_res=True,
        bigram_sparse_rows=_ROWS,
    )


def _run_config(**model_settings) -> GrugRunConfig:
    return GrugRunConfig(
        model=dataclasses.replace(_config(), **model_settings),
        data=None,
        resources=None,
        optimizer=GrugMoeMuonHConfig(),
        trainer=GrugTrainerConfig(
            trainer=TrainerConfig(
                num_train_steps=100,
                train_batch_size=_BATCH,
                mp=_MP,
                watch=WatchConfig(interval=0),
                use_explicit_mesh_axes=True,
            )
        ),
    )


def _mesh() -> Mesh:
    return Mesh(
        np.array(jax.devices()[:1], dtype=object).reshape((1, 1, 1, 1)),
        ("replica_dcn", "data", "expert", "model"),
        axis_types=(AxisType.Explicit,) * 4,
    )


def _reference_row_adam(table, v, count, ids, grads):
    """Numpy lazy Adam (beta1 = 0) on the summed gradient of each row in ``ids``."""
    table, v, count = table.copy(), v.copy(), count.copy()
    summed = {}
    for i, g in zip(ids, grads, strict=True):
        summed[int(i)] = summed.get(int(i), 0.0) + g
    for row, g in summed.items():
        count[row] += 1
        v[row] = _BETA2 * v[row] + (1 - _BETA2) * np.mean(g * g)
        v_hat = v[row] / (1 - _BETA2 ** count[row])
        table[row] -= _LR * g / (np.sqrt(v_hat) + _EPS)
    return table, v, count


def test_bigram_ids_read_the_previous_token_within_a_document():
    tokens = jnp.array([[5, 7, 7, 9, 5, 7]])
    segments = jnp.array([[0, 0, 0, 0, 1, 1]])
    ids = np.asarray(bigram_hash_ids(tokens, segments, _ROWS))

    assert ((ids >= 0) & (ids < _ROWS)).all()
    # (5, 7) at positions 1 and 5; the document starts (positions 0 and 4) both read the sentinel before 5.
    assert ids[0, 1] == ids[0, 5]
    assert ids[0, 0] == ids[0, 4]
    assert ids[0, 1] != ids[0, 2]


def test_row_adam_sums_duplicate_rows_and_bias_corrects_each_row_by_its_own_count():
    rng = np.random.default_rng(0)
    table = rng.normal(size=(8, 4)).astype(np.float32)
    v = np.zeros(8, np.float32)
    count = np.zeros(8, np.int32)
    with jax.set_mesh(_mesh()):
        state = (jnp.asarray(table), jnp.asarray(v), jnp.asarray(count))
        want = (table, v, count)
        # Row 3 repeats within a call and again in the second call; rows 0, 2, 4, 6, 7 are never touched.
        for ids in (np.array([3, 1, 3, 5]), np.array([3, 3, 3, 5])):
            grads = rng.normal(size=(len(ids), 4)).astype(np.float32)
            state = apply_row_adam(*state, jnp.asarray(ids), jnp.asarray(grads), jnp.float32(_LR), _BETA2, _EPS)
            want = _reference_row_adam(*want, ids, grads)

    for got, expected in zip(state, want, strict=True):
        np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(state[2]), [0, 1, 0, 2, 0, 2, 0, 0])


def test_train_step_updates_only_the_touched_rows_once_every_few_steps():
    cfg = _config()
    tx = optax.set_to_zero()
    mp = jmp.get_policy("params=float32,compute=float32,output=float32")
    update = SparseBigramUpdate(learning_rate=lambda step: jnp.float32(_LR), beta2=_BETA2, epsilon=_EPS, row_axes=None)
    step = eqx.filter_jit(_make_train_step(tx, mp, z_loss_weight=1e-4, sparse_bigram=update))
    tokens = jax.random.randint(jax.random.key(1), (_BATCH, _SEQ), 0, cfg.vocab_size)
    segment_ids = jnp.asarray(np.repeat([0, 1], [_SEQ // 2, _SEQ // 2])[None].repeat(_BATCH, 0), jnp.int32)
    with jax.set_mesh(_mesh()):
        batch = GrugLmExample(
            tokens=tokens,
            loss_weight=jnp.ones(tokens.shape, jnp.float32),
            attn_mask=AttentionMask(is_causal=True, segment_ids=(segment_ids, segment_ids)),
        )
        state = initial_state(cfg, optimizer=tx, mp=mp, key=jax.random.key(0), batch_shape=(_BATCH, _SEQ))
        assert state.params.bigram_embed.dtype == jnp.bfloat16
        tables = [np.asarray(state.params.bigram_embed, np.float32)]
        for i in range(BIGRAM_UPDATE_EVERY + 1):
            state, metrics, _ = step(state, batch)
            assert np.isfinite(float(metrics["train/loss"]))
            tables.append(np.asarray(state.params.bigram_embed, np.float32))
            if i == BIGRAM_UPDATE_EVERY - 1:
                # The buffer the update step applied, before the next step overwrites its first slot.
                pending_ids = np.asarray(state.sparse_bigram.pending_ids).reshape(-1)
                pending_grads = np.asarray(state.sparse_bigram.pending_grads).reshape(len(pending_ids), -1)
        ids = np.asarray(bigram_hash_ids(tokens, segment_ids, _ROWS))
        count = np.asarray(state.sparse_bigram.count)

    # The steps before the last of each group of BIGRAM_UPDATE_EVERY buffer; the last applies the buffer.
    for before, after in itertools.pairwise(tables[:BIGRAM_UPDATE_EVERY]):
        np.testing.assert_array_equal(after, before)
    np.testing.assert_array_equal(tables[-1], tables[-2])
    touched = np.zeros(_ROWS, bool)
    touched[ids.ravel()] = True
    moved = np.abs(tables[BIGRAM_UPDATE_EVERY] - tables[0]).max(axis=-1) > 0
    np.testing.assert_array_equal(moved, touched)
    np.testing.assert_array_equal(count, touched.astype(np.int32))

    # The applied update is the summed row Adam step of the buffered gradients (up to the bf16 table's rounding).
    assert np.abs(pending_grads).max() > 0
    np.testing.assert_array_equal(np.sort(pending_ids[: ids.size]), np.sort(ids.ravel()))
    want, _, _ = _reference_row_adam(
        tables[0], np.zeros(_ROWS, np.float32), np.zeros(_ROWS, np.int32), pending_ids, pending_grads
    )
    np.testing.assert_allclose(tables[BIGRAM_UPDATE_EVERY], want, atol=2e-2)


def test_steps_chosen_by_the_host_step_match_the_traced_choice_from_a_step_inside_a_group():
    traced_config = _run_config()
    host_config = _run_config(bigram_sparse_host_update=True)
    cfg = traced_config.model
    optimizer = optax.sgd(1e-2)
    segment_ids = jnp.asarray(np.repeat([0, 1], [_SEQ // 2, _SEQ // 2])[None].repeat(_BATCH, 0), jnp.int32)
    updates = 3

    def batch_at(i: int) -> GrugLmExample:
        tokens = jax.random.randint(jax.random.key(100 + i), (_BATCH, _SEQ), 0, cfg.vocab_size)
        return GrugLmExample(
            tokens=tokens,
            loss_weight=jnp.ones(tokens.shape, jnp.float32),
            attn_mask=AttentionMask(is_causal=True, segment_ids=(segment_ids, segment_ids)),
        )

    def flat_steps(config: GrugRunConfig, treedef) -> dict:
        return {key: _flat_train_step(fn, treedef) for key, fn in _build_train_steps(config, optimizer).items()}

    start = BIGRAM_UPDATE_EVERY + 1
    with jax.set_mesh(_mesh()):
        state = initial_state(cfg, optimizer=optimizer, mp=_MP, key=jax.random.key(0), batch_shape=(_BATCH, _SEQ))
        leaves, treedef = jax.tree.flatten(state)
        traced = flat_steps(traced_config, treedef)
        assert list(traced) == [False]
        for i in range(start):
            leaves, _, _ = _train_step_at(traced, i)(leaves, batch_at(i))
        resumed = [np.asarray(leaf) for leaf in leaves]
        shardings = [leaf.sharding for leaf in leaves]
        table_index = [np.shape(leaf) == (_ROWS, cfg.hidden_dim) for leaf in resumed].index(True)
        want = []
        for i in range(start, start + updates * BIGRAM_UPDATE_EVERY):
            leaves, metrics, _ = _train_step_at(traced, i)(leaves, batch_at(i))
            assert BIGRAM_UPDATE_STEP_MISMATCH not in metrics
            want.append(([np.asarray(leaf) for leaf in leaves], float(metrics["train/loss"])))

        leaves = [jax.device_put(leaf, sharding) for leaf, sharding in zip(resumed, shardings, strict=True)]
        host_step = int(jax.tree.unflatten(treedef, leaves).step)
        assert host_step == start
        steps = flat_steps(host_config, treedef)
        assert list(steps) == [False, True]
        steps = _compile_train_steps(steps, leaves, batch_at(host_step))
        chosen = []
        table = resumed[table_index]
        tables_moved = []
        for want_leaves, want_loss in want:
            step = _train_step_at(steps, host_step)
            chosen.append(step is steps[True])
            leaves, metrics, _ = step(leaves, batch_at(host_step))
            host_step += 1
            assert float(metrics["train/loss"]) == want_loss
            assert int(metrics[BIGRAM_UPDATE_STEP_MISMATCH]) == 0
            for got, expected in zip(leaves, want_leaves, strict=True):
                assert got.dtype == expected.dtype
                np.testing.assert_array_equal(np.asarray(got), expected)
            tables_moved.append(bool((want_leaves[table_index] != table).any()))
            table = want_leaves[table_index]
        # A step that is not the one the state's step count calls for says so.
        wrong_step = steps[not is_bigram_update_step(host_step)]
        _, metrics, _ = wrong_step(leaves, batch_at(host_step))
        assert int(metrics[BIGRAM_UPDATE_STEP_MISMATCH]) == 1

    assert chosen == [is_bigram_update_step(start + i) for i in range(len(chosen))]
    assert sum(chosen) == updates
    # The table moves on the update steps and on no other.
    assert tables_moved == chosen


_FOUR_DEVICE_SCRIPT = """
import itertools

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import AxisType
from jax.sharding import PartitionSpec as P
from jax.sharding import reshard

from experiments.grug.fast_track.sparse_bigram import (
    BIGRAM_UPDATE_EVERY,
    SparseBigramUpdate,
    bigram_hash_ids,
    init_sparse_bigram_state,
    is_bigram_update_step,
    sparse_bigram_step,
)

ROWS, BATCH, SEQ, DIM, DEVICES = 64, 8, 16, 8, 4
UPDATES = 3
STEPS = UPDATES * BIGRAM_UPDATE_EVERY + 2
RESUME_AT = BIGRAM_UPDATE_EVERY + 2  # inside a group, with gradients of two steps stored


def inputs(i):
    # Few distinct tokens, so most rows are read many times and on several devices; odd steps read only two
    # tokens' rows, so some rows are read in only some steps of a group. Each sequence holds two documents.
    tokens = jax.random.randint(jax.random.key(i), (BATCH, SEQ), 0, 2 if i % 2 else 12)
    segments = jnp.asarray(np.repeat([0, 1], SEQ // 2)[None].repeat(BATCH, 0), jnp.int32)
    grads = jax.random.normal(jax.random.key(1000 + i), (BATCH, SEQ, DIM))
    return bigram_hash_ids(tokens, segments, ROWS), grads


def train(host, resume):
    update = SparseBigramUpdate(learning_rate=lambda step: jnp.float32(0.1), beta2=0.95, epsilon=1e-8, row_axes=None)
    steps = {
        apply: jax.jit(lambda t, s, n, i, g, apply=apply: sparse_bigram_step(t, s, n, i, g, update, apply))
        for apply in ((False, True) if host else (None,))
    }
    table = (jax.random.normal(jax.random.key(7), (ROWS, DIM)) * 0.5).astype(jnp.bfloat16)
    carry = (reshard(table, P(None, None)), init_sparse_bigram_state(ROWS, BATCH, SEQ, DIM, "data", None))
    for n in range(STEPS):
        if resume and n == RESUME_AT:
            leaves, treedef = jax.tree.flatten(carry)
            saved = [(np.asarray(leaf), leaf.sharding) for leaf in leaves]
            carry = jax.tree.unflatten(treedef, [jax.device_put(value, sharding) for value, sharding in saved])
        ids, grads = inputs(n)
        step = steps[is_bigram_update_step(n) if host else None]
        carry = step(*carry, jnp.int32(n), reshard(ids, P("data", None)), reshard(grads, P("data", None, None)))
    table, state = carry
    return np.asarray(table, np.float32), np.asarray(state.second_moment), np.asarray(state.count)


assert len(jax.devices()) >= DEVICES
with jax.set_mesh(jax.make_mesh((DEVICES,), ("data",), axis_types=(AxisType.Explicit,))):
    want = train(host=False, resume=False)
    # Some rows took every update, some fewer, some none.
    assert set(want[2]) == set(range(UPDATES + 1))
    # Where the update is placed (traced from the step, or by the host) and a save and restore inside a group
    # change nothing.
    for host, resume in itertools.product((False, True), (False, True)):
        for got, expected in zip(train(host, resume), want, strict=True):
            np.testing.assert_array_equal(got, expected)
"""


def test_the_host_placed_update_matches_the_traced_one_across_four_devices_and_a_restore_inside_a_group():
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_FOUR_DEVICE_SCRIPT)],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_the_optimizer_leaves_the_table_to_the_train_step():
    with jax.set_mesh(_mesh()):
        state = initial_state(
            _config(),
            optimizer=optax.set_to_zero(),
            mp=jmp.get_policy("params=float32,compute=float32,output=float32"),
            key=jax.random.key(0),
            batch_shape=(1, 8),
        )
    labels = GrugMoeMuonHConfig().create_mask(eqx.filter(state.params, eqx.is_array))
    assert labels.bigram_embed == "bigram_sparse"
    assert labels.bigram_norm.weight == "adam"


# The row-sharded table (``bigram_sparse_row_sharded``) on eight CPU devices, one sequence per device. Per round, each
# device sends each block at most ceil(tokens per step / devices) ids or row gradients, over the whole block for a
# lookup and over a quarter of it (one window per buffered step) for an update; a device with more distinct rows of
# one window than that takes the narrow windowed rounds.
_DEVICES = 8
_SHARD_AXES = ("data",)
_SHARD_BATCH, _SHARD_SEQ, _SHARD_DIM = _DEVICES, 16, 8
_BLOCK = _ROWS // _DEVICES
_CAPACITY = -(-_SHARD_SEQ // _DEVICES)
_LOOKUP_WINDOW = _BLOCK
_UPDATE_WINDOW = _BLOCK // BIGRAM_UPDATE_EVERY


def _id_batches() -> dict[str, np.ndarray]:
    """Row ids ``[_SHARD_BATCH, _SHARD_SEQ]`` of several shapes, by name."""
    rng = np.random.default_rng(0)
    edges = np.array([block * _BLOCK + offset for block in range(_DEVICES) for offset in (0, _BLOCK - 1)])
    # Four tokens: few distinct pairs, read many times on every device; each document start reads the sentinel.
    tokens = rng.integers(0, 4, (_SHARD_BATCH, _SHARD_SEQ))
    segments = np.repeat([0, 1], _SHARD_SEQ // 2)[None].repeat(_SHARD_BATCH, 0)
    # Every device reads 12 distinct rows of block 3, and one of them 4 more times.
    spread = 3 * _BLOCK + rng.permuted(np.tile(np.arange(_BLOCK), (_SHARD_BATCH, 1)), axis=1)[:, : _SHARD_SEQ - 4]
    # Every device reads every row of one half of block 5, in its own order: every window of rows is full.
    halves = [
        5 * _BLOCK + rng.permuted(np.tile(np.arange(_SHARD_SEQ) + half * _SHARD_SEQ, (_SHARD_BATCH, 1)), axis=1)
        for half in (0, 1)
    ]
    return {
        "uniform": rng.integers(0, _ROWS, (_SHARD_BATCH, _SHARD_SEQ)),
        "block edges": rng.choice(edges, (_SHARD_BATCH, _SHARD_SEQ)),
        "three rows on every device": rng.choice([9, 20, _ROWS - 1], (_SHARD_BATCH, _SHARD_SEQ)),
        # Crowds one window of block 2 and leaves the rest of the block empty.
        "three neighbouring rows": rng.choice(2 * _BLOCK + np.arange(1, 4), (_SHARD_BATCH, _SHARD_SEQ)),
        "hashed pairs": np.asarray(bigram_hash_ids(jnp.asarray(tokens), jnp.asarray(segments), _ROWS)),
        "skewed into one block": np.concatenate([spread, np.repeat(spread[:, :1], 4, axis=1)], axis=1),
        "first half of a block": halves[0],
        "second half of a block": halves[1],
    }


# One cycle whose rows fit the update's usual windows, three that need the narrow windowed rounds.
_SCHEDULE = (
    ("block edges", "three rows on every device", "block edges", "three rows on every device"),
    ("uniform", "skewed into one block", "hashed pairs", "uniform"),
    ("first half of a block", "uniform", "second half of a block", "skewed into one block"),
    ("three neighbouring rows", "block edges", "three neighbouring rows", "block edges"),
)


def _most_rows_of_one_window(id_arrays: list[np.ndarray], width: int) -> int:
    """The most distinct rows of one ``width``-row window of a block that one device reads in ``id_arrays`` (device d
    holds sequence d)."""
    per_device = np.concatenate([ids.reshape(_SHARD_BATCH, -1) for ids in id_arrays], axis=1)
    windows = [(np.unique(rows) // _BLOCK) * _BLOCK + (np.unique(rows) % _BLOCK) // width for rows in per_device]
    return max(np.unique(window, return_counts=True)[1].max() for window in windows)


def _normal_grads(n: int) -> jax.Array:
    return jax.random.normal(jax.random.key(1000 + n), (_SHARD_BATCH, _SHARD_SEQ, _SHARD_DIM))


def _integer_grads(n: int) -> jax.Array:
    # Row sums of these stay small integers, exact in float32 in any summation order.
    return jnp.asarray(np.random.default_rng(n).integers(-2, 3, (_SHARD_BATCH, _SHARD_SEQ, _SHARD_DIM)), jnp.float32)


def _positive_grads(n: int) -> jax.Array:
    return jnp.asarray(np.random.default_rng(n).integers(1, 3, (_SHARD_BATCH, _SHARD_SEQ, _SHARD_DIM)), jnp.float32)


def _shard_table() -> jax.Array:
    return (jax.random.normal(jax.random.key(7), (_ROWS, _SHARD_DIM)) * 0.5).astype(jnp.bfloat16)


def _train_table(row_axes, grads_at, host_placed=False, schedule=_SCHEDULE) -> tuple[np.ndarray, ...]:
    """Table, second moments and counts after ``sparse_bigram_step`` over ``schedule``'s id batches."""
    update = SparseBigramUpdate(
        learning_rate=lambda step: jnp.float32(_LR), beta2=_BETA2, epsilon=_EPS, row_axes=row_axes
    )
    steps = {
        apply: jax.jit(lambda t, s, n, i, g, apply=apply: sparse_bigram_step(t, s, n, i, g, update, apply))
        for apply in (False, True, None)
    }
    state = init_sparse_bigram_state(_ROWS, _SHARD_BATCH, _SHARD_SEQ, _SHARD_DIM, _SHARD_AXES, row_axes)
    carry = (reshard(_shard_table(), P(row_axes, None)), state)
    batches = _id_batches()
    for n, name in enumerate(itertools.chain(*schedule)):
        step = steps[is_bigram_update_step(n) if host_placed else None]
        ids = reshard(jnp.asarray(batches[name], jnp.int32), P(_SHARD_AXES, None))
        carry = step(*carry, jnp.int32(n), ids, reshard(grads_at(n), P(_SHARD_AXES, None, None)))
    table, state = carry
    if row_axes is not None:
        assert table.sharding.shard_shape(table.shape) == (_BLOCK, _SHARD_DIM)
        assert state.second_moment.sharding.shard_shape(state.second_moment.shape) == (_BLOCK,)
    return np.asarray(table, np.float32), np.asarray(state.second_moment), np.asarray(state.count)


def _eight_device_mesh() -> Mesh:
    return jax.make_mesh((_DEVICES,), ("data",), axis_types=(AxisType.Explicit,))


def _bf16_ulp(x: np.ndarray) -> np.ndarray:
    """The spacing of bf16 values at ``|x|`` (0 at 0)."""
    with np.errstate(divide="ignore"):
        return 2.0 ** (np.floor(np.log2(np.abs(x))) - 7)


def check_row_sharded_lookup():
    windowed = []
    with jax.set_mesh(_eight_device_mesh()):
        table = (jax.random.normal(jax.random.key(7), (_ROWS, _SHARD_DIM)) + 4.0).astype(jnp.bfloat16)
        lookup = jax.jit(lambda t, i: sharded_row_lookup(t, i, _SHARD_AXES))
        sharded = reshard(table, P(_SHARD_AXES, None))
        for name, ids in _id_batches().items():
            got = np.asarray(lookup(sharded, reshard(jnp.asarray(ids, jnp.int32), P(_SHARD_AXES, None))))
            want = np.asarray(table)[ids]
            np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16), err_msg=name)
            windowed.append(_most_rows_of_one_window([ids], _LOOKUP_WINDOW) > _CAPACITY)
    assert any(windowed) and not all(windowed)


def check_row_sharded_update_close():
    with jax.set_mesh(_eight_device_mesh()):
        want = _train_table(None, _normal_grads)
        got = _train_table(_SHARD_AXES, _normal_grads)
    np.testing.assert_array_equal(got[2], want[2])
    # Some rows took every update, some fewer, some none.
    assert want[2].min() == 0 and want[2].max() == len(_SCHEDULE) and len(set(want[2])) > 2
    # Float32 summation order only.
    np.testing.assert_allclose(got[1], want[1], rtol=1e-6, atol=0)
    # A step that differs in its last float32 bit can round to the neighbouring bf16 value: one bf16 ulp per update.
    assert (np.abs(got[0] - want[0]) <= len(_SCHEDULE) * _bf16_ulp(want[0])).all()


def check_row_sharded_update_exact():
    batches = _id_batches()
    fits = [_most_rows_of_one_window([batches[n] for n in cycle], _UPDATE_WINDOW) <= _CAPACITY for cycle in _SCHEDULE]
    assert fits == [True, False, False, False]
    with jax.set_mesh(_eight_device_mesh()):
        want = _train_table(None, _integer_grads)
        for host_placed in (False, True):
            got = _train_table(_SHARD_AXES, _integer_grads, host_placed=host_placed)
            for got_part, want_part in zip(got, want, strict=True):
                np.testing.assert_array_equal(got_part, want_part)


def check_row_sharded_update_keeps_every_entry():
    # Every device reads all rows of one block: the row gradients go out in the windowed rounds, every window full.
    # The gradients are positive integers, so leaving out any entry would lower its row's summed gradient.
    cycle = ("first half of a block", "skewed into one block", "second half of a block", "uniform")
    batches = _id_batches()
    assert _most_rows_of_one_window([batches[name] for name in cycle], _UPDATE_WINDOW) > _CAPACITY
    with jax.set_mesh(_eight_device_mesh()):
        table, second_moment, count = _train_table(_SHARD_AXES, _positive_grads, schedule=(cycle,))
        ids = np.concatenate([batches[name].reshape(-1) for name in cycle])
        grads = np.concatenate([np.asarray(_positive_grads(n)).reshape(-1, _SHARD_DIM) for n in range(len(cycle))])
        start = np.asarray(_shard_table(), np.float32)
    want = _reference_row_adam(start, np.zeros(_ROWS, np.float32), np.zeros(_ROWS, np.int32), ids, grads)
    np.testing.assert_array_equal(count, want[2])
    np.testing.assert_allclose(second_moment, want[1], rtol=1e-6, atol=0)
    # The float32 step is rounded to bf16, then its sum with the bf16 row: within half a bf16 ulp of each.
    bound = (_bf16_ulp(want[0] - start) + _bf16_ulp(np.maximum(np.abs(want[0]), np.abs(table)))) / 2
    assert (np.abs(table - want[0]) <= bound).all()


def check_row_sharded_train_step():
    mesh = Mesh(
        np.array(jax.devices()[:_DEVICES], dtype=object).reshape((1, _DEVICES, 1, 1)),
        ("replica_dcn", "data", "expert", "model"),
        axis_types=(AxisType.Explicit,) * 4,
    )
    batch_size, steps = _DEVICES, BIGRAM_UPDATE_EVERY + 1
    segment_ids = jnp.asarray(np.repeat([0, 1], [_SEQ // 2, _SEQ // 2])[None].repeat(batch_size, 0), jnp.int32)

    def train(cfg: GrugModelConfig) -> tuple:
        tx = optax.adam(1e-3)
        mp = jmp.get_policy("params=float32,compute=float32,output=float32")
        update = SparseBigramUpdate(
            learning_rate=lambda step: jnp.float32(_LR), beta2=_BETA2, epsilon=_EPS, row_axes=cfg.bigram_row_axes
        )
        step = eqx.filter_jit(_make_train_step(tx, mp, z_loss_weight=1e-4, sparse_bigram=update))
        state = initial_state(cfg, optimizer=tx, mp=mp, key=jax.random.key(0), batch_shape=(batch_size, _SEQ))
        rows_per_device = state.params.bigram_embed.sharding.shard_shape(state.params.bigram_embed.shape)[0]
        losses = []
        for i in range(steps):
            tokens = jax.random.randint(jax.random.key(100 + i), (batch_size, _SEQ), 0, cfg.vocab_size)
            batch = GrugLmExample(
                tokens=tokens,
                loss_weight=jnp.ones(tokens.shape, jnp.float32),
                attn_mask=AttentionMask(is_causal=True, segment_ids=(segment_ids, segment_ids)),
            )
            state, metrics, _ = step(state, batch)
            losses.append(float(metrics["train/loss"]))
        table = np.asarray(state.params.bigram_embed, np.float32)
        sparse = state.sparse_bigram
        return rows_per_device, np.array(losses), table, np.asarray(sparse.second_moment), np.asarray(sparse.count)

    with jax.set_mesh(mesh):
        want = train(_config())
        got = train(dataclasses.replace(_config(), bigram_sparse_row_sharded=True))

    assert want[0] == _ROWS and got[0] == _ROWS // _DEVICES
    # Before the update both read the same table, and the sharded lookup returns the same rows bit for bit.
    np.testing.assert_array_equal(got[1][:BIGRAM_UPDATE_EVERY], want[1][:BIGRAM_UPDATE_EVERY])
    # After it, a row whose float32 step rounds to the neighbouring bf16 value may differ by one bf16 ulp.
    np.testing.assert_allclose(got[1], want[1], rtol=1e-5)
    assert (np.abs(got[2] - want[2]) <= _bf16_ulp(want[2])).all()
    np.testing.assert_allclose(got[3], want[3], rtol=1e-6, atol=0)
    np.testing.assert_array_equal(got[4], want[4])
    assert want[4].max() == 1


def _run_on_eight_devices(check: str) -> None:
    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        f"import test_fast_track_bigram_sparse_rows as t; t.{check}()",
        device_count=_DEVICES,
    )


def test_row_sharded_lookup_returns_the_replicated_rows_bitwise_on_eight_devices():
    _run_on_eight_devices("check_row_sharded_lookup")


def test_row_sharded_update_matches_the_replicated_update_up_to_float32_summation_order():
    _run_on_eight_devices("check_row_sharded_update_close")


def test_row_sharded_update_is_bitwise_equal_when_row_sums_are_exact_traced_or_host_placed():
    _run_on_eight_devices("check_row_sharded_update_exact")


def test_row_sharded_update_keeps_every_entry_when_one_block_overflows_the_exchange():
    _run_on_eight_devices("check_row_sharded_update_keeps_every_entry")


# Compiles the model twice in a fresh interpreter: about 30 s alone, close to the default limit under parallel load.
@pytest.mark.timeout(180)
def test_train_step_with_a_row_sharded_table_matches_the_replicated_table_on_eight_devices():
    _run_on_eight_devices("check_row_sharded_train_step")
