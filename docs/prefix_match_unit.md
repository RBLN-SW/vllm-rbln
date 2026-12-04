# Prefix Cache Hits Below the Block

Upstream vLLM prefix caching hits at the granularity of fully filled blocks.
RBLN uses large KV cache blocks (1k–4k tokens),
so a request that shares less than a whole block with a cached one misses it.

vLLM splits the size a prefix is hashed at from the size a block is allocated at:
`--prefix-match-unit` (`CacheConfig.prefix_match_unit`) is the first,
`--block-size` the second.
vllm-rbln runs prefix caching on upstream's `KVCacheManager` at that unit.
It adds no hasher or index of its own;
`RBLNHybridKVCacheCoordinator` (`vllm_rbln/v1/core/rbln_kv_cache_coordinator.py`)
holds what upstream does not do yet, in subclasses of upstream's coordinator
and block pool, and of its managers
(`vllm_rbln/v1/core/rbln_single_type_kv_cache_manager.py`).

This replaces sub-block prefix caching (`RBLNKVCacheManager`, `SubBlockHasher`,
`SubBlockIndex`), which did the same on a second index beside upstream's.

## Which models hit below the block

| KV cache groups | Unit | Hit |
|---|---|---|
| One group whose manager looks up inside a block (full attention, MLA) | `--prefix-match-unit`, or the prefill chunk when unset | Every unit boundary |
| A recurrent-state hybrid (`MambaSpec` in `align` mode: GLM-5.3, Qwen3.5) | `--prefix-match-unit`; unset stays at the block | The prompt's last unit boundary, upstream's own rule |
| Full attention beside sliding windows (Gemma) | `--prefix-match-unit`, or the prefill chunk when unset | Every unit boundary whose window is cached |
| Any other group (chunked-local attention, the in-place sliding window) | none | Block boundary |

The groups of the third row may differ in block size: the unit has to divide
each one.

## Configuration

| Flag | Default | Description |
|---|---|---|
| `--prefix-match-unit` | unset | Tokens a prefix hit is counted in. It has to divide `--block-size`. |
| `--rbln-prefill-chunk-size` | `max_num_batched_tokens` | The unit when `--prefix-match-unit` is unset. |

Left unset, the unit of a model in the first or the third row above is the
longest prefill chunk that divides `--block-size` and is below it.
The unset unit stays at the block, without an error, where it does not fit:

- The chunk is the block size or above.
- The device is not REBEL CR13 and the longest chunk does not divide the block.
- The model is Inkling (see below).

A unit that is given is honored or refused with a `ValueError`:

- Off REBEL CR13 it has to be a multiple of the longest prefill chunk.
  A smaller unit makes a prefill chunk span two blocks,
  which needs the multi-block attention store that CR13 alone carries.
- With a recurrent state it has to be a multiple of the prefill chunk,
  since a step stores a state only where it ends.
- On Inkling it is refused: the model keeps one short-convolution ring a
  block, from the last step that ended in it.

Set `--prefix-match-unit` to `--block-size` to hit at the block alone.
`--rbln-enable-sub-block-cache` and `VLLM_RBLN_SUB_BLOCK_CACHE` are gone.
`--rbln-sub-block-size` remains for `model_impl="optimum"` and is refused here.

## How it works

```
RBLNScheduler
  upstream KVCacheManager
    RBLNHybridKVCacheCoordinator      (attention groups, unit below the block)
      RBLNFullAttentionManager
        find_longest_cache_hit        upstream: full blocks, then unit boundaries
        cache_blocks                  a key at every unit boundary
      RBLNSlidingWindowManager
        find_longest_cache_hit        a unit boundary and its window
        cache_blocks                  a key at every unit boundary
      RBLNBlockPool                   unit KV events
  SchedulerOutput.kv_cache_block_copies
        |
RBLNModelRunner: copies each block before the forward pass
```

### Hashing

`Request.block_hashes` is chained at the unit by upstream.
The key of a full block is the hash at its last unit boundary,
so every key in the pool is one of the request's unit hashes.

### Keys

Upstream keys a full block at its end and, below the block, one boundary per
prompt: its last, which it drops when the block fills.
`RBLNFullAttentionManager.cache_blocks` and
`RBLNSlidingWindowManager.cache_blocks` key every unit boundary of every block
instead, generated tokens included.
A full block keeps the keys of its inner boundaries,
and a block keeps all of its keys until it is evicted.

A key is added only for tokens that a finished step wrote.
A hit below the block is copied before the forward pass,
so it may not name rows the same step is still to write.
`RBLNScheduler.update_from_output` asks for the keys of a running request after
each step, and `_free_request` for a request that its own output stopped.
The count given at scheduling time runs ahead of the written tokens and keys
nothing.

### Lookup and copy

`FullAttentionManager.find_longest_cache_hit` is upstream's:
the longest run of full blocks, then the highest keyed boundary inside the next
block.
The hit is capped at `num_tokens - 1`, and upstream's EAGLE block drop takes
one more unit off.

Upstream's `SlidingWindowManager.find_longest_cache_hit` looks up whole blocks.
`RBLNSlidingWindowManager` takes the longest unit boundary whose window is cached whole:
the block the hit ends in, keyed at the hit,
and each block below it that the window reaches, keyed at its end.
The blocks below the window are null, as upstream's.
The coordinator then takes the longest hit every group holds.

With the EAGLE block drop a group matches one unit past the hit and drops it,
and a sliding window is then the shorter hit's.
vLLM hashes a unit with the tokens a draft reads past it by default
(lookahead block hashes), which turns the drop off;
it stays on with `disable_lookahead_block_hashes` or a KV connector that does
not take those hashes.

A hit that ends inside a block shares the full blocks before it and takes one
new block (copy-on-write).
The scheduler output carries `kv_cache_block_copies`, and the model runner
copies the whole source block into the new one before the forward pass.
Rows past the hit are copied too; the request overwrites them.
The copy runs for every KV cache group and for the block-aux caches.

### KV connectors

No connector here is verified to take over from a hit inside a block.
The scheduler asks the connector from the last block boundary of the local hit,
and the request takes one of the two:
the local hit inside the block, or the block-aligned hit and the connector's
tokens, whichever covers more. A local copy wins a tie.
A request that resumes after a preemption keeps the connector's answer.

### Patches

| Target | Why |
|---|---|
| `resolve_kv_cache_block_sizes`, `resolve_cache_hit_alignment_tokens` | The engine core resolves the unit, and upstream refuses one below the block for one group. |
| `get_kv_cache_coordinator` | Upstream builds the coordinator inline; the patch builds `RBLNHybridKVCacheCoordinator` for attention groups hashed below their block. |

The registry takes one patch a target, and DeepSeek-V4 patches
`resolve_kv_cache_block_sizes` and `get_kv_cache_coordinator` too
(`vllm_rbln/patches/deepseek_v4.py`). Its patches are the registered ones and
wrap the two replacements here.

Every other model keeps upstream's coordinator, managers and block pool.
DeepSeek-V4 keeps its own coordinator and its row copies (`KVCacheCopyOp`).

## KV cache events

Prefix-cache-aware routers (for example llm-d) subscribe to KV events and route
a request to an engine that already caches its prefix.
Upstream names a full block by one hash, with `block_size` set to the block.
A router that hashes at the unit cannot match that hash chain,
so `RBLNBlockPool` emits events at the unit instead.

### Contract

For attention groups that hit below the block:

- `BlockStored(parent, [h_0, ..., h_n])`: a chained run of unit hashes
  (each `h_i = hash(h_{i-1}, tokens_i, extras_i)`, with `h_{-1} = parent`)
  that no block on this engine held before. `block_size` is the unit.
- `BlockRemoved([h])`: the last block that held the hash was evicted.
- `AllBlocksCleared`: upstream's, on a prefix cache reset.

Store and Remove fire on the 0↔1 transitions of the blocks that hold a hash.
llm-d's `kvblock.Index` treats events as set membership:
a duplicate Store collapses and a Remove for a hash another block still holds
would drop a pod that is still warm.
A hit below the block makes that case common,
because the copy-on-write block repeats the keys of its source.

A `BlockStored` covers the run from the lowest new unit to the highest,
so re-hashing its `token_ids` from `parent_block_hash` reproduces
`block_hashes` entry by entry.

`kv_cache_report_mode="full"` repeats nothing for a hit on this path.
A recurrent-state hybrid emits upstream's events unchanged.

With several groups each event carries its group, as upstream's, and Store and
Remove fire for each group on its own.
A sliding-window group frees the blocks below its window,
so its Remove can come while full attention still holds the hash.
This is not verified against a router.

### Using with llm-d

Plugin and field names below follow llm-d-router `v0.10.0`.

llm-d's `precise-prefix-cache-producer` chunks incoming prompts at its
configured block size, looks those keys up in the index it builds from the
events, and scores pods by how many consecutive blocks match.
Routing works only if the producer's `blockSizeTokens` equals the unit:
`--prefix-match-unit` when given, otherwise the prefill chunk.
It is not vLLM's `--block-size`.

For example, with a unit of 128:

- vllm-rbln:
  ```
  vllm serve ... \
      --enable-prefix-caching \
      --prefix-match-unit=128 \
      --kv-events-config='{"enable_kv_cache_events": true, "publisher": "zmq", ...}'
  ```
- EPP `precise-prefix-cache-producer` plugin:
  ```
  tokenProcessorConfig:
    blockSizeTokens: 128
  ```

Set `blockSizeTokens` of `approx-prefix-cache-producer` to the unit too.
It hashes the last, partially filled block as well,
so with a larger block size two prompts that diverge inside the first router
block share no key.
Its block boundaries follow the engine's tokens only when the configuration has
a `token-producer` that tokenizes, for example with the `vllm` backend.

## Limitations

- A chunked-local attention group hits at the block alone.
- A request does not take a hit inside a block and a KV connector's tokens
  together, so it can transfer up to one block less one token that a local
  copy would cover.
- The copy is a whole block, synchronous, before the forward pass.
- `KVCacheManager.estimate_cached_tokens` reads a block's first key,
  so it can report fewer tokens than the block holds.
