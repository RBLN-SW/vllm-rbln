# Copyright 2026 Rebellions Inc. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Unit coverage: the read path -- which producer shards this rank reads from,
# and the descriptor ids it reads with. The pairing those ids index is covered by
# test_rbln_nixl_handshake.py, and the ids themselves by test_rbln_nixl_transfer.py.

import queue
import threading
from collections import defaultdict
from concurrent.futures import Future
from unittest.mock import MagicMock, patch

import pytest
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
    NixlBaseConnectorWorker,
    NixlPullConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    _RegionPairs,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.stats import NixlKVConnectorStats
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import TPMapping
from vllm.v1.kv_cache_interface import SlidingWindowSpec

from tests.vllm.distributed.kv_connector.utils import (
    fake_sysfs_net,
    fill_region_geometry,
    mock_vllm_config,
    set_shape,
    setattr_in_package,
    uniform_grid,
    window_mode,
)
from vllm_rbln.distributed.kv_transfer.kv_connector.v1.rbln_nixl.metadata import (
    ChipletSplitAxis,
)
from vllm_rbln.distributed.kv_transfer.kv_connector.v1.rbln_nixl.pull_worker import (
    RblnNixlPullConnectorWorker,
)
from vllm_rbln.distributed.kv_transfer.kv_connector.v1.rbln_nixl.state import ChunkGrid


def _sliding_window_spec():
    spec = MagicMock(spec=SlidingWindowSpec)
    spec.block_size, spec.sliding_window = 16, 8
    return spec


class TestShardReadPath:
    # Per-stage read loop + shard descriptor ids.

    def test_get_block_descs_ids_for_shard(self):
        # 0-based descs over the shard's regions; group_id picks the block
        # group. Single group -> region_id * num_blocks + block_ids[0].
        w = object.__new__(RblnNixlPullConnectorWorker)
        w._shard_region_group_ids = {("eng", 1): (0, 0, 0, 0)}  # 4 regions, group 0
        w._shard_peer_region_group_ids = dict(w._shard_region_group_ids)
        # Written together with the group ids by _register_shard_xfer_state, so
        # a shard the read path can reach always has both.
        w._shard_descs_per_block = {("eng", 1): (1,) * 4}
        w._shard_chunk_grids = {("eng", 1): None}
        descs = w._get_block_descs_ids_for_shard(
            "eng", 1, num_blocks=10, block_ids=[[2, 5]]
        )
        # region r contributes r*10 + [2,5]: [2,5, 12,15, 22,25, 32,35]
        assert list(descs) == [2, 5, 12, 15, 22, 25, 32, 35]

    def test_the_remote_list_takes_blocks_by_the_peer_s_groups(self):
        # A pipelined producer numbers a layer's group off its own stage, so
        # the remote list picks block ids by its numbering, the local by ours.
        w = object.__new__(RblnNixlPullConnectorWorker)
        w._shard_region_group_ids = {("eng", 1): (0, 0)}
        w._shard_peer_region_group_ids = {("eng", 1): (1, 1)}
        w._shard_descs_per_block = {("eng", 1): (1, 1)}
        w._shard_chunk_grids = {("eng", 1): None}
        block_ids = [[2], [7]]

        local = w._get_block_descs_ids_for_shard("eng", 1, 10, block_ids)
        remote = w._get_block_descs_ids_for_shard("eng", 1, 10, block_ids, remote=True)

        assert list(local) == [2, 12]
        assert list(remote) == [7, 17]

    def test_get_block_descs_ids_for_shard_with_split(self):
        """Two pieces a block: each block becomes two consecutive descriptors, because
        both dlists are laid out region-major, then block, then piece."""
        w = object.__new__(RblnNixlPullConnectorWorker)
        w._shard_region_group_ids = {("eng", 1): (0, 0)}  # 2 regions
        w._shard_peer_region_group_ids = dict(w._shard_region_group_ids)
        w._shard_descs_per_block = {("eng", 1): (2, 2)}
        w._shard_chunk_grids = {("eng", 1): None}
        descs = w._get_block_descs_ids_for_shard(
            "eng", 1, num_blocks=10, block_ids=[[2, 5]]
        )
        # region 0: blocks 2,5 -> descs (2*2,+1) and (5*2,+1); region 1 adds 10*2.
        assert list(descs) == [4, 5, 10, 11, 24, 25, 30, 31]

    def test_regions_in_unlike_pieces_lay_out_one_after_another(self):
        # Region 0 is one descriptor a block and region 1 two, so region 1
        # starts after every block of region 0, at 1 x num_blocks.
        w = object.__new__(RblnNixlPullConnectorWorker)
        w._shard_region_group_ids = {("eng", 1): (0, 0)}
        w._shard_peer_region_group_ids = dict(w._shard_region_group_ids)
        w._shard_descs_per_block = {("eng", 1): (1, 2)}
        w._shard_chunk_grids = {("eng", 1): None}
        descs = w._get_block_descs_ids_for_shard(
            "eng", 1, num_blocks=10, block_ids=[[2, 5]]
        )
        assert list(descs) == [2, 5, 14, 15, 20, 21]

    def test_a_chunk_range_follows_every_region_s_whole_blocks(self):
        # One descriptor a block for region 0 and two for region 1, which the
        # grid names whole: the chunk range starts past 3 x num_blocks entries,
        # and region 1 is found at its own place in the whole-block range.
        w = object.__new__(RblnNixlPullConnectorWorker)
        w._shard_region_group_ids = {("eng", 1): (0, 0)}
        w._shard_peer_region_group_ids = dict(w._shard_region_group_ids)
        w._shard_descs_per_block = {("eng", 1): (1, 2)}
        w._shard_chunk_grids = {("eng", 1): ChunkGrid(2, ((0, 1, 2), (0, 0, 1)))}
        ids = w._chunk_descs_ids_for_shard("eng", 1, 4, 3, (0, 2))
        assert list(ids) == [10, 11, 18, 19]

    @staticmethod
    def _trim_worker():
        # 4 regions over 2 chiplet areas: positions 0,2 are area 0 and 1,3 are
        # area 1, which is the relation the trim indexes by.
        w = object.__new__(RblnNixlPullConnectorWorker)
        w._shard_region_group_ids = {("eng", 1): (0, 0, 0, 0)}
        w._shard_peer_region_group_ids = dict(w._shard_region_group_ids)
        w._shard_descs_per_block = {("eng", 1): (1,) * 4}
        w._shard_chunk_grids = {("eng", 1): None}
        w._shard_region_spans = {("eng", 1): (0, 1, 0, 1)}
        fill_region_geometry(w, areas=2, axes=[ChipletSplitAxis.TOKEN] * 2, slices=2)
        return w

    def test_the_tail_block_leaves_the_areas_above_it_out(self):
        w = self._trim_worker()
        descs = w._get_block_descs_ids_for_shard(
            "eng", 1, num_blocks=10, block_ids=[[2, 5, 7]], needed=1
        )
        # Area 0 keeps all three blocks; area 1 drops the last, and the list
        # stays region-major so the two sides still pair by position.
        assert list(descs) == [2, 5, 7, 12, 15, 22, 25, 27, 32, 35]

    def test_no_tail_is_todays_list(self):
        # Same input, and the descriptors a full last block still needs.
        w = self._trim_worker()
        descs = w._get_block_descs_ids_for_shard(
            "eng", 1, num_blocks=10, block_ids=[[2, 5, 7]], needed=None
        )
        assert list(descs) == [2, 5, 7, 12, 15, 17, 22, 25, 27, 32, 35, 37]

    def test_a_single_block_drops_the_higher_areas_entirely(self):
        # The whole request is that one block, so an area above its last token
        # contributes no descriptor at all rather than an empty range.
        w = self._trim_worker()
        descs = w._get_block_descs_ids_for_shard(
            "eng", 1, num_blocks=10, block_ids=[[4]], needed=1
        )
        assert list(descs) == [4, 24]

    @classmethod
    def _chunk_worker(cls, grid, *, axis=ChipletSplitAxis.TOKEN):
        # The same 4 regions over 2 areas, now with a chunk range: a 64-token
        # block is two 32-token areas, each cut into `grid[1]` chunks -- or,
        # under a head cut, one 64-token span every region holds.
        w = cls._trim_worker()
        w.block_size = 64
        set_shape(w, chunk_mode=True)
        spans = 2 if axis is ChipletSplitAxis.TOKEN else 1
        fill_region_geometry(w, areas=2, axes=[axis] * 2, slices=2)
        w._shard_region_spans = {("eng", 1): (0, spans - 1) * 2}
        w._shard_chunk_grids = {
            ("eng", 1): None
            if grid is None
            else uniform_grid(*grid, regions=4, spans=spans)
        }
        return w

    def test_the_last_block_goes_out_as_the_chunks_that_hold_tokens(self):
        # 129 tokens over 3 blocks: one token of the last, which is one 16-token
        # chunk of area 0. So the block range drops that block everywhere and
        # the chunk range names its first chunk -- in area 0's regions only,
        # since an area IS a token range here.
        w = self._chunk_worker((1, 2))

        descs = w._shard_descs_for_tokens(
            "eng",
            1,
            10,
            [[2, 5, 7]],
            num_valid_tokens=129,
            num_prompt_blocks=3,
        )

        # 40 whole descriptors come first (4 regions x 10 blocks), then two
        # chunks per block: 40 + (0*10 + 7)*2 for region 0 and 40 + (2*10 +
        # 7)*2 for region 2.
        assert list(descs) == [2, 5, 12, 15, 22, 25, 32, 35, 54, 94]

    def test_a_tail_that_lands_on_a_span_boundary_needs_no_chunk(self):
        # 145 tokens: 17 of the last block, which needs both 16-token chunks of
        # area 0 and none of area 1. Whole spans come from the block range, so
        # this is the trim on its own -- the chunk range names nothing.
        w = self._chunk_worker((1, 2))

        descs = w._shard_descs_for_tokens(
            "eng", 1, 10, [[2, 5, 7]], num_valid_tokens=145, num_prompt_blocks=3
        )

        assert list(descs) == [2, 5, 7, 12, 15, 22, 25, 27, 32, 35]

    def test_a_last_block_needing_every_chunk_goes_whole(self):
        # A full last block: the chunk range would cost the same bytes in more
        # descriptors.
        w = self._chunk_worker((1, 2))

        descs = w._shard_descs_for_tokens(
            "eng", 1, 10, [[2, 5, 7]], num_valid_tokens=192, num_prompt_blocks=3
        )

        assert list(descs) == [2, 5, 7, 12, 15, 17, 22, 25, 27, 32, 35, 37]

    def test_a_head_cut_sends_the_last_blocks_chunks_in_every_region(self):
        # A head cut gives every region every token of some heads, so the
        # chunks of a partly-filled block are in all of them and the block
        # range drops that block everywhere. Two chunks a block here, so one
        # token of the last block is its first chunk in each of two runs.
        w = self._chunk_worker((2, 2), axis=ChipletSplitAxis.HEAD)

        descs = w._shard_descs_for_tokens(
            "eng", 1, 10, [[2, 5, 7]], num_valid_tokens=129, num_prompt_blocks=3
        )

        # Four chunk descriptors a block, so region r's block 7 starts at
        # 40 + (r*10 + 7)*4 and its two runs are two apart.
        assert list(descs) == [2, 5, 12, 15, 22, 25, 32, 35] + [
            68,
            70,
            108,
            110,
            148,
            150,
            188,
            190,
        ]

    @pytest.mark.parametrize("grid", [(1, 2), (2, 4), (3, 8)])
    def test_a_head_cut_never_drops_the_last_block_from_a_region(self, grid):
        """Every region carries the last block, whatever it is filled to.

        A head cut gives every region the whole block, so the block range has
        to drop the last block from all of them or none, and the chunk range
        has to replace it wherever it went. Get either half wrong and a region
        sends nothing of that block -- and the pre-transfer length check
        compares index counts, so nothing fails: the peer settles on a request
        whose last block is partly missing.
        """
        w = self._chunk_worker(grid, axis=ChipletSplitAxis.HEAD)
        runs, chunks = grid
        num_blocks, last_block = 10, 7
        regions = len(w._shard_region_group_ids[("eng", 1)])
        chunk_range = regions * num_blocks

        for rem in range(1, w.block_size + 1):
            descs = set(
                w._shard_descs_for_tokens(
                    "eng",
                    1,
                    num_blocks,
                    [[2, 5, last_block]],
                    num_valid_tokens=2 * w.block_size + rem,
                    num_prompt_blocks=3,
                ).tolist()
            )
            for region in range(regions):
                block_ix = region * num_blocks + last_block
                base = chunk_range + block_ix * runs * chunks
                carried = ({block_ix} | set(range(base, base + runs * chunks))) & descs
                assert carried, (
                    f"{rem} token(s) in the last block: region {region} sends "
                    f"none of it (grid {grid})"
                )

    def test_a_full_last_block_is_one_descriptor_a_region_under_a_head_cut(self):
        """The collapse point of the head-cut sweep, named on its own.

        A last block needing every chunk goes whole, so each region spends one
        descriptor on it rather than `runs * chunks`. This is the value the
        cut is asserting, and the case a raised cut turns into silent loss.
        """
        w = self._chunk_worker((2, 4), axis=ChipletSplitAxis.HEAD)

        descs = w._shard_descs_for_tokens(
            "eng",
            1,
            10,
            [[2, 5, 7]],
            num_valid_tokens=3 * w.block_size,
            num_prompt_blocks=3,
        )

        assert list(descs) == [2, 5, 7, 12, 15, 17, 22, 25, 27, 32, 35, 37]

    def test_a_peer_without_a_chunk_range_still_drops_whole_areas(self):
        # What a deployment whose spans a chunk cannot cut keeps getting: the
        # area is the unit, and no index reaches a range its lists lack.
        w = self._chunk_worker(None)

        descs = w._shard_descs_for_tokens(
            "eng", 1, 10, [[2, 5, 7]], num_valid_tokens=129, num_prompt_blocks=3
        )

        assert list(descs) == [2, 5, 7, 12, 15, 22, 25, 27, 32, 35]

    def test_get_block_descs_ids_for_shard_empty_group(self):
        w = object.__new__(RblnNixlPullConnectorWorker)
        w._shard_region_group_ids = {("eng", 0): (0, 0)}
        w._shard_peer_region_group_ids = dict(w._shard_region_group_ids)
        w._shard_descs_per_block = {("eng", 0): (1, 1)}
        w._shard_chunk_grids = {("eng", 0): None}
        descs = w._get_block_descs_ids_for_shard("eng", 0, num_blocks=4, block_ids=[[]])
        assert descs.size == 0

    @staticmethod
    def _read_worker(pp_size, peer_tp_size=1, local_pp=1):
        w = object.__new__(RblnNixlPullConnectorWorker)
        w._remote_pp_size = {"eng": pp_size}
        w._pp_swa_stage_pairs = {}
        # Full-model decode against a TP1 peer: every stage overlaps. Decode-PP
        # subsets this (see test_reads_only_overlapping_stages), and a wider
        # peer splits a stage across ranks instead.
        w._overlapping_ranks = {"eng": list(range(pp_size))}
        # The read notification carries how many of us read each producer rank,
        # which counts our pipeline ranks too (see _xfer_notif_id).
        w.vllm_config = mock_vllm_config()
        w.vllm_config.parallel_config.pipeline_parallel_size = local_pp
        # Upstream reads both on the read path it hands us: start_load_kv
        # converts to kernel block ids, and _read_blocks_for_req checks the
        # bidirectional turn-2 expiry before delegating.
        w._physical_blocks_per_logical_kv_block = 1
        w._bidirectional_kv_xfer_enabled = False
        w._has_mamba = False  # non-Mamba scope: _apply_prefix_caching end-trims
        w.world_size = 1
        w.num_blocks = 8
        w.dst_num_blocks = {"eng": 8, "local": 8}
        # 0.30.0 state the inherited read path reads: the per-region block
        # counts it sizes descriptors from, and the context-parallel ranks it
        # offsets by. One shard everywhere here, so no offset applies.
        w.dst_region_num_blocks = {"eng": [8, 8], "local": [8, 8]}
        w._mixed_mem_types = False
        w.dst_region_group_ids = {"eng": [0, 0], "local": [0, 0]}
        w.region_group_ids = [0, 0]
        w.dcp_size = 1
        w.pcp_size = 1
        w.dcp_rank = 0
        w.pcp_rank = 0
        w._recving_transfers = defaultdict(list)
        w._engine_last_active = {}
        w._engines_to_rehandshake = set()
        w._link_down_since = None
        # What get_transfer_results reads.
        w._replicated_pcp_done_sending = set()
        w._failed_recv_reqs = queue.Queue()
        w._handshake_lock = threading.RLock()
        w._handshake_futures = {}
        w._pending_recv_notifs = {}
        w.use_host_buffer = False
        # What upstream's failure path reads: it logs with the engine id, looks the
        # request's metadata up, records the failure in the set its caller hands
        # it, and queues the invalidated blocks.
        w.engine_id = "local"
        w._recving_metadata = {}
        w._invalid_block_ids = queue.Queue()
        w._recv_failures = set()
        w._is_hma_required = False
        w.xfer_stats = MagicMock()
        # The assert counts the groups that take part in a transfer, and the
        # two views deliberately disagree here: a config with a group that
        # opted out has more cache groups than transfer groups, so counting
        # the wrong one rejects a request that is in fact well formed.
        w.kv_cache_config = MagicMock(kv_cache_groups=[0, 1], transfer_groups=[0])
        w._shard_region_group_ids = {("eng", r): (0, 0) for r in range(pp_size)}
        w._shard_peer_region_group_ids = dict(w._shard_region_group_ids)
        w._shard_descs_per_block = {("eng", r): (1, 1) for r in range(pp_size)}
        w._shard_chunk_grids = {("eng", r): None for r in range(pp_size)}
        w._shard_region_spans = {("eng", r): (0, 0) for r in range(pp_size)}
        set_shape(w, chunk_mode=False)
        # Neither knob, so nothing is parked. Either one on is what the two
        # `..._parks_the_count` cases cover.
        window_mode(w, None)
        w.src_xfer_handles_by_remote = {("eng", r, 16): 100 + r for r in range(pp_size)}
        w.dst_xfer_side_handles = {"eng": {r: 200 + r for r in range(pp_size)}}
        w._remote_agents = {
            "eng": {divmod(r, peer_tp_size): f"agent{r}" for r in range(pp_size)}
        }
        # The handshake records where the engine answered; an agent without an
        # address reads as a replaced peer and upstream's sweep drops it.
        w._engine_by_address = {("host", 1234): "eng"}
        # What dropping an unreachable engine releases.
        w._borrowed_src_handles = set()
        w._engine_clock_offset = {"eng": 0.0}
        # Upstream tracks the peers a read failed against, the ones whose
        # local NIXL metadata went invalid, and the registration each peer's
        # agent was loaded at; none has failed or registered again yet.
        w._failed_remote_engines = set()
        w._invalid_remote_engines = set()
        w._invalid_engine_backoff = {}
        w._remote_registration_generations = {"eng": 0}
        # What the handshake recorded for the peer: its regions pair with ours
        # one for one.
        w._dst_pairs = {
            "eng": _RegionPairs(
                remote=[0, 1],
                local=[0, 1],
                group=[0, 0],
                remote_regions=[0, 1],
                partner=[0, 1],
            )
        }
        w.draft_tp_mappings = {}
        w.dst_region_mem_types = {"eng": ["VRAM", "VRAM"], "local": ["VRAM", "VRAM"]}
        w._remote_shard_layer_names = {}
        w.kv_caches_base_addr = {"eng": [0]}
        w.tp_mappings = {"eng": MagicMock()}
        topo = MagicMock()
        topo.get_engine_info.return_value = MagicMock(
            remote_tp_size=peer_tp_size,
            remote_block_size=16,
            remote_physical_blocks_per_logical=1,
            # 0.30.0 compares this against ours to decide whether the peer
            # shards its KV cache; a mock would not order against an int.
            remote_dcp_size=1,
        )
        topo.tp_ratio.return_value = 1
        topo.block_size_ratio.return_value = 1
        w.transfer_topo = topo
        w._logical_to_kernel_block_ids = lambda ids, _n: ids
        w.nixl_wrapper = MagicMock()
        w.nixl_wrapper.make_prepped_xfer.side_effect = lambda *a, **k: object()
        return w

    @staticmethod
    def _meta(local_ids, remote_ids, num_tokens=None):
        remote = MagicMock()
        remote.engine_id = "eng"
        remote.registration_generation = 0
        remote.request_id = "r0"
        remote.block_ids = remote_ids
        # Named, not left to the mock: upstream fills it from the producer's
        # `remote_num_tokens`, and a mock answering an object reads as a count.
        remote.num_tokens = num_tokens
        meta = MagicMock()
        meta.remote = remote
        meta.local_physical_block_ids = local_ids
        # 0.30.0 counts the KV cache groups off the logical list. A mock's
        # __len__ answers 0, which reads as a full prefix hit and skips the
        # transfer these cases are about. One block per logical block here, so
        # the two lists are the same.
        meta.local_block_ids = local_ids
        meta.local_num_computed_blocks = [0] * len(local_ids)
        # As upstream's scheduler sets it: only a request with external tokens
        # to load is awaited, and only such a request has local blocks.
        meta.awaiting_kvs = any(local_ids)
        return meta

    @staticmethod
    def _read(w, req_id, meta):
        # Upstream stores an awaited request's metadata before reading it, and
        # the read path counts on that.
        if meta.awaiting_kvs:
            w._recving_metadata[req_id] = meta
        w._read_blocks_for_req(req_id, meta)

    def test_reads_every_stage(self):
        # pp_size=2 -> one prepped READ per stage, each with its own shard
        # handles; the request accrues one transfer handle per stage.
        w = self._read_worker(pp_size=2)
        TestShardReadPath._read(w, "r0", self._meta([[1, 2]], [[3, 4]]))
        assert w.nixl_wrapper.make_prepped_xfer.call_count == 2
        # stage 0 uses local handle 100 / remote 200; stage 1 -> 101 / 201.
        calls = w.nixl_wrapper.make_prepped_xfer.call_args_list
        assert calls[0].args[1] == 100 and calls[0].args[3] == 200
        assert calls[1].args[1] == 101 and calls[1].args[3] == 201
        # completion: one handle per stage -> req done only when both finish.
        assert len(w._recving_transfers["r0"]) == 2

    def test_a_failed_stage_leaves_no_handles_behind(self):
        # A failed stage takes the request with it, so nothing may stay in
        # flight: the completion hook drops the metadata, and a leftover handle
        # completing later would report that request against metadata now gone.
        w = self._read_worker(pp_size=3)
        first = object()
        w.nixl_wrapper.make_prepped_xfer.side_effect = [first, RuntimeError("boom")]
        w._log_failure = MagicMock()
        # start_load_kv registers it; a request without one is not reported.
        meta = self._meta([[1, 2]], [[3, 4]])
        w._recving_metadata["r0"] = meta

        TestShardReadPath._read(w, "r0", meta)

        assert w._recving_transfers["r0"] == []
        # The mock is installed to keep the log quiet; assert on it too, or a
        # failure that reports nothing to an operator reads as a clean abort.
        assert (
            w._log_failure.call_args.kwargs["failure_type"] == "transfer_setup_failed"
        )
        # The stage that already submitted is released, and the third is never
        # submitted -- the request is failed, not partially read.
        w.nixl_wrapper.release_xfer_handle.assert_called_once_with(first)
        assert w.nixl_wrapper.make_prepped_xfer.call_count == 2
        # Reported failed exactly once, which is what the engine counts.
        # 0.30.0 collects these in a set the handler is handed, not a queue.
        assert w._recv_failures == {"r0"}
        w.xfer_stats.record_failed_transfer.assert_called_once()

    def test_prefix_hit_notifies_each_stage_no_read(self):
        # Full prefix hit (empty local list): no read, one notif per stage.
        w = self._read_worker(pp_size=2)
        TestShardReadPath._read(w, "r0", self._meta([], [[3, 4]]))
        assert w.nixl_wrapper.make_prepped_xfer.call_count == 0
        assert w.nixl_wrapper.send_notif.call_count == 2
        assert len(w._recving_transfers["r0"]) == 0

    @classmethod
    def _pipelined_worker(cls, peer_groups=(0, 2)):
        # We hold (attention, KDA) groups; the producer splits the same layers
        # into (attention, KDA, KDA), and region 1, a KDA layer, sits in our
        # group 1 and its group 2.
        w = cls._read_worker(pp_size=1)
        w.kv_cache_config = MagicMock(kv_cache_groups=[0, 1], transfer_groups=[0, 1])
        w._shard_region_group_ids = {("eng", 0): (0, 1)}
        w._shard_peer_region_group_ids = {("eng", 0): peer_groups}
        return w

    def test_a_whole_prompt_read_takes_each_block_from_the_producer_s_group(self):
        w = self._pipelined_worker()

        TestShardReadPath._read(w, "r0", self._meta(([1, 2], [6]), ([3, 4], [5], [7])))

        call = w.nixl_wrapper.make_prepped_xfer.call_args
        # Region 1 starts at 1 x num_blocks on both sides: ours at block 6 of
        # group 1, the producer's at block 7 of group 2.
        assert list(call.args[2]) == [1, 2, 14]
        assert list(call.args[4]) == [3, 4, 15]

    def test_a_partial_local_hit_reads_the_producer_s_tail(self):
        # We had the first block cached, so only the second is read, from the
        # end of the producer's list; the state blocks pair as before.
        w = self._pipelined_worker()

        TestShardReadPath._read(w, "r0", self._meta(([4], [6]), ([1, 2], [5], [7])))

        call = w.nixl_wrapper.make_prepped_xfer.call_args
        assert list(call.args[2]) == [4, 14]
        assert list(call.args[4]) == [2, 15]
        assert w._recv_failures == set()

    def test_a_producer_group_paired_with_lists_of_two_lengths_fails_the_request(
        self,
    ):
        # Both of our groups pair with the producer's group 0, and a hit left
        # them different lengths: no one trim fits both, and only this request
        # is failed, not the engine.
        w = self._pipelined_worker(peer_groups=(0, 0))
        w._log_failure = MagicMock()

        TestShardReadPath._read(w, "r0", self._meta(([4], [6, 7]), ([1, 2], [5], [9])))

        w.nixl_wrapper.make_prepped_xfer.assert_not_called()
        assert w._recv_failures == {"r0"}
        assert "one list cannot be trimmed to both" in str(
            w._log_failure.call_args.kwargs["error"]
        )

    def test_the_read_notification_counts_our_stages(self):
        # The parametrized case below pins this arithmetic; what this pins is
        # the call site asking for the stage factor at all. The other cases
        # that reach it run one local stage, where asking changes nothing.
        w = self._read_worker(pp_size=2, local_pp=4)

        TestShardReadPath._read(w, "r0", self._meta([], [[3, 4]]))

        assert {
            c.kwargs["notif_msg"] for c in w.nixl_wrapper.send_notif.call_args_list
        } == {b"r0:2"}

    def test_the_agent_lookup_splits_the_flat_rank_by_the_peers_tp_size(self):
        # Everywhere else the peer is TP1, where dividing by its TP size is a
        # no-op and the wrong divisor 1 goes unnoticed. Here flat rank 1 is the
        # peer's (pp 0, tp 1), so the two shards share a stage.
        w = self._read_worker(pp_size=2, peer_tp_size=2)
        TestShardReadPath._read(w, "r0", self._meta([], [[3, 4]]))
        assert [c.args[0] for c in w.nixl_wrapper.send_notif.call_args_list] == [
            "agent0",
            "agent1",
        ]

    def test_a_dropped_notification_still_reaches_the_other_stages(self):
        # One notif per stage is new here -- upstream sends one -- so a stage
        # that throws must not take the rest with it. The peer whose notif was
        # lost keeps its blocks until the lease expires; the others are freed.
        w = self._read_worker(pp_size=3)
        w._log_failure = MagicMock()
        w.nixl_wrapper.send_notif.side_effect = [RuntimeError("dropped"), None, None]

        TestShardReadPath._read(w, "r0", self._meta([], [[3, 4]]))

        assert w.nixl_wrapper.send_notif.call_count == 3
        assert w._log_failure.call_args.kwargs["remote_pp_rank"] == 0
        w.xfer_stats.record_failed_notification.assert_called_once()

    def test_partial_prefix_hit_trims_remote_per_stage(self):
        # Partial hit: D allocated only the uncached suffix (1 block) while the
        # remote prompt is 3 blocks, so the remote is end-trimmed to the last
        # block -> local/remote desc counts match per stage and the read fires.
        w = self._read_worker(pp_size=2)
        TestShardReadPath._read(w, "r0", self._meta([[7]], [[3, 4, 7]]))
        assert w.nixl_wrapper.make_prepped_xfer.call_count == 2
        for c in w.nixl_wrapper.make_prepped_xfer.call_args_list:
            local_descs, remote_descs = c.args[2], c.args[4]
            assert len(local_descs) == len(remote_descs)
            # 2 regions per shard x 1 (trimmed) block = 2 descriptors.
            assert len(remote_descs) == 2
        assert len(w._recving_transfers["r0"]) == 2

    def test_the_producers_token_count_shortens_the_read(self):
        # The same read with the producer's count in hand: its
        # last block holds one token, so only the first of the two areas is
        # read and each stage issues half the descriptors.
        w = self._read_worker(pp_size=2)
        set_shape(w, chunk_mode=True)
        fill_region_geometry(w, areas=2, axes=[ChipletSplitAxis.TOKEN], slices=2)
        w._shard_region_spans = {("eng", r): (0, 1) for r in range(2)}
        w.block_size = 16

        TestShardReadPath._read(w, "r0", self._meta([[7]], [[3, 4, 7]], num_tokens=33))

        assert w.nixl_wrapper.make_prepped_xfer.call_count == 2
        for c in w.nixl_wrapper.make_prepped_xfer.call_args_list:
            local_descs, remote_descs = c.args[2], c.args[4]
            assert len(local_descs) == len(remote_descs)
            assert len(remote_descs) == 1

    def test_single_stage_read_delegates_to_upstream(self):
        # A producer that advertised pp_size 1 reads through the upstream path:
        # the per-stage loop would key handles the non-PP registration never
        # wrote. Liveness is stamped first so TTL eviction sees it as active.
        w = object.__new__(RblnNixlPullConnectorWorker)
        w._recving_metadata = {}
        w._engine_last_active = {}
        w._remote_agents = {"eng": {}}  # handshaken, so the read goes ahead
        w._invalid_remote_engines = set()
        w._remote_registration_generations = {}
        w._remote_pp_size = {}  # unknown engine defaults to a single stage
        w._overlapping_ranks = {}  # nothing narrowed -> upstream's handle covers it
        set_shape(w, chunk_mode=False)
        # Neither knob, so nothing is parked. Either one on is what the two
        # `..._parks_the_count` cases cover.
        window_mode(w, None)
        w.transfer_topo = MagicMock()
        meta = MagicMock()
        meta.remote.engine_id = "eng"
        meta.remote.registration_generation = 0
        meta.remote.num_tokens = None

        with patch.object(NixlPullConnectorWorker, "_read_blocks_for_req") as base_read:
            TestShardReadPath._read(w, "r0", meta)

        base_read.assert_called_once_with("r0", meta)
        assert "eng" in w._engine_last_active

    def test_a_windowed_engine_reads_chunked_through_upstreams_route(self):
        # Chunk mode normally means per-shard descriptors, and reaching this
        # route without them is a bug. A sliding window is the exception: its
        # view gave the whole-engine list the extra range, and the per-shard
        # lists cannot name its two KV groups at all.
        w = object.__new__(RblnNixlPullConnectorWorker)
        w._recving_metadata = {}
        w._engine_last_active = {}
        w._remote_pp_size = {}
        w._overlapping_ranks = {}
        w._remote_agents = {"eng": {}}  # handshaken, so the read goes ahead
        w._invalid_remote_engines = set()
        w._remote_registration_generations = {}
        window_mode(w, 8, chunk_mode=True)
        w._chunk_grid = None
        w._request_tail = None
        w._group_specs = [MagicMock()]  # one full-attention group
        w.transfer_topo = MagicMock()
        meta = MagicMock()
        meta.remote.engine_id = "eng"
        meta.remote.registration_generation = 0
        meta.remote.block_ids = [[1, 2]]
        meta.remote.num_tokens = 17

        seen = []
        with patch.object(
            NixlPullConnectorWorker,
            "_read_blocks_for_req",
            lambda self, req_id, m: seen.append(self._request_tail),
        ):
            TestShardReadPath._read(w, "r0", meta)

        # The token count and the request's own block count, parked for the
        # length of that call: upstream's `_compute_desc_ids` is what selects
        # the descriptors and its signature has no room for either.
        assert seen == [(17, 2, ())]
        assert w._request_tail is None

    def test_the_window_knob_alone_parks_the_count(self):
        # The window range rides the whole-engine list on its own. Gated on
        # chunk mode alone the knob goes silently no-op -- the SWA branch takes its
        # `tail is None` path and names every granule of every block, which is
        # the transfer the range exists to avoid.
        w = object.__new__(RblnNixlPullConnectorWorker)
        w._recving_metadata = {}
        w._engine_last_active = {}
        w._remote_pp_size = {}
        w._overlapping_ranks = {}
        w._remote_agents = {"eng": {}}  # handshaken, so the read goes ahead
        w._invalid_remote_engines = set()
        w._remote_registration_generations = {}
        w._chunk_mode = False
        window_mode(w, 8)
        w._chunk_grid = None
        w._request_tail = None
        w._group_specs = [MagicMock()]  # one full-attention group
        w.transfer_topo = MagicMock()
        meta = MagicMock()
        meta.remote.engine_id = "eng"
        meta.remote.registration_generation = 0
        meta.remote.block_ids = [[1, 2]]
        meta.remote.num_tokens = 17

        seen = []
        with patch.object(
            NixlPullConnectorWorker,
            "_read_blocks_for_req",
            lambda self, req_id, m: seen.append(self._request_tail),
        ):
            TestShardReadPath._read(w, "r0", meta)

        assert seen == [(17, 2, ())]

    def test_a_producer_holding_nothing_leaves_the_window_whole(self):
        # Zero is how a producer that kept no blocks reports itself, and it is
        # not a last block anyone can size. Read as a count it would name no
        # granule at all; the whole block is what a request with nothing said
        # about it gets.
        w = object.__new__(RblnNixlPullConnectorWorker)
        w._recving_metadata = {}
        w._engine_last_active = {}
        w._remote_pp_size = {}
        w._overlapping_ranks = {}
        w._remote_agents = {"eng": {}}  # handshaken, so the read goes ahead
        w._invalid_remote_engines = set()
        w._remote_registration_generations = {}
        w._chunk_mode = False
        window_mode(w, 8)
        w._chunk_grid = None
        w._request_tail = None
        w._group_specs = [MagicMock()]  # one full-attention group
        w.transfer_topo = MagicMock()
        meta = MagicMock()
        meta.remote.engine_id = "eng"
        meta.remote.registration_generation = 0
        meta.remote.block_ids = [[1, 2]]
        meta.remote.num_tokens = 0

        seen = []
        with patch.object(
            NixlPullConnectorWorker,
            "_read_blocks_for_req",
            lambda self, req_id, m: seen.append(self._request_tail),
        ):
            TestShardReadPath._read(w, "r0", meta)

        assert seen == [(None, 2, ())]

    def test_a_chunked_engine_without_a_window_may_not_reach_it(self):
        # The other side of the same rule: nothing else leaves a chunked
        # engine on a list that cannot leave part of a block out.
        w = object.__new__(RblnNixlPullConnectorWorker)
        w._recving_metadata = {}
        w._engine_last_active = {}
        w._remote_pp_size = {}
        w._overlapping_ranks = {}
        w._remote_agents = {"eng": {}}  # handshaken, so the read goes ahead
        w._invalid_remote_engines = set()
        w._remote_registration_generations = {}
        window_mode(w, None, chunk_mode=True)
        w.transfer_topo = MagicMock()
        meta = MagicMock()
        meta.remote.engine_id = "eng"
        meta.remote.registration_generation = 0
        meta.remote.num_tokens = None

        with pytest.raises(AssertionError):
            TestShardReadPath._read(w, "r0", meta)

    @pytest.mark.parametrize(
        ("local_tp", "remote_tp", "local_pp", "remote_pp", "expected_readers"),
        [
            (1, 1, 1, 1, 1),  # one to one
            (4, 1, 1, 1, 4),  # TP fan-out: 4 of us read the one producer rank
            (1, 4, 1, 1, 1),  # TP fan-in: we alone read each producer rank
            # The only row where both TP degrees exceed 1, so the only one whose
            # count divides by anything rather than falling to the max(1, ...).
            (4, 2, 1, 1, 2),  # partial fan-out: 2 of us per producer rank
            (1, 1, 4, 1, 4),  # PP fan-out: our 4 stages read the one rank
            (1, 4, 4, 1, 4),  # both: fan-in leaves 1 per rank, times 4 stages
            (4, 1, 4, 1, 16),  # both fanning out
            (1, 1, 4, 2, 2),  # finer pipeline by a factor of two
        ],
    )
    def test_read_notif_counts_every_reader_of_a_producer_rank(
        self, local_tp, remote_tp, local_pp, remote_pp, expected_readers
    ):
        # The producer counts notifications and settles the request when the
        # total arrives, so the number is that total and nothing derives it.
        w = object.__new__(RblnNixlPullConnectorWorker)
        w.world_size = local_tp
        w._remote_pp_size = {"eng": remote_pp}
        w.vllm_config = mock_vllm_config()
        w.vllm_config.parallel_config.pipeline_parallel_size = local_pp

        notif = w._xfer_notif_id("eng", "req-1", remote_tp).decode()
        req_id, sent = notif.rsplit(":", 1)
        assert req_id == "req-1"
        assert int(sent) == expected_readers

    def test_delegates_when_the_handshake_narrowed_nothing(self):
        # A peer serving our whole band with our own head split: upstream's
        # whole-engine handle covers it, so the read path must delegate.
        w = self._read_worker(pp_size=1)
        w._overlapping_ranks = {}
        with patch.object(NixlPullConnectorWorker, "_read_blocks_for_req") as base_read:
            TestShardReadPath._read(w, "r0", self._meta([[1, 2]], [[3, 4]]))
        base_read.assert_called_once()
        assert w.nixl_wrapper.make_prepped_xfer.call_count == 0

    def test_reverse_pipeline_uses_the_shard_path(self):
        # A producer without pipeline parallelism still serves only part of our
        # band when ours is the finer pipeline, so the per-shard lists apply
        # even though its pp_size is 1.
        w = self._read_worker(pp_size=1)
        w._overlapping_ranks = {"eng": [0]}
        with patch.object(NixlPullConnectorWorker, "_read_blocks_for_req") as base_read:
            TestShardReadPath._read(w, "r0", self._meta([[1, 2]], [[3, 4]]))
        base_read.assert_not_called()
        assert w.nixl_wrapper.make_prepped_xfer.call_count == 1

    def test_each_pipeline_stage_reads_full_and_swa_blocks_of_shared_regions(self):
        w = self._read_worker(pp_size=2)
        window_mode(w, None, has_swa=True, groups=2)
        w.kv_cache_config.transfer_groups = [0, 1]
        w.num_regions = 2
        w.src_xfer_handles_by_block_size = {16: 80}
        w._shard_region_group_ids = {("eng", stage): (0,) for stage in range(2)}
        w._shard_peer_region_group_ids = dict(w._shard_region_group_ids)
        w._shard_descs_per_block = {("eng", stage): (1,) for stage in range(2)}
        w._pp_swa_stage_pairs = {
            "eng": {
                stage: _RegionPairs(
                    remote=[0, 0],
                    local=[stage, stage],
                    group=[0, 1],
                    remote_regions=[0],
                    partner=[stage],
                )
                for stage in range(2)
            }
        }

        self._read(w, "r0", self._meta([[2, 3], [4]], [[1, 5, 6], [7]]))

        assert [
            (local, list(local_ids), remote, list(remote_ids))
            for _, local, local_ids, remote, remote_ids in (
                call.args for call in w.nixl_wrapper.make_prepped_xfer.call_args_list
            )
        ] == [(80, [2, 3, 4], 200, [5, 6, 7]), (80, [10, 11, 12], 201, [5, 6, 7])]

    def test_reads_only_overlapping_stages(self):
        # Decode-PP (m=4, n=2): this rank owns 2 of the 4 producer stages, so
        # it READs only its overlapping stages; the other two are neither read
        # nor notified (another decode rank owns and notifies them).
        w = self._read_worker(pp_size=4)
        w._overlapping_ranks = {"eng": [0, 1]}  # this rank's band = stages 0,1
        TestShardReadPath._read(w, "r0", self._meta([[1, 2]], [[3, 4]]))
        assert w.nixl_wrapper.make_prepped_xfer.call_count == 2
        # only stages 0,1 local handles used (100, 101); never 102/103.
        used = {c.args[1] for c in w.nixl_wrapper.make_prepped_xfer.call_args_list}
        assert used == {100, 101}
        assert w.nixl_wrapper.send_notif.call_count == 0
        assert len(w._recving_transfers["r0"]) == 2

    def test_pp_swa_head_matches_trim_by_group_and_notify_empty_stage(self):
        w = self._read_worker(pp_size=2)
        window_mode(w, None, has_swa=True, groups=2)
        w.world_size = 2
        w.kv_cache_config.transfer_groups = [0, 1]
        w._shard_region_group_ids = {("eng", 0): (0, 1), ("eng", 1): (1,)}
        w._shard_peer_region_group_ids = {("eng", 0): (1, 0), ("eng", 1): (0,)}
        w._shard_descs_per_block[("eng", 1)] = (1,)

        self._read(w, "r0", self._meta([[2, 3], []], [[7], [1, 5, 6]]))

        w.nixl_wrapper.make_prepped_xfer.assert_called_once()
        transfer = w.nixl_wrapper.make_prepped_xfer.call_args
        direction, local_handler, local_ids, peer_handler, peer_ids = transfer.args
        assert (
            direction,
            local_handler,
            list(local_ids),
            peer_handler,
            list(peer_ids),
        ) == (
            "READ",
            100,
            [2, 3],
            200,
            [5, 6],
        )
        assert transfer.kwargs["notif_msg"] == b"r0:2"
        w.nixl_wrapper.send_notif.assert_called_once_with("agent1", notif_msg=b"r0:2")

    def test_single_stage_swa_fan_in_trims_by_producer_group(self):
        w = self._read_worker(pp_size=2, peer_tp_size=2)
        w._remote_pp_size["eng"] = 1
        w.transfer_topo.tp_ratio.return_value = -2
        window_mode(w, None, has_swa=True, groups=2)
        w.kv_cache_config.transfer_groups = [0, 1]
        w._shard_region_group_ids = {("eng", rank): (0, 1) for rank in range(2)}
        w._shard_peer_region_group_ids = {("eng", rank): (1, 0) for rank in range(2)}

        self._read(w, "r0", self._meta([[2, 3], []], [[7], [1, 5, 6]]))

        calls = w.nixl_wrapper.make_prepped_xfer.call_args_list
        assert [
            (local, list(local_ids), peer, list(peer_ids), call.kwargs["notif_msg"])
            for call in calls
            for _, local, local_ids, peer, peer_ids in [call.args]
        ] == [(100, [2, 3], 200, [5, 6], b"r0:1"), (101, [2, 3], 201, [5, 6], b"r0:1")]
        w.nixl_wrapper.send_notif.assert_not_called()

    def test_prefix_hit_notifies_only_overlapping_stages(self):
        # Full prefix hit under decode-PP: notify only this rank's stages.
        w = self._read_worker(pp_size=4)
        w._overlapping_ranks = {"eng": [0, 1]}
        TestShardReadPath._read(w, "r0", self._meta([], [[3, 4]]))
        assert w.nixl_wrapper.make_prepped_xfer.call_count == 0
        assert w.nixl_wrapper.send_notif.call_count == 2  # only stages 0,1
        notified = {c.args[0] for c in w.nixl_wrapper.send_notif.call_args_list}
        assert notified == {"agent0", "agent1"}


class TestUpstreamReachesTheOverride:
    # Each case enters through the upstream method that calls our override, so a
    # rename surfaces here rather than leaving the direct-call tests above green.

    def test_start_load_kv_reaches_the_per_shard_read(self):
        # Upstream's start_load_kv calls _read_blocks_for_req; if that call
        # moves, every transfer falls back to the whole-engine path.
        w = TestShardReadPath._read_worker(pp_size=2)
        w._logical_to_kernel_block_ids = lambda ids, _n: ids
        w._handshake_lock = threading.RLock()
        w._ready_requests = queue.Queue()
        meta = TestShardReadPath._meta([[1, 2]], [[3, 4]])
        meta.local_block_ids = [[1, 2]]

        NixlPullConnectorWorker.start_load_kv(w, MagicMock(reqs_to_recv={"r0": meta}))

        assert w.nixl_wrapper.make_prepped_xfer.call_count == 2
        assert len(w._recving_transfers["r0"]) == 2

    def test_upstream_read_path_reaches_our_desc_ids(self):
        # Upstream's _read_blocks calls _compute_desc_ids, and our single-stage
        # delegation runs it; if that call moves, SWA groups read Full-length
        # descriptors.
        w = TestShardReadPath._read_worker(pp_size=1)
        w._overlapping_ranks = {}  # nothing narrowed -> delegate to upstream
        window_mode(w, 2)
        # put one id per block, which is the layout this case is written for.
        w._kv_per_block = 1
        w._chunk_grid = None  # no chunk range: the two ranges as before
        w._request_tail = None
        w._group_specs = [_sliding_window_spec()]
        w.num_regions = 2
        w.engine_id = "local"
        w.src_xfer_handles_by_block_size = {16: 900}
        w.block_size = 16
        w.src_xfer_handles_by_tp_ratio = {}
        w.tp_rank = 0
        w.use_mla = False
        w.tp_mappings = {
            "eng": TPMapping(
                source_ranks_per_group=((0,),),
                all_source_ranks=(0,),
                rank_to_attention_slot={0: 0},
                rank_offset_factor=0,
            )
        }

        TestShardReadPath._read(w, "r0", TestShardReadPath._meta([[1]], [[1]]))

        # The SWA descs live in the second range, which starts past every id
        # upstream's own formula can produce.
        ids = w.nixl_wrapper.make_prepped_xfer.call_args.args[2]
        assert min(ids) >= w.num_regions * w.dst_num_blocks["eng"]

    def test_a_queued_failure_reaches_our_failure_report(self):
        # Upstream drains the failures its handshake thread queued through our
        # _handle_failed_transfer, by keyword, and asks it not to count them as
        # transfer failures a second time.
        w = TestShardReadPath._read_worker(pp_size=1)
        w.tp_rank = 0
        w._reqs_to_send = {}
        w._recving_metadata["r0"] = TestShardReadPath._meta([[1]], [[1]])
        w._failed_recv_reqs.put("r0")
        w.xfer_stats = MagicMock(spec=NixlKVConnectorStats)

        assert w.get_transfer_results().failed_recving == {"r0"}
        w.xfer_stats.record_failed_transfer.assert_not_called()
        # Only our override marks the peer for a fresh handshake.
        assert "eng" not in w._remote_agents
        # Past every step of upstream's teardown that can raise: one that failed
        # partway is caught and drops only the agent.
        assert "eng" not in w._engine_clock_offset


class TestFailedRead:
    # A dead link fails a request's per-stage handles in separate polls, and
    # leaves the peer known, so upstream never re-dials it.

    @staticmethod
    def _polling_worker():
        w = TestShardReadPath._read_worker(pp_size=2)
        w.tp_rank = 0
        w._reqs_to_send = {}
        w.nixl_wrapper.get_new_notifs.return_value = {}
        w.nixl_wrapper.make_prepped_xfer.side_effect = [1, 2]
        meta = TestShardReadPath._meta([[1, 2]], [[3, 4]])
        w._recving_metadata["r0"] = meta
        TestShardReadPath._read(w, "r0", meta)
        return w

    def test_a_peer_is_dropped_only_once_its_handles_drain(self):
        # Releasing a descriptor list under a live handle would fault the agent.
        w = self._polling_worker()
        w.nixl_wrapper.check_xfer_state.side_effect = lambda h: (
            "ERR" if h == 1 else "PROC"
        )
        w.get_transfer_results()
        assert "eng" in w._remote_agents

        w.nixl_wrapper.check_xfer_state.side_effect = None
        w.nixl_wrapper.check_xfer_state.return_value = "ERR"
        assert w.get_transfer_results().finished_recving == {"r0"}
        assert "eng" not in w._remote_agents

    def test_a_dead_peer_is_dropped_so_the_next_request_re_handshakes(self):
        w = self._polling_worker()
        w.nixl_wrapper.check_xfer_state.return_value = "ERR"
        w.get_transfer_results()
        assert "eng" not in w._remote_agents
        assert w._engines_to_rehandshake == set()


class TestLocalLinkDown:
    @staticmethod
    def _worker(monkeypatch, sysfs):
        w = TestShardReadPath._read_worker(pp_size=2)
        w.tp_rank = 0
        w._reqs_to_send = {}
        w.nixl_wrapper.get_new_notifs.return_value = {}
        setattr_in_package(monkeypatch, _SYS_CLASS_NET=sysfs)
        return w

    def test_all_links_down_fails_requests_without_a_dial(self, monkeypatch, tmp_path):
        w = self._worker(monkeypatch, fake_sysfs_net(tmp_path, ens1="down"))
        w.get_transfer_results()
        w._remote_agents = {}
        dial = MagicMock(return_value=None)
        monkeypatch.setattr(NixlBaseConnectorWorker, "_ensure_handshake", dial)
        with pytest.raises(RuntimeError, match="local RDMA link"):
            w._ensure_handshake("eng", "host", 1234, 1, 2, False).result()
        dial.assert_not_called()

    def test_a_refused_handshake_is_counted_once_as_a_handshake(
        self, monkeypatch, tmp_path
    ):
        # A request waiting on a refused handshake fails as a handshake once and
        # is not counted again as a transfer.
        w = self._worker(monkeypatch, fake_sysfs_net(tmp_path, ens1="down"))
        w._link_down_exit_s = 0  # the option's default: never exit
        w.get_transfer_results()
        w.xfer_stats = MagicMock(spec=NixlKVConnectorStats)
        meta = TestShardReadPath._meta([[1, 2]], [[3, 4]])
        w._recving_metadata["r0"] = meta
        w._remote_agents = {}

        w._background_nixl_handshake("r0", "eng", meta)

        assert w.get_transfer_results().failed_recving == {"r0"}
        w.xfer_stats.record_failed_handshake.assert_called_once()
        w.xfer_stats.record_failed_transfer.assert_not_called()

    def test_a_refusal_upstream_would_not_have_dialled_is_not_counted(
        self, monkeypatch, tmp_path
    ):
        # Guard: heartbeats ask for a connected engine every step, and an engine
        # whose handshake is in flight is asked again by each request on it.
        w = self._worker(monkeypatch, fake_sysfs_net(tmp_path, ens1="down"))
        w.get_transfer_results()
        w.xfer_stats = MagicMock(spec=NixlKVConnectorStats)
        w._handshake_futures = {"pending": Future()}

        for engine_id in ("eng", "pending"):
            with pytest.raises(RuntimeError, match="local RDMA link"):
                w._ensure_handshake(engine_id, "host", 1234, 1).result()

        w.xfer_stats.record_failed_handshake.assert_not_called()

    def test_a_handshake_on_a_live_link_is_left_to_upstream_to_count(
        self, monkeypatch, tmp_path
    ):
        # Guard: a dial on a live link is upstream's to count when it fails.
        w = self._worker(monkeypatch, fake_sysfs_net(tmp_path, ens1="up"))
        w.get_transfer_results()
        w.xfer_stats = MagicMock(spec=NixlKVConnectorStats)
        dial = MagicMock(return_value=None)
        monkeypatch.setattr(NixlBaseConnectorWorker, "_ensure_handshake", dial)

        assert w._ensure_handshake("new", "host", 1234, 1) is None
        dial.assert_called_once_with("new", "host", 1234, 1)
        w.xfer_stats.record_failed_handshake.assert_not_called()

    def test_a_live_spare_link_is_not_down(self, monkeypatch, tmp_path):
        w = self._worker(monkeypatch, fake_sysfs_net(tmp_path, ens1="down", ens2="up"))
        w.get_transfer_results()
        assert w._link_down_since is None

    def test_a_device_gone_mid_read_counts_as_absent(self, monkeypatch, tmp_path):
        sysfs = fake_sysfs_net(tmp_path, ens1="down", ens2="up")
        (sysfs / "ens2" / "operstate").unlink()
        w = self._worker(monkeypatch, sysfs)
        w.get_transfer_results()
        assert w._link_down_since is not None

    def test_a_host_without_a_physical_link_is_never_down(self, monkeypatch, tmp_path):
        # Otherwise a host without RDMA would refuse every handshake.
        w = self._worker(monkeypatch, fake_sysfs_net(tmp_path))
        w.get_transfer_results()
        assert w._link_down_since is None

    def test_a_producer_exits_once_the_links_stay_down(self, monkeypatch, tmp_path):
        w = self._worker(monkeypatch, fake_sysfs_net(tmp_path, ens1="down"))
        w._link_down_exit_s = 30.0
        w.get_transfer_results()
        assert w._link_down_since is not None

        w._link_down_since -= 29
        w.get_transfer_results()

        w._link_down_since -= 2
        with pytest.raises(RuntimeError, match="recycled"):
            w.get_transfer_results()


class TestReadMarksTheEngineActive:
    # TTL eviction (base, engine_ttl=3600s by default) tears a remote engine's
    # state down once its timestamp goes stale, so reading from it has to
    # refresh the timestamp -- on the notif-only path too.

    def test_read_marks_remote_active(self):
        w = TestShardReadPath._read_worker(pp_size=2)
        TestShardReadPath._read(w, "r0", TestShardReadPath._meta([[1, 2]], [[3, 4]]))
        assert "eng" in w._engine_last_active

    def test_prefix_hit_read_marks_remote_active(self):
        # A full prefix hit sends notifs only -- still activity.
        w = TestShardReadPath._read_worker(pp_size=2)
        TestShardReadPath._read(w, "r0", TestShardReadPath._meta([], [[3, 4]]))
        assert "eng" in w._engine_last_active


class TestAReadDeferredPastTheTeardown:
    # `_ready_requests` hands a read here a step after the handshake published
    # the agent, so a heartbeat can declare that engine gone in between and take
    # the descriptors with it.

    def test_upstream_re_handshakes_it_before_any_read(self):
        # Upstream's drain reads it straight away, and our read hands an engine
        # without an agent to upstream's, which handshakes it first.
        w = TestShardReadPath._read_worker(pp_size=1)
        meta = TestShardReadPath._meta([[1, 2]], [[3, 4]])
        w._recving_metadata["r0"] = meta
        w._ready_requests = queue.Queue()
        w._ready_requests.put(("r0", meta))
        w._remote_agents.pop("eng")
        w._background_nixl_handshake = MagicMock()

        NixlPullConnectorWorker.start_load_kv(w, MagicMock(reqs_to_recv={}))

        w._background_nixl_handshake.assert_called_once_with("r0", "eng", meta)
        assert w.nixl_wrapper.make_prepped_xfer.call_count == 0

    def test_a_peer_that_registered_again_is_handshaken_before_any_read(self):
        # Its agent still describes the KV cache it registered before.
        w = TestShardReadPath._read_worker(pp_size=1)
        meta = TestShardReadPath._meta([[1, 2]], [[3, 4]])
        meta.remote.registration_generation = 1
        w._recving_metadata["r0"] = meta
        w._cleanup_remote_engine = MagicMock(
            side_effect=lambda engine_id, **_: w._remote_agents.pop(engine_id)
        )
        w._background_nixl_handshake = MagicMock()

        w._read_blocks_for_req("r0", meta)

        w._background_nixl_handshake.assert_called_once_with("r0", "eng", meta)
        assert w._remote_registration_generations["eng"] == 1
        assert w.nixl_wrapper.make_prepped_xfer.call_count == 0

    def test_a_read_from_a_peer_gone_invalid_fails_without_a_dial(self):
        w = TestShardReadPath._read_worker(pp_size=1)
        meta = TestShardReadPath._meta([[1, 2]], [[3, 4]])
        w._recving_metadata["r0"] = meta
        w._invalid_remote_engines.add("eng")
        w._handle_failed_transfer = MagicMock()
        w._background_nixl_handshake = MagicMock()

        w._read_blocks_for_req("r0", meta)

        w._handle_failed_transfer.assert_called_once()
        w._background_nixl_handshake.assert_not_called()
        assert w.nixl_wrapper.make_prepped_xfer.call_count == 0

    def test_a_read_queued_for_a_failed_request_is_never_issued(self):
        # The engine is registered and a read for an already reported request is
        # still queued, as a handshake landing after the report leaves it; an
        # awaited read and a notification queued beside it still go out.
        w = TestShardReadPath._read_worker(pp_size=2)
        reported = TestShardReadPath._meta([[1, 2]], [[3, 4]])
        awaited = TestShardReadPath._meta([[5]], [[6]])
        notif = TestShardReadPath._meta([], [[9]])
        w._recving_metadata["r1"] = awaited
        w._ready_requests = queue.Queue()
        for entry in (("r0", reported), ("r1", awaited), ("r2", notif)):
            w._ready_requests.put(entry)

        w.xfer_stats = MagicMock(spec=NixlKVConnectorStats)

        NixlPullConnectorWorker.start_load_kv(w, MagicMock(reqs_to_recv={}))

        assert set(w._recving_transfers) == {"r1"}
        assert w.nixl_wrapper.send_notif.call_count == 2
        # A skipped read is not a second failure for a request already reported.
        assert w._recv_failures == set()
        assert w._engines_to_rehandshake == set()
        w.xfer_stats.record_failed_transfer.assert_not_called()

    def test_nor_through_upstreams_whole_engine_read(self, monkeypatch):
        # The same reported read for an engine nothing narrows, whose reads go
        # through upstream's route.
        w = TestShardReadPath._read_worker(pp_size=1)
        w._overlapping_ranks = {}
        upstream_read = MagicMock()
        monkeypatch.setattr(
            NixlPullConnectorWorker, "_read_blocks_for_req", upstream_read
        )
        w._ready_requests = queue.Queue()
        w._ready_requests.put(("r0", TestShardReadPath._meta([[1, 2]], [[3, 4]])))

        NixlPullConnectorWorker.start_load_kv(w, MagicMock(reqs_to_recv={}))

        upstream_read.assert_not_called()
