"""656B compact row gather/refill in CATLASS-DSL.

Semantics mirror vllm-ascend's HiSparse ``gather_rows_kernel``
(``vllm_ascend/ops/triton/hisparse.py``):

* compact-plan mode (``counts``): copy slots ``col < clamp(counts[row], 0, TOP_K)``;
* miss-mask mode (``mask``): copy every slot whose mask entry is non-zero;
* both modes skip rows where ``state[row] < 0`` (padding) and only copy when
  ``source >= 0`` and ``0 <= destination < HOT_ROWS``;
* the mask mode optionally writes the attention row index
  ``destination // HOT_BLOCK * ATTENTION_BLOCK + destination % HOT_BLOCK``
  (or ``-1`` for invalid/padding slots) into ``attention``.

Rows are copied through MTE2 Host->UB and MTE3 UB->Hot.

Divergence from the Triton kernel: a source slot ``>= HOST_ROWS`` is skipped
instead of zero-filled; the solve never emits such slots (invalid slots are
``-1``).

The kernel is adapted from package-catlass-gather-qsfa.
"""

from __future__ import annotations

import torch

import catlass.tla as tla

UB_ALIGNMENT = 256
MAX_BUFFERS = 4
VL = 64


def _matrix_tile(tensor, row, col, rows, cols):
    return tla.get_tile(tensor, tla.make_coord(row, col), tla.make_shape(rows, cols))


@tla.jit
def _attention_values(att_mat, top_k, hot_shift, attention_shift, hot_mask):
    """Rewrite a destination row (UB) into attention indices, in place."""
    with tla.vec.func(mode="simd"):
        neg_one = tla.full(-1, dtype=tla.Int32)
        zero = tla.full(0, dtype=tla.Int32)
        lane_mask = tla.full(hot_mask, dtype=tla.Int32)
        for chunk in tla.range(top_k // VL):
            d = _matrix_tile(att_mat, 0, chunk * VL, 1, VL).load()
            value = tla.shift_left(tla.shift_right(d, hot_shift), attention_shift)
            value = value + tla.bitwise_and(d, lane_mask)
            value = tla.where(tla.cmp(d, zero, mode="ge"), value, neg_one)
            _matrix_tile(att_mat, 0, chunk * VL, 1, VL).store(value)


@tla.jit
def _attention_fill(att_mat, top_k):
    """Fill an attention row with the invalid sentinel."""
    with tla.vec.func(mode="simd"):
        neg_one = tla.full(-1, dtype=tla.Int32)
        for chunk in tla.range(top_k // VL):
            _matrix_tile(att_mat, 0, chunk * VL, 1, VL).store(neg_one)


@tla.kernel
def gather_rows_kernel(
    host: tla.Tensor,
    hot: tla.Tensor,
    source: tla.Tensor,
    destination: tla.Tensor,
    counts: tla.Tensor,
    state: tla.Tensor,
    HOST_ROWS: tla.Constexpr[int],
    HOT_ROWS: tla.Constexpr[int],
    ROW_BYTES: tla.Constexpr[int],
    HOT_BLOCK: tla.Constexpr[int],
    HOT_STRIDE_BYTES: tla.Constexpr[int],
    TOP_K: tla.Constexpr[int],
    BUFS: tla.Constexpr[int],
    BLOCKS_PER_ROW: tla.Constexpr[int],
    HAS_STATE: tla.Constexpr[bool] = False,
) -> None:
    row_layout = tla.make_layout(
        tla.make_shape(1, ROW_BYTES),
        tla.make_stride(ROW_BYTES, 1),
        origin_shape=tla.make_shape(1, ROW_BYTES),
    )
    padded_row_bytes = ((ROW_BYTES + 255) // 256) * 256
    buffers = [None] * BUFS
    mutexes = [None] * BUFS
    for bi in tla.range_constexpr(BUFS):
        ptr = tla.allocate(padded_row_bytes, tla.Int8, tla.AddressSpace.ub, UB_ALIGNMENT)
        buffers[bi] = tla.make_tensor(ptr, row_layout)
        mutexes[bi] = tla.mutex(resource="gather_row", id=bi)

    rows = counts.origin_shape[0]
    gid = tla.arch.block_idx()
    blocks = tla.arch.block_num()
    row_lane = gid % BLOCKS_PER_ROW
    first_row = gid // BLOCKS_PER_ROW
    row_step = blocks // BLOCKS_PER_ROW
    group_stride = BLOCKS_PER_ROW * BUFS
    zero = 0

    with tla.vector():
        for row in tla.range(first_row, rows, row_step):
            count = counts[row]
            if count < zero:
                count = zero
            if count > TOP_K:
                count = TOP_K
            if tla.const_expr(HAS_STATE):
                if state[row] < zero:
                    count = zero
            groups = (count + group_stride - 1) // group_stride
            for group in tla.range(groups):
                for bi in tla.range_constexpr(BUFS):
                    col = row_lane + (group * BUFS + bi) * BLOCKS_PER_ROW
                    if col < count:
                        src = source[row, col]
                        dst = destination[row, col]
                        if src >= zero:
                            if dst >= zero:
                                if dst < HOT_ROWS:
                                    if src < HOST_ROWS:
                                        src_offset = src.to(tla.Int64) * tla.Int64(ROW_BYTES)
                                        dst_offset = (
                                            dst.to(tla.Int64) // tla.Int64(HOT_BLOCK)
                                        ) * tla.Int64(HOT_STRIDE_BYTES) + (
                                            dst.to(tla.Int64) % tla.Int64(HOT_BLOCK)
                                        ) * tla.Int64(ROW_BYTES)
                                        gm_src = tla.make_tensor(host.ptr + src_offset, row_layout)
                                        gm_dst = tla.make_tensor(hot.ptr + dst_offset, row_layout)
                                        mutexes[bi].lock(pipe=tla.pipes.MTE2)
                                        tla.copy(buffers[bi], gm_src)
                                        mutexes[bi].unlock(pipe=tla.pipes.MTE2)
                                        mutexes[bi].lock(pipe=tla.pipes.MTE3)
                                        tla.copy(gm_dst, buffers[bi])
                                        mutexes[bi].unlock(pipe=tla.pipes.MTE3)


@tla.jit
def _mask_one(host, hot, source, destination, mask, row, col, state_ok, buffer, mutex,
              HOST_ROWS, HOT_ROWS, ROW_BYTES, HOT_BLOCK, HOT_STRIDE_BYTES,
              CONTIGUOUS, HAS_STATE):
    zero = 0
    copy = mask[row, col].to(tla.Int32) != zero
    src = source[row, col]
    dst = destination[row, col]
    if tla.const_expr(HAS_STATE):
        copy = copy and state_ok
    if copy:
        if src >= zero:
            if dst >= zero:
                if dst < HOT_ROWS:
                    if src < HOST_ROWS:
                        row_layout = tla.make_layout(
                            tla.make_shape(1, ROW_BYTES),
                            tla.make_stride(ROW_BYTES, 1),
                            origin_shape=tla.make_shape(1, ROW_BYTES),
                        )
                        src_offset = src.to(tla.Int64) * tla.Int64(ROW_BYTES)
                        if tla.const_expr(CONTIGUOUS):
                            dst_offset = dst.to(tla.Int64) * tla.Int64(ROW_BYTES)
                        else:
                            dst_offset = (
                                dst.to(tla.Int64) // tla.Int64(HOT_BLOCK)
                            ) * tla.Int64(HOT_STRIDE_BYTES) + (
                                dst.to(tla.Int64) % tla.Int64(HOT_BLOCK)
                            ) * tla.Int64(ROW_BYTES)
                        gm_src = tla.make_tensor(host.ptr + src_offset, row_layout)
                        gm_dst = tla.make_tensor(hot.ptr + dst_offset, row_layout)
                        mutex.lock(pipe=tla.pipes.MTE2)
                        tla.copy(buffer, gm_src)
                        mutex.unlock(pipe=tla.pipes.MTE2)
                        mutex.lock(pipe=tla.pipes.MTE3)
                        tla.copy(gm_dst, buffer)
                        mutex.unlock(pipe=tla.pipes.MTE3)


@tla.jit
def _mask_group4(host, hot, source, destination, mask, row, base, state_ok,
                 group_buf, group_mutex,
                 buf0, mut0, buf1, mut1, buf2, mut2, buf3, mut3,
                 HOST_ROWS, HOT_ROWS, ROW_BYTES, HOT_BLOCK, HOT_STRIDE_BYTES,
                 CONTIGUOUS, HAS_STATE):
    """Copy four consecutive slots in one DMA when the run is contiguous."""
    zero = 0
    m0 = mask[row, base].to(tla.Int32) != zero
    m1 = mask[row, base + 1].to(tla.Int32) != zero
    m2 = mask[row, base + 2].to(tla.Int32) != zero
    m3 = mask[row, base + 3].to(tla.Int32) != zero
    s0 = source[row, base]
    s1 = source[row, base + 1]
    s2 = source[row, base + 2]
    s3 = source[row, base + 3]
    d0 = destination[row, base]
    d1 = destination[row, base + 1]
    d2 = destination[row, base + 2]
    d3 = destination[row, base + 3]
    ok = m0 and m1 and m2 and m3
    if tla.const_expr(HAS_STATE):
        ok = ok and state_ok
    consecutive = (
        (s1 == s0 + 1) and (s2 == s0 + 2) and (s3 == s0 + 3)
        and (d1 == d0 + 1) and (d2 == d0 + 2) and (d3 == d0 + 3)
    )
    in_range = (s0 >= zero) and (d0 >= zero) and (s0 + 3 < HOST_ROWS) and (d0 + 3 < HOT_ROWS)
    same_block = True
    if tla.const_expr(not CONTIGUOUS):
        same_block = (d0 // HOT_BLOCK) == ((d0 + 3) // HOT_BLOCK)
    if ok and consecutive and in_range and same_block:
        group_layout = tla.make_layout(
            tla.make_shape(1, 4 * ROW_BYTES),
            tla.make_stride(4 * ROW_BYTES, 1),
            origin_shape=tla.make_shape(1, 4 * ROW_BYTES),
        )
        src_offset = s0.to(tla.Int64) * tla.Int64(ROW_BYTES)
        if tla.const_expr(CONTIGUOUS):
            dst_offset = d0.to(tla.Int64) * tla.Int64(ROW_BYTES)
        else:
            dst_offset = (
                d0.to(tla.Int64) // tla.Int64(HOT_BLOCK)
            ) * tla.Int64(HOT_STRIDE_BYTES) + (
                d0.to(tla.Int64) % tla.Int64(HOT_BLOCK)
            ) * tla.Int64(ROW_BYTES)
        gm_src = tla.make_tensor(host.ptr + src_offset, group_layout)
        gm_dst = tla.make_tensor(hot.ptr + dst_offset, group_layout)
        group_mutex.lock(pipe=tla.pipes.MTE2)
        tla.copy(group_buf, gm_src)
        group_mutex.unlock(pipe=tla.pipes.MTE2)
        group_mutex.lock(pipe=tla.pipes.MTE3)
        tla.copy(gm_dst, group_buf)
        group_mutex.unlock(pipe=tla.pipes.MTE3)
    else:
        _mask_one(host, hot, source, destination, mask, row, base, state_ok,
                  buf0, mut0, HOST_ROWS, HOT_ROWS, ROW_BYTES, HOT_BLOCK,
                  HOT_STRIDE_BYTES, CONTIGUOUS, HAS_STATE)
        _mask_one(host, hot, source, destination, mask, row, base + 1, state_ok,
                  buf1, mut1, HOST_ROWS, HOT_ROWS, ROW_BYTES, HOT_BLOCK,
                  HOT_STRIDE_BYTES, CONTIGUOUS, HAS_STATE)
        _mask_one(host, hot, source, destination, mask, row, base + 2, state_ok,
                  buf2, mut2, HOST_ROWS, HOT_ROWS, ROW_BYTES, HOT_BLOCK,
                  HOT_STRIDE_BYTES, CONTIGUOUS, HAS_STATE)
        _mask_one(host, hot, source, destination, mask, row, base + 3, state_ok,
                  buf3, mut3, HOST_ROWS, HOT_ROWS, ROW_BYTES, HOT_BLOCK,
                  HOT_STRIDE_BYTES, CONTIGUOUS, HAS_STATE)


@tla.kernel
def gather_rows_mask_kernel(
    host: tla.Tensor,
    hot: tla.Tensor,
    source: tla.Tensor,
    destination: tla.Tensor,
    mask: tla.Tensor,
    attention: tla.Tensor,
    state: tla.Tensor,
    HOST_ROWS: tla.Constexpr[int],
    HOT_ROWS: tla.Constexpr[int],
    ROW_BYTES: tla.Constexpr[int],
    HOT_BLOCK: tla.Constexpr[int],
    HOT_STRIDE_BYTES: tla.Constexpr[int],
    CONTIGUOUS: tla.Constexpr[bool],
    TOP_K: tla.Constexpr[int],
    ATTENTION_BLOCK: tla.Constexpr[int],
    HOT_SHIFT: tla.Constexpr[int],
    ATTENTION_SHIFT: tla.Constexpr[int],
    BUFS: tla.Constexpr[int],
    BLOCKS_PER_ROW: tla.Constexpr[int],
    HAS_ATTENTION: tla.Constexpr[bool] = False,
    HAS_STATE: tla.Constexpr[bool] = False,
) -> None:
    row_layout = tla.make_layout(
        tla.make_shape(1, ROW_BYTES),
        tla.make_stride(ROW_BYTES, 1),
        origin_shape=tla.make_shape(1, ROW_BYTES),
    )
    padded_row_bytes = ((ROW_BYTES + 255) // 256) * 256
    buffers = [None] * BUFS
    mutexes = [None] * BUFS
    for bi in tla.range_constexpr(BUFS):
        ptr = tla.allocate(padded_row_bytes, tla.Int8, tla.AddressSpace.ub, UB_ALIGNMENT)
        buffers[bi] = tla.make_tensor(ptr, row_layout)
        mutexes[bi] = tla.mutex(resource="gather_row", id=bi)
    att_mutex = tla.mutex(resource="gather_att", id=BUFS)
    group_mutex_a = tla.mutex(resource="gather_group_a", id=BUFS + 1)
    group_mutex_b = tla.mutex(resource="gather_group_b", id=BUFS + 2)
    group_layout = tla.make_layout(
        tla.make_shape(1, 4 * ROW_BYTES),
        tla.make_stride(4 * ROW_BYTES, 1),
        origin_shape=tla.make_shape(1, 4 * ROW_BYTES),
    )
    group_a = tla.make_tensor(
        tla.allocate(4 * ROW_BYTES, tla.Int8, tla.AddressSpace.ub, UB_ALIGNMENT),
        group_layout,
    )
    group_b = tla.make_tensor(
        tla.allocate(4 * ROW_BYTES, tla.Int8, tla.AddressSpace.ub, UB_ALIGNMENT),
        group_layout,
    )
    att_gm_layout = tla.make_layout(
        tla.make_shape(1, TOP_K),
        tla.make_stride(TOP_K, 1),
        layoutTag=tla.arch.RowMajor,
    )
    if tla.const_expr(HAS_ATTENTION):
        att_ptr = tla.allocate(TOP_K, tla.Int32, tla.AddressSpace.ub, UB_ALIGNMENT)
        att_mat = tla.make_tensor(
            att_ptr,
            tla.make_layout(
                tla.make_shape(1, TOP_K),
                tla.make_stride(TOP_K, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )

    rows = mask.origin_shape[0]
    top_k = mask.origin_shape[1]
    gid = tla.arch.block_idx()
    blocks = tla.arch.block_num()
    row_lane = gid % BLOCKS_PER_ROW
    first_row = gid // BLOCKS_PER_ROW
    row_step = blocks // BLOCKS_PER_ROW
    span = (TOP_K + BLOCKS_PER_ROW - 1) // BLOCKS_PER_ROW
    zero = 0

    with tla.vector():
        for row in tla.range(first_row, rows, row_step):
            state_ok = True
            if tla.const_expr(HAS_STATE):
                state_ok = state[row] >= zero
            start = row_lane * span
            end = start + span
            if end > top_k:
                end = top_k
            if end < start:
                end = start
            if tla.const_expr(HAS_ATTENTION):
                row_offset = row * TOP_K
                gm_dst_row = tla.make_tensor(destination.ptr + row_offset, att_gm_layout)
                gm_att_row = tla.make_tensor(attention.ptr + row_offset, att_gm_layout)
                att_mutex.lock(pipe=tla.pipes.MTE2)
                tla.copy(att_mat, gm_dst_row)
                att_mutex.unlock(pipe=tla.pipes.MTE2)
                att_mutex.lock(pipe=tla.pipes.VECTOR)
                if tla.const_expr(HAS_STATE):
                    if state_ok:
                        _attention_values(
                            att_mat, top_k, HOT_SHIFT, ATTENTION_SHIFT, HOT_BLOCK - 1
                        )
                    else:
                        _attention_fill(att_mat, top_k)
                else:
                    _attention_values(
                        att_mat, top_k, HOT_SHIFT, ATTENTION_SHIFT, HOT_BLOCK - 1
                    )
                att_mutex.unlock(pipe=tla.pipes.VECTOR)
                att_mutex.lock(pipe=tla.pipes.MTE3)
                tla.copy(gm_att_row, att_mat)
                att_mutex.unlock(pipe=tla.pipes.MTE3)
            pairs = (end - start) // 8
            for pair in tla.range(pairs):
                base = start + pair * 8
                _mask_group4(
                    host, hot, source, destination, mask, row, base, state_ok,
                    group_a, group_mutex_a,
                    buffers[0], mutexes[0], buffers[1], mutexes[1],
                    buffers[2], mutexes[2], buffers[3 % BUFS], mutexes[3 % BUFS],
                    HOST_ROWS, HOT_ROWS, ROW_BYTES, HOT_BLOCK, HOT_STRIDE_BYTES,
                    CONTIGUOUS, HAS_STATE,
                )
                _mask_group4(
                    host, hot, source, destination, mask, row, base + 4, state_ok,
                    group_b, group_mutex_b,
                    buffers[0], mutexes[0], buffers[1], mutexes[1],
                    buffers[2], mutexes[2], buffers[3 % BUFS], mutexes[3 % BUFS],
                    HOST_ROWS, HOT_ROWS, ROW_BYTES, HOT_BLOCK, HOT_STRIDE_BYTES,
                    CONTIGUOUS, HAS_STATE,
                )
            tail = start + pairs * 8
            for t in tla.range_constexpr(8):
                col_t = tail + t
                if col_t < end:
                    _mask_one(
                        host, hot, source, destination, mask, row, col_t, state_ok,
                        buffers[t % BUFS], mutexes[t % BUFS],
                        HOST_ROWS, HOT_ROWS, ROW_BYTES, HOT_BLOCK,
                        HOT_STRIDE_BYTES, CONTIGUOUS, HAS_STATE,
                    )

_COMPILED: dict[tuple[int, ...], object] = {}


def _bind_raw_u8(address: int, rows: int, row_bytes: int) -> tla.Tensor:
    ptr = tla.make_ptr(tla.Int8, int(address), tla.AddressSpace.gm)
    layout = tla.make_layout(
        tla.make_shape(rows, row_bytes),
        tla.make_stride(row_bytes, 1),
        layoutTag=tla.arch.RowMajor,
    )
    return tla.make_tensor(ptr, layout)


def _bind_tensor(buffer, shape) -> tla.Tensor:
    if not buffer.is_contiguous():
        raise ValueError("gather tensors must be contiguous")
    ptr = tla.make_ptr(
        tla.Int8 if buffer.dtype.is_floating_point is False and buffer.element_size() == 1 else tla.Int32,
        int(buffer.data_ptr()),
        tla.AddressSpace.gm,
    )
    if len(shape) == 1:
        layout = tla.make_layout(
            tla.make_shape(shape[0]), tla.make_stride(1), layoutTag=tla.arch.RowMajor
        )
    else:
        layout = tla.make_layout(
            tla.make_shape(shape[0], shape[1]),
            tla.make_stride(shape[1], 1),
            layoutTag=tla.arch.RowMajor,
        )
    return tla.make_tensor(ptr, layout)


def _default_blocks() -> int:
    return int(torch.npu.get_device_properties(torch.npu.current_device()).vector_core_num)


def _bind_common(host_device_address, hot, source, destination, host_rows, row_bytes,
                 hot_rows, hot_block, hot_stride_bytes, hot_offset_bytes):
    host_t = _bind_raw_u8(host_device_address, host_rows, row_bytes)
    pages = max(1, hot_rows // hot_block)
    hot_span_bytes = (pages - 1) * hot_stride_bytes + hot_block * row_bytes
    hot_t = _bind_raw_u8(hot.data_ptr() + hot_offset_bytes, 1, hot_span_bytes)
    src_t = _bind_tensor(source, tuple(source.shape))
    dst_t = _bind_tensor(destination, tuple(destination.shape))
    return host_t, hot_t, src_t, dst_t


def run(
    host_device_address: int,
    hot,
    source,
    destination,
    counts,
    *,
    host_rows: int,
    row_bytes: int,
    hot_rows: int,
    hot_block: int,
    hot_stride_bytes: int,
    hot_offset_bytes: int = 0,
    topk: int | None = None,
    block_num: int | None = None,
    buffers: int = MAX_BUFFERS,
    blocks_per_row: int | None = None,
    state=None,
):
    """Compact-plan gather (vllm ``counts`` mode). Mutates ``hot`` in place."""
    if buffers < 1 or buffers > MAX_BUFFERS:
        raise ValueError("buffers must be in [1, %d]" % MAX_BUFFERS)
    if source.dtype != torch.int32 or destination.dtype != torch.int32:
        raise ValueError("source and destination must be int32")
    if counts.dtype != torch.int32:
        raise ValueError("counts must be int32")
    if state is not None and state.dtype != torch.int32:
        raise ValueError("state must be int32")
    rows, source_topk = source.shape
    topk = source_topk if topk is None else topk
    if state is not None and tuple(state.shape) != (rows,):
        raise ValueError("state must be [rows]")
    if rows == 0:
        return hot
    host_t, hot_t, src_t, dst_t = _bind_common(
        host_device_address, hot, source, destination, host_rows, row_bytes,
        hot_rows, hot_block, hot_stride_bytes, hot_offset_bytes)
    cnt_t = _bind_tensor(counts, tuple(counts.shape))
    state_t = _bind_tensor(state if state is not None else counts, tuple(counts.shape))
    has_state = bool(state is not None)
    if block_num is None:
        block_num = _default_blocks()
    if blocks_per_row is None:
        # Compact plans pack their misses into a few rows, so a single lane per
        # row leaves most vector cores idle; a floor of 8 lanes also improves
        # dense plans (fewer rows per block). Small row counts take the ceil
        # so every core still gets a lane when the plan has few rows.
        blocks_per_row = max(8, (block_num + rows - 1) // rows)
        blocks_per_row = min(blocks_per_row, max(1, block_num))
    if blocks_per_row < 1:
        raise ValueError("blocks_per_row must be positive")
    launch_blocks = min(block_num, rows * blocks_per_row)
    key = (
        host_rows, hot_rows, row_bytes, hot_block, hot_stride_bytes,
        hot_offset_bytes, rows, topk, buffers, blocks_per_row, has_state,
    )
    artifact = _COMPILED.get(key)
    if artifact is None:
        artifact = tla.compile(
            gather_rows_kernel, host_t, hot_t, src_t, dst_t, cnt_t, state_t,
            host_rows, hot_rows, row_bytes, hot_block, hot_stride_bytes,
            topk, buffers, blocks_per_row, has_state,
            options="--npu-arch 3510",
        )
        _COMPILED[key] = artifact
    artifact(host_t, hot_t, src_t, dst_t, cnt_t, state_t, block_num=launch_blocks)
    return hot


def gather_rows(
    host_device_address: int,
    hot,
    source,
    destination,
    counts=None,
    mask=None,
    state=None,
    attention=None,
    attention_block: int = 0,
    *,
    host_rows: int,
    row_bytes: int,
    hot_rows: int,
    hot_block: int,
    hot_stride_bytes: int,
    hot_offset_bytes: int = 0,
    top_k: int | None = None,
    block_num: int | None = None,
    buffers: int = MAX_BUFFERS,
    blocks_per_row: int | None = None,
):
    """vllm HiSparse ``gather_rows`` semantics (counts or mask mode)."""
    if source.dtype != torch.int32 or destination.dtype != torch.int32:
        raise ValueError("source and destination must be int32")
    if counts is not None and counts.dtype != torch.int32:
        raise ValueError("counts must be int32")
    if state is not None and state.dtype != torch.int32:
        raise ValueError("state must be int32")
    if attention is not None and attention.dtype != torch.int32:
        raise ValueError("attention must be int32")
    if (counts is None) == (mask is None):
        raise ValueError("gather_rows requires exactly one of counts or mask")
    rows, source_topk = source.shape
    top_k = source_topk if top_k is None else top_k
    if rows == 0:
        return hot
    if destination.shape != source.shape:
        raise ValueError("destination must match source shape")
    if counts is not None:
        if attention is not None:
            raise ValueError("attention indices are only supported in mask mode")
        if tuple(counts.shape) != (rows,):
            raise ValueError("counts must be [rows]")
        return run(
            host_device_address, hot, source, destination, counts,
            host_rows=host_rows, row_bytes=row_bytes, hot_rows=hot_rows,
            hot_block=hot_block, hot_stride_bytes=hot_stride_bytes,
            hot_offset_bytes=hot_offset_bytes, topk=top_k,
            block_num=block_num, buffers=buffers,
            blocks_per_row=blocks_per_row, state=state)
    mask_u8 = mask
    if mask_u8.dtype == torch.bool:
        mask_u8 = mask_u8.contiguous().view(torch.uint8)
    elif mask_u8.dtype != torch.uint8:
        mask_u8 = (mask_u8 != 0).to(torch.uint8)
    if state is not None and tuple(state.shape) != (rows,):
        raise ValueError("state must be [rows]")
    if attention is not None and tuple(attention.shape) != (rows, top_k):
        raise ValueError("attention must match source shape")
    host_t, hot_t, src_t, dst_t = _bind_common(
        host_device_address, hot, source, destination, host_rows, row_bytes,
        hot_rows, hot_block, hot_stride_bytes, hot_offset_bytes)
    mask_t = _bind_tensor(mask_u8, tuple(mask_u8.shape))
    state_t = (
        _bind_tensor(state, tuple(state.shape))
        if state is not None
        else _bind_tensor(mask_u8, tuple(mask_u8.shape))
    )
    att_t = _bind_tensor(attention if attention is not None else mask_u8,
                         tuple(mask_u8.shape))
    has_state = bool(state is not None)
    has_attention = bool(attention is not None)
    contiguous = hot_stride_bytes == hot_block * row_bytes
    if has_attention:
        if attention_block < hot_block:
            raise ValueError("attention_block must cover a physical block")
        if hot_block & (hot_block - 1) or attention_block & (attention_block - 1):
            raise ValueError("hot_block and attention_block must be powers of two")
        hot_shift = hot_block.bit_length() - 1
        attention_shift = attention_block.bit_length() - 1
    else:
        hot_shift = 0
        attention_shift = 0
    if block_num is None:
        block_num = _default_blocks()
    if has_attention:
        # The attention row is produced and copied out by one block per row.
        blocks_per_row = 1
    elif blocks_per_row is None:
        blocks_per_row = max(1, block_num // rows) if rows <= block_num else 1
    if blocks_per_row < 1:
        raise ValueError("blocks_per_row must be positive")
    launch_blocks = min(block_num, rows * blocks_per_row)
    key = (
        host_rows, hot_rows, row_bytes, hot_block, hot_stride_bytes,
        hot_offset_bytes, rows, top_k, buffers, has_attention, has_state,
        attention_block, hot_shift, attention_shift, blocks_per_row,
    )
    artifact = _COMPILED.get(key)
    if artifact is None:
        artifact = tla.compile(
            gather_rows_mask_kernel, host_t, hot_t, src_t, dst_t, mask_t, att_t,
            state_t, host_rows, hot_rows, row_bytes, hot_block, hot_stride_bytes,
            contiguous, top_k, attention_block, hot_shift, attention_shift,
            buffers, blocks_per_row, has_attention, has_state,
            options="--npu-arch 3510",
        )
        _COMPILED[key] = artifact
    artifact(host_t, hot_t, src_t, dst_t, mask_t, att_t, state_t,
             block_num=launch_blocks)
    return hot
