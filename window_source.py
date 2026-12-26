"""window_source.py - Streaming binary window sources with double-buffered H2D DMA."""
from __future__ import annotations

import os
import threading

import numpy as np
import torch


class WindowSource:
    """Random windows over a corpus with HDD-friendly async slab pooling + double-buffered H2D DMA.

    For small files (<= 134 MB), loads once sequentially into RAM.
    For large files on HDD/SSD (e.g. 80 GB 20B-token binary), maintains an in-RAM pool of
    shuffled 16 MB sequential slabs and prefetches the next slab asynchronously in a background
    thread, eliminating random HDD seeks while preserving uniform corpus coverage.
    """

    def __init__(self, ids_path, mask_path, block, batch, device,
                 use_slab_pool=False, slab_tokens=4_194_304, pool_slabs=8):
        self.ids_path = str(ids_path)
        self.mask_path = str(mask_path) if mask_path and os.path.exists(mask_path) else None
        self.bs, self.batch = block, batch
        self.slab_tokens = slab_tokens
        self.pool_slabs = pool_slabs
        self._prefetch_thread = None
        self._prefetch_result = None
        self._pool_ids = None
        self._pool_mask = None

        file_bytes = os.path.getsize(self.ids_path)
        self.n = file_bytes // 4
        assert self.n > block + 2, f"{ids_path} too small"

        max_ram_preload_bytes = slab_tokens * pool_slabs * 4  # ~134 MB
        if file_bytes <= max_ram_preload_bytes:
            self.ids = np.fromfile(self.ids_path, dtype=np.int32)
            self.mask = np.fromfile(self.mask_path, dtype=np.int32) if self.mask_path else None
            self.mode = "ram"
        elif use_slab_pool and self.n >= slab_tokens + block + 2:
            self.ids = None
            self.mask = None
            self.mode = "slab"
            self._init_slabs()
        else:
            self.ids = np.memmap(self.ids_path, dtype=np.int32, mode="r")
            self.mask = np.memmap(self.mask_path, dtype=np.int32, mode="r") if self.mask_path else None
            self.mode = "memmap"

        self._hx = [torch.empty((batch, block), dtype=torch.long).pin_memory() for _ in range(2)]
        self._hy = [torch.empty((batch, block), dtype=torch.long).pin_memory() for _ in range(2)]
        self._dx = [torch.empty((batch, block), dtype=torch.long, device=device) for _ in range(2)]
        self._dy = [torch.empty((batch, block), dtype=torch.long, device=device) for _ in range(2)]
        self._ev = [torch.cuda.Event() for _ in range(2)]
        self._slot = 0
        if self.mask_path is not None:
            self._hm = [torch.empty((batch, block), dtype=torch.long).pin_memory() for _ in range(2)]
            self._dm = [torch.empty((batch, block), dtype=torch.long, device=device) for _ in range(2)]

    def _read_slab(self, slab_idx):
        start = int(slab_idx) * self.slab_tokens
        count = min(self.slab_tokens + self.bs + 1, self.n - start)
        with open(self.ids_path, "rb") as f:
            f.seek(start * 4)
            ids_arr = np.fromfile(f, dtype=np.int32, count=count)
        mask_arr = None
        if self.mask_path is not None:
            with open(self.mask_path, "rb") as fm:
                fm.seek(start * 4)
                mask_arr = np.fromfile(fm, dtype=np.int32, count=count)
        return ids_arr, mask_arr

    def _init_slabs(self):
        self._num_slabs = max(1, (self.n - self.bs - 1) // self.slab_tokens)
        self._pool_n = min(self.pool_slabs, self._num_slabs)
        self._slab_order = np.random.permutation(self._num_slabs).tolist()
        self._slab_cursor = 0
        self._replace_idx = 0
        self._batches_in_slab = 0
        self._swap_every = max(1, self.slab_tokens // max(1, self.batch * self.bs))

        self._pool_ids = []
        self._pool_mask = [] if self.mask_path is not None else None
        for _ in range(self._pool_n):
            idx = self._next_slab_id()
            ids_arr, mask_arr = self._read_slab(idx)
            self._pool_ids.append(ids_arr)
            if self._pool_mask is not None:
                self._pool_mask.append(mask_arr)
        if self._num_slabs > self._pool_n:
            self._start_prefetch()

    def _next_slab_id(self):
        if self._slab_cursor >= len(self._slab_order):
            self._slab_order = np.random.permutation(self._num_slabs).tolist()
            self._slab_cursor = 0
        idx = self._slab_order[self._slab_cursor]
        self._slab_cursor += 1
        return idx

    def _start_prefetch(self):
        next_id = self._next_slab_id()

        def _worker():
            self._prefetch_result = self._read_slab(next_id)

        self._prefetch_thread = threading.Thread(target=_worker, daemon=True)
        self._prefetch_thread.start()

    def _maybe_swap_slab(self):
        if self._num_slabs <= self._pool_n:
            return
        self._batches_in_slab += 1
        if self._batches_in_slab < self._swap_every:
            return
        self._batches_in_slab = 0
        if self._prefetch_thread is not None:
            self._prefetch_thread.join()
            ids_arr, mask_arr = self._prefetch_result
            self._prefetch_result = None
            self._prefetch_thread = None
            self._pool_ids[self._replace_idx] = ids_arr
            if self._pool_mask is not None:
                self._pool_mask[self._replace_idx] = mask_arr
            self._replace_idx = (self._replace_idx + 1) % self._pool_n
        self._start_prefetch()

    def get_slab_state(self):
        if self.mode != "slab":
            return None
        return {
            "slab_order": self._slab_order,
            "slab_cursor": self._slab_cursor,
            "replace_idx": self._replace_idx,
            "batches_in_slab": self._batches_in_slab,
        }

    def set_slab_state(self, state):
        if self.mode != "slab" or not state:
            return
        order = state.get("slab_order")
        if not order or len(order) != self._num_slabs:
            return
        self.close()
        self._slab_order = list(order)
        self._slab_cursor = int(state.get("slab_cursor", 0))
        self._replace_idx = int(state.get("replace_idx", 0)) % self._pool_n
        self._batches_in_slab = int(state.get("batches_in_slab", 0))
        # Refill pool ending right before current cursor so resume continues smoothly
        start_pos = max(0, self._slab_cursor - self._pool_n)
        for slot_i in range(self._pool_n):
            idx = self._slab_order[(start_pos + slot_i) % len(self._slab_order)]
            ids_arr, mask_arr = self._read_slab(idx)
            self._pool_ids[slot_i] = ids_arr
            if self._pool_mask is not None:
                self._pool_mask[slot_i] = mask_arr
        if self._num_slabs > self._pool_n:
            self._start_prefetch()

    def close(self):
        if self._prefetch_thread is not None:
            self._prefetch_thread.join()
            self._prefetch_thread = None
            self._prefetch_result = None

    def get_batch(self):
        if self.mode != "slab":
            starts = np.random.randint(0, self.n - self.bs - 1, size=(self.batch,), dtype=np.int64)
            return self.batch_at(starts)

        self._maybe_swap_slab()
        s = self._slot
        self._slot ^= 1
        self._ev[s].synchronize()

        hxn = self._hx[s].numpy()
        hyn = self._hy[s].numpy()
        bs = self.bs
        pool_n = len(self._pool_ids)
        slots = np.random.randint(0, pool_n, size=(self.batch,))
        positions = []
        for j, sl in enumerate(slots):
            arr = self._pool_ids[int(sl)]
            pos = int(np.random.randint(0, len(arr) - bs - 1))
            positions.append(pos)
            hxn[j] = arr[pos:pos + bs]
            hyn[j] = arr[pos + 1:pos + 1 + bs]

        self._dx[s].copy_(self._hx[s], non_blocking=True)
        self._dy[s].copy_(self._hy[s], non_blocking=True)
        if self._pool_mask is None:
            self._ev[s].record()
            return self._dx[s], self._dy[s], None

        # mask is aligned to the targets (same offsets as batch_at: [pos+1 : pos+1+bs])
        hmn = self._hm[s].numpy()
        for j, sl in enumerate(slots):
            pos = positions[j]
            hmn[j] = self._pool_mask[int(sl)][pos + 1:pos + 1 + bs]
        self._dm[s].copy_(self._hm[s], non_blocking=True)
        self._ev[s].record()
        return self._dx[s], self._dy[s], self._dm[s]

    def fixed_starts(self, n_batches, seed):
        """Window starts for n_batches batches, drawn once from a private RNG."""
        rng = np.random.RandomState(seed)
        return [rng.randint(0, self.n - self.bs - 1, size=(self.batch,), dtype=np.int64)
                for _ in range(n_batches)]

    def batch_at(self, starts):
        s = self._slot
        self._slot ^= 1
        self._ev[s].synchronize()

        starts_1d = np.asarray(starts, dtype=np.int64).reshape(-1)
        hxn = self._hx[s].numpy()
        hyn = self._hy[s].numpy()
        bs = self.bs
        for j, pos in enumerate(starts_1d):
            p = int(pos)
            hxn[j] = self.ids[p:p + bs]
            hyn[j] = self.ids[p + 1:p + 1 + bs]

        self._dx[s].copy_(self._hx[s], non_blocking=True)
        self._dy[s].copy_(self._hy[s], non_blocking=True)
        if self.mask is None:
            self._ev[s].record()
            return self._dx[s], self._dy[s], None

        hmn = self._hm[s].numpy()
        for j, pos in enumerate(starts_1d):
            p = int(pos)
            hmn[j] = self.mask[p + 1:p + 1 + bs]
        self._dm[s].copy_(self._hm[s], non_blocking=True)
        self._ev[s].record()
        return self._dx[s], self._dy[s], self._dm[s]


class SyntheticSource:
    """In-memory synthetic batch source so --bench works before preparing a dataset."""

    def __init__(self, vocab_size, block, batch, device):
        self.x = torch.randint(0, vocab_size, (batch, block), dtype=torch.long, device=device)
        self.y = torch.randint(0, vocab_size, (batch, block), dtype=torch.long, device=device)

    def get_batch(self):
        return self.x, self.y, None
