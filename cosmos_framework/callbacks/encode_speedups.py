# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Opt-in speedups for the frozen Wan2.2 video encoder in training (speed investigation).

Each option is off by default; with all off this callback changes nothing.

* ``graph``: replay the encoder as a CUDA graph, one graph per input shape. The graph holds the eager
  encoder's kernels in the same order, so its latents are expected to be bitwise identical; the host thread
  then queues ~2 launches per call instead of ~740 per clip.
* ``batch_clips`` (> 1): encode that many clips per encoder call instead of one. Fewer, larger kernels;
  cuDNN may pick other algorithms for the larger batch, so latents can differ at rounding level.
* ``overlap``: encode micro-batch i+1 while the model runs forward/backward on micro-batch i. The trainer's
  ``_next_step_batch`` fetches one batch ahead and queues the look-ahead batch's encode on a side CUDA stream;
  the training step of that batch waits on the side stream's event and uses the stored latents. The encoder
  computes exactly what ``OmniMoTModel._encode_vision_item`` would (same normalization, same ops), and it
  consumes no random numbers. Who queues the encode (``overlap_worker``): with ``graph`` the main thread
  replays the graph (two launches per clip), which keeps every cuDNN algorithm choice the main thread's;
  without ``graph`` a worker thread queues the eager encode (~740 launches per clip). cuDNN's benchmark cache
  is per thread, so with ``cudnn.benchmark`` on a worker thread can time and pick other convolution
  algorithms than the main thread: latents then differ at rounding level, as between two runs whose
  benchmarks picked differently.

Scope: the single-view video path this recipe uses (``num_views_per_vision_item is None``, uint8 clips,
no context parallelism, no VAE load balancing). Anything else falls back to the original encode.
"""

from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import torch

from cosmos_framework.utils import log
from cosmos_framework.utils.callback import Callback


class _GraphedWanEncode:
    """``WanVAE.encode`` replayed from a CUDA graph per (shape, dtype, device)."""

    def __init__(self, inner_encode):
        self._inner = inner_encode
        self._graphs: dict[tuple, tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor]] = {}
        self._lock = threading.Lock()

    def __call__(self, videos: torch.Tensor) -> torch.Tensor:
        key = (tuple(videos.shape), videos.dtype, videos.device)
        with self._lock:  # one replay at a time: the static buffers are shared
            entry = self._graphs.get(key)
            if entry is None:
                entry = self._graphs[key] = self._capture(videos)
            graph, static_in, static_out = entry
            static_in.copy_(videos)
            graph.replay()
            return static_out.clone()

    def _capture(self, videos: torch.Tensor):
        started = time.perf_counter()
        static_in = videos.clone()
        caller = torch.cuda.current_stream()
        side = torch.cuda.Stream(videos.device)
        side.wait_stream(caller)
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(2):  # warm-up outside the capture: lazy init, cuDNN algorithm choice, allocator
                self._inner(static_in)
        caller.wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        # thread_local: other threads (main training thread, pin-memory thread) keep issuing CUDA work
        with torch.no_grad(), torch.cuda.graph(graph, capture_error_mode="thread_local"):
            static_out = self._inner(static_in)
        log.critical(
            f"EncodeSpeedups: captured a CUDA graph of the video encoder for input {tuple(videos.shape)} "
            f"in {time.perf_counter() - started:.1f} s",
            rank0_only=False,
        )
        return graph, static_in, static_out


class EncodeSpeedups(Callback):
    def __init__(
        self,
        overlap: bool = False,
        graph: bool = False,
        overlap_worker: bool | None = None,
        batch_clips: int = 1,
        out_dir: str = "",
    ) -> None:
        super().__init__()
        self.overlap = bool(overlap)
        self.graph = bool(graph)
        # default: queue on the main thread when graphed (cheap), in a worker thread otherwise
        self.overlap_worker = (not self.graph) if overlap_worker is None else bool(overlap_worker)
        self.batch_clips = max(1, int(batch_clips))
        self.out_dir = out_dir
        self._model = None
        self._trainer = None
        self._executor: ThreadPoolExecutor | None = None
        self._side_stream: torch.cuda.Stream | None = None
        self._pending: dict[int, dict[str, Any]] = {}  # id(batch["video"]) -> {future, items}
        self._lookahead: tuple[Any, bool] | None = None
        self._original_encode_x0 = None
        self._stats: dict[str, float] = {}
        self._jsonl = None
        self._rank = 0
        self._events_lock = threading.Lock()
        self._timing_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

    # ---- setup -------------------------------------------------------------------------------
    def on_train_start(self, model, iteration: int = 0) -> None:
        if not (self.overlap or self.graph or self.batch_clips > 1):
            return
        self._rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        self._model = model
        self._trainer = getattr(self, "trainer", None)
        parallel_dims = getattr(model, "parallel_dims", None)
        if parallel_dims is not None and (parallel_dims.cp_enabled or parallel_dims.lb_enabled):
            raise ValueError("EncodeSpeedups supports neither context parallelism nor VAE load balancing.")
        if self.graph:
            wan = model.tokenizer_vision_gen.model  # WanVAE: encode(videos) -> latent
            wan.encode = _GraphedWanEncode(wan.encode)
        if self.batch_clips > 1 or self.overlap:
            self._original_encode_x0 = model._encode_vision_x0_tokens
            model._encode_vision_x0_tokens = self._encode_vision_x0_tokens
        if self.overlap:
            if self._trainer is None:
                raise ValueError("EncodeSpeedups(overlap=True) needs the trainer (callback.trainer).")
            self._side_stream = torch.cuda.Stream()
            if self.overlap_worker:
                self._executor = ThreadPoolExecutor(
                    1,
                    thread_name_prefix="vae-encode",
                    initializer=self._init_worker,
                    initargs=(torch.cuda.current_device(), torch.get_num_threads()),
                )
            self._original_next_step_batch = self._trainer._next_step_batch
            self._trainer._next_step_batch = self._next_step_batch
        if not self.out_dir:
            self.out_dir = os.path.join(self.config.job.path_local, "encode_speedups")
        os.makedirs(self.out_dir, exist_ok=True)
        self._jsonl = open(os.path.join(self.out_dir, f"rank{self._rank}.jsonl"), "a")
        log.critical(
            f"EncodeSpeedups: overlap={self.overlap} (worker thread: {self.overlap and self.overlap_worker}) "
            f"graph={self.graph} batch_clips={self.batch_clips}",
            rank0_only=True,
        )

    @staticmethod
    def _init_worker(device: int, num_threads: int) -> None:
        # Per-thread state: CUDA device and intra-op thread count (the DataLoader's pin-memory thread sets 1 for
        # threads created after it; match the main thread's).
        torch.cuda.set_device(device)
        torch.set_num_threads(num_threads)

    # ---- the encode itself (same ops as OmniMoTModel._normalize_video_databatch_inplace + _encode_vision_item)
    def _normalize(self, item) -> torch.Tensor:
        # OmniMoTModel._normalize_video_databatch_inplace, both branches: the packing loader hands each sample's
        # video as a one-element list ([C,T,H,W]); a bare tensor is stacked to [1,C,T,H,W] unless already 5-D
        if isinstance(item, torch.Tensor):
            if item.ndim != 5:
                item = torch.stack([item])  # [1,C,T,H,W]
            return item.to(**self._model.tensor_kwargs_fp32) / 127.5 - 1.0  # [1,C,T,H,W]
        return torch.stack(item).to(**self._model.tensor_kwargs_fp32) / 127.5 - 1.0  # [1,C,T,H,W]

    @staticmethod
    def _uint8_tensors(item) -> list[torch.Tensor] | None:
        if isinstance(item, torch.Tensor):
            return [item] if item.dtype == torch.uint8 else None
        if isinstance(item, (list, tuple)) and len(item) == 1 and isinstance(item[0], torch.Tensor):
            return [item[0]] if item[0].dtype == torch.uint8 else None
        return None

    def _encode_states(self, states: list[torch.Tensor], encode) -> list[torch.Tensor]:
        """``[model._encode_vision_item(s, num_views=1) for s in states]`` for floating-point states, optionally
        ``batch_clips`` clips per encoder call (consecutive clips of the same shape). ``encode`` is
        ``model.encode`` on the main thread (so the step timers see it) and the class method in the worker
        (the timers' wrappers are not thread-safe)."""
        if self.batch_clips <= 1:
            return [encode(s).contiguous().float() for s in states]
        out: list[torch.Tensor] = []
        i = 0
        while i < len(states):
            j = i + 1
            while j < len(states) and j - i < self.batch_clips and states[j].shape == states[i].shape:
                j += 1
            if j - i == 1:
                out.append(encode(states[i]).contiguous().float())
            else:
                lat = encode(torch.cat(states[i:j], dim=0))  # [k,C',T',H',W']
                out.extend(lat[k : k + 1].contiguous().float() for k in range(j - i))
            i = j
        return out

    def _supported(self, raw_state_vision, num_vision_items_per_sample, vision_condition_indexes, num_views):
        return (
            vision_condition_indexes is None
            and num_views is None
            and all(torch.is_tensor(s) and s.ndim == 5 and s.shape[0] == 1 for s in raw_state_vision)
        )

    def _encode_vision_x0_tokens(
        self,
        raw_state_vision,
        num_vision_items_per_sample,
        vision_condition_indexes,
        num_views_per_vision_item=None,
        balance_vae_encode: bool = False,
    ):
        pending = self._pending.pop(id(raw_state_vision), None)
        if pending is None and self.overlap:
            self._add("step_encoded_without_lookahead", 1)
        if pending is not None:
            t0 = time.perf_counter()
            latents, done = pending["future"].result()
            self._add("main_wait_for_worker_s", time.perf_counter() - t0)
            main = torch.cuda.current_stream()
            main.wait_event(done)
            for lat in latents:
                lat.record_stream(main)
            if len(latents) != len(raw_state_vision):
                raise RuntimeError("EncodeSpeedups: look-ahead latents do not match the batch's vision items.")
            return latents
        if self.batch_clips > 1 and self._supported(
            raw_state_vision, num_vision_items_per_sample, vision_condition_indexes, num_views_per_vision_item
        ) and all(torch.is_floating_point(s) for s in raw_state_vision):
            return self._encode_states(list(raw_state_vision), self._model.encode)
        return self._original_encode_x0(
            raw_state_vision,
            num_vision_items_per_sample,
            vision_condition_indexes,
            num_views_per_vision_item,
            balance_vae_encode=balance_vae_encode,
        )

    # ---- overlap: one batch ahead -------------------------------------------------------------
    def _next_step_batch(self, model, dataloader_iter):
        if self._lookahead is None:
            current = self._original_next_step_batch(model, dataloader_iter)
            if current[1] or current[0] is None:
                return current
            self._submit(current[0].training)
        else:
            current, self._lookahead = self._lookahead, None
            if current[1] or current[0] is None:
                return current  # the stop that the look-ahead fetch hit
        t0 = time.perf_counter()
        nxt = self._original_next_step_batch(model, dataloader_iter)
        self._add("lookahead_fetch_s", time.perf_counter() - t0)
        if not nxt[1] and nxt[0] is not None:
            self._submit(nxt[0].training)
        self._lookahead = nxt
        return current

    def _submit(self, batch: dict[str, Any]) -> None:
        key = self._model.input_video_key
        videos = batch.get(key)
        reason = None
        if not isinstance(videos, list):
            reason = f"'{key}' is {type(videos).__name__}, not a list"
        elif "enable_per_camera_vae_encoding" in batch:
            reason = "per-camera VAE encoding"
        elif batch.get("is_preprocessed") is True:
            reason = "batch already normalized"
        elif any(self._uint8_tensors(v) is None for v in videos):
            reason = "an item is not one uint8 clip"
        if reason is not None:  # not the path this speedup covers: the step encodes normally
            self._add("lookahead_skipped", 1)
            if not getattr(self, "_warned_skip", False):
                self._warned_skip = True
                log.warning(f"EncodeSpeedups: overlap skipped for a batch ({reason}); it is encoded in the step.", rank0_only=False)
            return
        items = list(videos)  # the step later replaces the list's elements with normalized copies
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream())  # after the batch's host-to-device copies
        if self._executor is not None:
            future = self._executor.submit(self._encode_on_side_stream, items, ready)
        else:  # main thread queues it on the side stream now (graph replays: a few launches per clip)
            future = Future()
            future.set_result(self._encode_on_side_stream(items, ready))
        self._pending[id(videos)] = {"future": future}
        self._add("lookahead_submitted", 1)

    def _encode_on_side_stream(self, items: list[torch.Tensor], ready: torch.cuda.Event):
        side = self._side_stream
        with torch.cuda.stream(side), torch.no_grad(), torch.profiler.record_function("PH::vae_encode_worker"):
            side.wait_event(ready)
            for item in items:
                for t in self._uint8_tensors(item):
                    t.record_stream(side)  # allocated on the main stream; read here
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(side)
            t0 = time.perf_counter()
            model = self._model
            latents = self._encode_states(
                [self._normalize(item) for item in items], lambda x: type(model).encode(model, x)
            )
            end.record(side)
            self._add("worker_issue_s", time.perf_counter() - t0)
            with self._events_lock:
                self._timing_events.append((start, end))
        return latents, end

    # ---- bookkeeping --------------------------------------------------------------------------
    def _add(self, key: str, value: float) -> None:
        with self._events_lock:
            self._stats[key] = self._stats.get(key, 0.0) + value

    def on_training_step_end(self, model, data_batch, output_batch, loss, iteration: int = 0) -> None:
        if self._jsonl is None:
            return
        with self._events_lock:  # only finished encodes; a look-ahead one still running is read next time
            flagged = [(s, e, e.query()) for s, e in self._timing_events]
            done = [(s, e) for s, e, finished in flagged if finished]
            self._timing_events = [(s, e) for s, e, finished in flagged if not finished]
            stats, self._stats = self._stats, {}
        gpu = sum(s.elapsed_time(e) for s, e in done) / 1e3
        rec = {"iteration": iteration, "rank": self._rank, "worker_encodes": len(done), "worker_gpu_span_s": gpu}
        rec.update({k: round(v, 6) for k, v in stats.items()})
        self._jsonl.write(json.dumps(rec) + "\n")
        self._jsonl.flush()
        if self._rank == 0:
            log.info(f"EncodeSpeedups it {iteration}: {json.dumps(rec)}")

    def on_train_end(self, model, iteration: int = 0) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
        if self._jsonl is not None:
            self._jsonl.close()
            self._jsonl = None
