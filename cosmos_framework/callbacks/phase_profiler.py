# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Per-phase GPU timing, memory breakdown and one torch-profiler window (speed investigation).

Instrumentation only. Nothing here touches a tensor the training step reads or writes:

* timing: ``torch.cuda.Event`` markers recorded on the current stream at the trainer's callback
  hooks and around ``model.encode`` / ``model._prepare_training_data`` (the same monkeypatch
  technique ``IterSpeed`` already uses for ``encode``). Recording an event enqueues a marker, it
  does not synchronize. The events of an iteration are read in ``on_training_step_end``, after
  the existing callbacks (``IterSpeed``'s per-iteration ``loss.item()``) have already drained the
  stream, by waiting on that iteration's last marker.
* memory: allocator counters (``memory_allocated``, ``max_memory_allocated``,
  ``reset_peak_memory_stats``) and parameter / optimizer-state / gradient byte counts.
* profiler: ``torch.profiler`` over one whole iteration on every rank (so ranks stay in step);
  the trace is written on ``export_ranks`` only, and the profiled iteration is flagged so the
  summary can leave it out.

``NoSaveCheckpointer`` lets a benchmark run end without writing a checkpoint: it loads exactly
like ``DistributedCheckpointer`` and only skips ``save``.

Per-rank results: ``<out_dir>/rank<R>.jsonl`` (one JSON line per iteration) and, on export
ranks, ``<out_dir>/trace_rank<R>_iter<N>.json.gz`` plus a ``key_averages`` table.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import torch

from cosmos_framework.checkpoint.dcp import DistributedCheckpointer
from cosmos_framework.utils import log
from cosmos_framework.utils.callback import Callback

_GB = 1e9


def _local(t: torch.Tensor) -> torch.Tensor:
    return t.to_local() if hasattr(t, "to_local") else t


def _bytes(tensors) -> int:
    return sum(_local(t).numel() * _local(t).element_size() for t in tensors if t is not None)


def _torch_optimizers(optimizer) -> list:
    """The torch optimizers behind ``optimizer`` (a plain optimizer or an iterable container of them,
    e.g. ``OptimizersContainer``, which builds one optimizer per device mesh)."""
    if hasattr(optimizer, "state") and hasattr(optimizer, "param_groups"):
        return [optimizer]
    return list(optimizer)


def _digest(t: torch.Tensor) -> torch.Tensor:
    """Order-independent integer digest of a tensor's bytes (int64 arithmetic wraps, so it is exact on any device)."""
    b = _local(t).detach().contiguous().reshape(-1).view(torch.uint8)
    v = (b.view(torch.int32) if b.numel() % 4 == 0 else b).to(torch.int64)
    w = torch.arange(v.numel(), device=v.device, dtype=torch.int64) % 1000003 + 1
    return (v * w).sum() + v.sum() * 1000033 + v.numel()


def _digest_list(items) -> torch.Tensor | None:
    out = None
    for k, item in enumerate(items or []):
        if isinstance(item, (list, tuple)):
            d = _digest_list(item)
        elif torch.is_tensor(item):
            d = _digest(item)
        else:
            continue
        if d is None:
            continue
        d = d.to("cpu") if out is not None and out.device != d.device else d
        term = d * (k + 7919)
        out = term if out is None else (out.to(term.device) + term)
    return out


class NoSaveCheckpointer(DistributedCheckpointer):
    """``DistributedCheckpointer`` that loads normally and never saves (benchmark runs only)."""

    def save(self, model, optimizer, scheduler, grad_scaler, iteration: int, epoch: int | None = None) -> None:
        log.critical(f"NoSaveCheckpointer: checkpoint save at iteration {iteration} skipped (benchmark run)")


class _Range:
    """A ``torch.profiler.record_function`` range opened in one hook and closed in another."""

    def __init__(self) -> None:
        self._open: list[Any] = []

    def enter(self, name: str) -> None:
        rf = torch.profiler.record_function(name)
        rf.__enter__()
        self._open.append(rf)

    def exit(self) -> None:
        if self._open:
            self._open.pop().__exit__(None, None, None)


class PhaseProfiler(Callback):
    def __init__(
        self,
        out_dir: str = "",
        profile_iteration: int = -1,
        export_ranks: list[int] | None = None,
        record_shapes: bool = True,
        equiv: bool = False,
    ) -> None:
        super().__init__()
        self.out_dir = out_dir
        self.profile_iteration = int(profile_iteration)
        self.export_ranks = list(export_ranks) if export_ranks is not None else [0]
        self.record_shapes = bool(record_shapes)
        # equiv: per micro-batch digests of the model's inputs and of the encoder latents, the loss, and the
        # update's pre-clip gradient norm, for equivalence checks between runs (adds a little GPU work).
        self.equiv = bool(equiv)
        self._rank = 0
        self._micro: list[dict[str, Any]] = []
        self._cur: dict[str, Any] | None = None
        self._iter_start_ev: torch.cuda.Event | None = None
        self._iter_start_cpu: float = 0.0
        self._ranges = _Range()
        self._prof: torch.profiler.profile | None = None
        self._profiling_iter: int | None = None
        self._jsonl = None
        self._model = None
        self._optimizer = None
        self._static: dict[str, Any] = {}
        self._grad_bytes: int | None = None
        self._last_end_cpu: float | None = None
        self._gap_since_last_iter_s: float | None = None

    # ---- helpers ---------------------------------------------------------------------------
    @staticmethod
    def _ev() -> torch.cuda.Event:
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def _mark(self, name: str) -> None:
        if self._cur is not None:
            self._cur["ev"][name] = self._ev()
            self._cur["cpu"][name] = time.perf_counter()

    def _wrap(self, model: Any, method_name: str, key: str) -> None:
        original = getattr(model, method_name)
        cb = self

        def timed(*args, **kwargs):
            cur = cb._cur
            if cur is None:
                return original(*args, **kwargs)
            cb._ranges.enter(f"PH::{key}")
            if key == "prepare_data" and cb.equiv and args and isinstance(args[0], dict):
                batch = args[0]
                cur["digest"]["video"] = _digest_list(batch.get(cb._model.input_video_key))
                cur["digest"]["text_token_ids"] = _digest_list(batch.get("text_token_ids"))
                cur["digest"]["action"] = _digest_list(batch.get("action"))
            start = cb._ev()
            if key == "prepare_data":
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            tt0 = time.thread_time()
            result = None
            try:
                result = original(*args, **kwargs)
                return result
            finally:
                end = cb._ev()
                cur["pairs"].setdefault(key, []).append((start, end))
                cur["cpu_sum"][key] = cur["cpu_sum"].get(key, 0.0) + time.perf_counter() - t0
                # CPU time this thread actually ran (vs wall above): a gap means waiting (GIL, scheduler)
                cur["cpu_sum"][key + "_thread_cpu"] = cur["cpu_sum"].get(key + "_thread_cpu", 0.0) + (
                    time.thread_time() - tt0
                )
                if key == "prepare_data" and cb.equiv and isinstance(result, tuple) and len(result) > 2:
                    cur["digest"]["latents_vision"] = _digest_list(getattr(result[2], "x0_tokens_vision", None))
                if key == "prepare_data":
                    cur["peak"]["prepare_data"] = torch.cuda.max_memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                cb._ranges.exit()

        setattr(model, method_name, timed)

    # ---- setup -----------------------------------------------------------------------------
    def on_train_start(self, model, iteration: int = 0) -> None:
        self._rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        if not self.out_dir:
            self.out_dir = os.path.join(self.config.job.path_local, "phase_profile")
        os.makedirs(self.out_dir, exist_ok=True)
        self._jsonl = open(os.path.join(self.out_dir, f"rank{self._rank}.jsonl"), "a")
        self._model = model
        # Wrap after IterSpeed (callbacks run in config order and this one is added last), so
        # this wrapper calls IterSpeed's, which calls the model's own method.
        if hasattr(model, "encode"):
            self._wrap(model, "encode", "vae_encode")
        if hasattr(model, "_prepare_training_data"):
            self._wrap(model, "_prepare_training_data", "prepare_data")
        self._static = self._param_inventory(model)
        log.critical(f"PhaseProfiler: out_dir={self.out_dir} profile_iteration={self.profile_iteration} "
                     f"static={json.dumps(self._static)}", rank0_only=True)

    def _param_inventory(self, model) -> dict[str, Any]:
        inv: dict[str, Any] = {}
        net = getattr(model, "net", None)
        if net is not None:
            n_tot = n_train = n_gen = n_und = 0
            b_local = 0
            for name, p in net.named_parameters():
                n = p.numel()
                n_tot += n
                if p.requires_grad:
                    n_train += n
                if "_moe_gen" in name:
                    n_gen += n
                elif "language_model" in name:
                    n_und += n
                b_local += _bytes([p])
            inv.update(net_params=n_tot, net_trainable=n_train, net_gen_layers=n_gen, net_und=n_und,
                       net_local_gb=b_local / _GB,
                       net_dtypes=sorted({str(p.dtype) for p in net.parameters()}),
                       net_has_visual=any(".visual." in n for n, _ in net.named_parameters()))
        ema = getattr(model, "net_ema", None)
        if ema is not None:
            inv["ema_params"] = sum(p.numel() for p in ema.parameters())
            inv["ema_local_gb"] = _bytes(list(ema.parameters()) + list(ema.buffers())) / _GB
        # Wan2pt2VAEInterface.model (WanVAE) .model (the nn.Module, encoder + decoder)
        vae = getattr(getattr(getattr(model, "tokenizer_vision_gen", None), "model", None), "model", None)
        vae_bytes = 0
        if isinstance(vae, torch.nn.Module):
            vae_bytes = _bytes(list(vae.parameters()) + list(vae.buffers()))
            inv["vae_params"] = sum(p.numel() for p in vae.parameters())
            inv["vae_dtypes"] = sorted({str(p.dtype) for p in vae.parameters()})
        inv["vae_gb"] = vae_bytes / _GB
        inv["allocated_at_train_start_gb"] = torch.cuda.memory_allocated() / _GB
        return inv

    # ---- per micro-batch hooks -------------------------------------------------------------
    def on_before_dataloading(self, iteration: int = 0) -> None:
        if not self._micro and self._cur is None:
            if iteration == self.profile_iteration and self._prof is None:
                self._prof = torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                    record_shapes=self.record_shapes,
                    with_stack=False,
                    profile_memory=False,
                )
                self._prof.start()
                self._profiling_iter = iteration
            self._iter_start_ev = self._ev()
            self._iter_start_cpu = time.perf_counter()
            self._gap_since_last_iter_s = (
                self._iter_start_cpu - self._last_end_cpu if self._last_end_cpu is not None else None
            )
            self._iter_start_alloc = torch.cuda.memory_allocated()
        self._cur = {"ev": {}, "cpu": {}, "pairs": {}, "cpu_sum": {}, "peak": {}, "tokens": {}, "digest": {}}
        self._mark("data_start")
        self._ranges.enter("PH::data")

    def on_after_dataloading(self, iteration: int = 0) -> None:
        self._ranges.exit()
        self._mark("data_end")

    def on_before_forward(self, iteration: int = 0) -> None:
        self._mark("fwd_start")
        self._ranges.enter("PH::forward")
        torch.cuda.reset_peak_memory_stats()

    def on_after_forward(self, iteration: int = 0) -> None:
        self._mark("fwd_end")
        self._ranges.exit()
        if self._cur is not None:
            self._cur["peak"]["forward_after_prepare"] = torch.cuda.max_memory_allocated()

    def on_before_backward(self, model, loss, iteration: int = 0) -> None:
        if self.equiv and self._cur is not None and torch.is_tensor(loss):
            self._cur["loss"] = loss.detach().float().clone()
        self._mark("bwd_start")
        self._ranges.enter("PH::backward")
        torch.cuda.reset_peak_memory_stats()

    def on_after_backward(self, model, iteration: int = 0) -> None:
        self._mark("bwd_end")
        self._ranges.exit()
        if self._cur is not None:
            self._cur["peak"]["backward"] = torch.cuda.max_memory_allocated()
            accum = int(self.config.trainer.grad_accum_iter)
            if self.equiv and len(self._micro) + 1 == accum:  # last micro-batch: gradients complete, not yet clipped
                net = getattr(model, "net", model)
                grads = [p.grad for p in net.parameters() if p.grad is not None]
                norm = torch.nn.utils.get_total_norm(grads, norm_type=2.0, foreach=True)
                if hasattr(norm, "full_tensor"):
                    norm = norm.full_tensor()
                self._cur["grad_norm"] = norm.detach().double()

    def on_before_optimizer_step(self, model, optimizer, scheduler, grad_scaler, iteration: int = 0) -> None:
        self._optimizer = optimizer
        if self._grad_bytes is None:
            net = getattr(model, "net", model)
            self._grad_bytes = _bytes([p.grad for p in net.parameters() if p.requires_grad])
        self._mark("opt_start")
        self._ranges.enter("PH::optimizer")
        torch.cuda.reset_peak_memory_stats()

    def on_before_zero_grad(self, model, optimizer, scheduler, iteration: int = 0) -> None:
        self._mark("opt_end")
        self._ranges.exit()
        self._ranges.enter("PH::ema_zero_grad")
        if self._cur is not None:
            self._cur["peak"]["optimizer"] = torch.cuda.max_memory_allocated()

    def on_training_step_batch_end(self, model, data_batch, output_batch, loss, iteration: int = 0) -> None:
        if self._cur is None:
            return
        if "opt_end" in self._cur["ev"]:
            self._ranges.exit()  # PH::ema_zero_grad
        self._mark("micro_end")
        for k in ("und_token_length", "vision_token_length", "action_token_length"):
            v = output_batch.get(k) if isinstance(output_batch, dict) else None
            if v is not None:
                self._cur["tokens"][k] = int(v)
        self._micro.append(self._cur)
        self._cur = None

    # ---- per iteration ---------------------------------------------------------------------
    def on_training_step_end(self, model, data_batch, output_batch, loss, iteration: int = 0) -> None:
        if not self._micro or self._iter_start_ev is None:
            return
        end_ev = self._ev()
        end_cpu = time.perf_counter()
        profiled = self._prof is not None and self._profiling_iter is not None
        if profiled:
            torch.cuda.synchronize()
            self._prof.stop()
        end_ev.synchronize()  # the stream is already drained by IterSpeed's loss.item(); no new wait
        rec = self._summarize(iteration, end_ev, end_cpu)
        rec["profiled"] = bool(profiled)
        self._jsonl.write(json.dumps(rec) + "\n")
        self._jsonl.flush()
        if self._rank == 0:
            p = rec["gpu_ms"]
            log.info(
                f"PhaseProfiler it {iteration}{' (profiled)' if profiled else ''}: total {rec['total_ms']/1e3:.2f}s | "
                + " | ".join(f"{k} {v/1e3:.2f}s" for k, v in p.items() if v >= 5)
                + f" | peak alloc {rec['mem']['peak_allocated_gb']:.1f} GB, reserved {rec['mem']['max_reserved_gb']:.1f} GB"
            )
        if profiled:
            self._export_profile(iteration)
        self._micro = []
        self._iter_start_ev = None
        self._last_end_cpu = time.perf_counter()

    def _summarize(self, iteration: int, end_ev: torch.cuda.Event, end_cpu: float) -> dict[str, Any]:
        el = lambda a, b: a.elapsed_time(b)  # noqa: E731  (ms)
        gpu: dict[str, float] = {}
        cpu: dict[str, float] = {}

        def add(d, k, v):
            d[k] = d.get(k, 0.0) + v

        prev_ev, prev_cpu = self._iter_start_ev, self._iter_start_cpu
        n = len(self._micro)
        peaks: dict[str, float] = {}
        for i, m in enumerate(self._micro):
            ev, c = m["ev"], m["cpu"]
            vae = sum(el(s, e) for s, e in m["pairs"].get("vae_encode", []))
            prep_pairs = m["pairs"].get("prepare_data", [])
            prep = sum(el(s, e) for s, e in prep_pairs)
            add(gpu, "data_and_gap", el(prev_ev, ev["fwd_start"]))
            if prep_pairs:
                add(gpu, "forward_pre_prepare", el(ev["fwd_start"], prep_pairs[0][0]))
                add(gpu, "vae_encode", vae)
                add(gpu, "prepare_other", prep - vae)
                add(gpu, "dit_forward_and_loss", el(prep_pairs[-1][1], ev["fwd_end"]))
            else:
                add(gpu, "forward_total", el(ev["fwd_start"], ev["fwd_end"]))
            add(gpu, "between_fwd_bwd", el(ev["fwd_end"], ev["bwd_start"]))
            add(gpu, "backward", el(ev["bwd_start"], ev["bwd_end"]))
            if "opt_start" in ev:
                add(gpu, "after_backward_incl_grad_clip", el(ev["bwd_end"], ev["opt_start"]))
                add(gpu, "optimizer_step", el(ev["opt_start"], ev["opt_end"]))
                add(gpu, "ema_and_zero_grad", el(ev["opt_end"], ev["micro_end"]))
            else:
                add(gpu, "after_backward", el(ev["bwd_end"], ev["micro_end"]))
            # CPU wall clock of the same intervals (tells CPU-bound from GPU-bound)
            add(cpu, "data_wait", c["data_end"] - c["data_start"])
            add(cpu, "data_and_gap", c["fwd_start"] - prev_cpu)
            add(cpu, "vae_encode", m["cpu_sum"].get("vae_encode", 0.0))
            add(cpu, "vae_encode_thread_cpu", m["cpu_sum"].get("vae_encode_thread_cpu", 0.0))
            add(cpu, "prepare_data_thread_cpu", m["cpu_sum"].get("prepare_data_thread_cpu", 0.0))
            add(cpu, "prepare_data", m["cpu_sum"].get("prepare_data", 0.0))
            add(cpu, "forward_total", c["fwd_end"] - c["fwd_start"])
            add(cpu, "backward", c["bwd_end"] - c["bwd_start"])
            if "opt_start" in c:
                add(cpu, "optimizer_step", c["opt_end"] - c["opt_start"])
            add(cpu, "micro_total", c["micro_end"] - c["fwd_start"])
            for k, v in m["peak"].items():
                peaks[k] = max(peaks.get(k, 0), v)
            prev_ev, prev_cpu = ev["micro_end"], c["micro_end"]
        add(gpu, "iteration_tail", el(prev_ev, end_ev))
        total = el(self._iter_start_ev, end_ev)
        tokens = [m["tokens"] for m in self._micro]
        equiv = None
        if self.equiv:
            equiv = {
                "digests": [{k: (int(v.item()) if v is not None else None) for k, v in m["digest"].items()} for m in self._micro],
                "loss_hex": [float(m["loss"].item()).hex() if "loss" in m else None for m in self._micro],
                "grad_norm_hex": next(
                    (float(m["grad_norm"].item()).hex() for m in self._micro if "grad_norm" in m), None
                ),
            }
        mem = {
            "peak_allocated_gb": max(peaks.values()) / _GB if peaks else 0.0,
            "peak_by_phase_gb": {k: v / _GB for k, v in peaks.items()},
            "max_reserved_gb": torch.cuda.max_memory_reserved() / _GB,
            "reserved_now_gb": torch.cuda.memory_reserved() / _GB,
            "allocated_iter_start_gb": self._iter_start_alloc / _GB,
            "allocated_now_gb": torch.cuda.memory_allocated() / _GB,
            "grad_local_gb": (self._grad_bytes or 0) / _GB,
        }
        if self._optimizer is not None and "optim_state_local_gb" not in self._static:
            st = [
                t
                for o in _torch_optimizers(self._optimizer)
                for s in o.state.values()
                for t in s.values()
                if isinstance(t, torch.Tensor)
            ]
            self._static["optim_state_local_gb"] = _bytes(st) / _GB
        stats = torch.cuda.memory_stats()
        mem["num_alloc_retries"] = int(stats.get("num_alloc_retries", 0))
        mem["num_ooms"] = int(stats.get("num_ooms", 0))
        return {
            "iteration": iteration,
            "rank": self._rank,
            "micro_batches": n,
            "total_ms": total,
            "cpu_total_s": end_cpu - self._iter_start_cpu,
            "cpu_gap_since_previous_iteration_s": self._gap_since_last_iter_s,
            "gpu_ms": gpu,
            "cpu_s": cpu,
            "mem": mem,
            "static": self._static,
            "tokens": tokens,
            "equiv": equiv,
        }

    def _export_profile(self, iteration: int) -> None:
        prof, self._prof, self._profiling_iter = self._prof, None, None
        if self._rank not in self.export_ranks:
            return
        t0 = time.perf_counter()
        path = os.path.join(self.out_dir, f"trace_rank{self._rank}_iter{iteration}.json.gz")
        prof.export_chrome_trace(path)
        try:
            table = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=60)
            with open(os.path.join(self.out_dir, f"key_averages_rank{self._rank}_iter{iteration}.txt"), "w") as f:
                f.write(table)
        except Exception as e:  # the trace is the primary output
            log.warning(f"PhaseProfiler: key_averages failed: {e}", rank0_only=False)
        log.critical(f"PhaseProfiler: wrote {path} in {time.perf_counter() - t0:.1f} s", rank0_only=False)

    def on_train_end(self, model, iteration: int = 0) -> None:
        try:
            from torch._dynamo.utils import counters

            info = {k: dict(v) for k, v in counters.items() if k in ("stats", "graph_break", "recompiles")}
            with open(os.path.join(self.out_dir, f"dynamo_counters_rank{self._rank}.json"), "w") as f:
                json.dump(info, f, indent=1, default=str)
        except Exception as e:
            log.warning(f"PhaseProfiler: dynamo counters unavailable: {e}", rank0_only=False)
        if self._jsonl is not None:
            self._jsonl.close()
            self._jsonl = None
