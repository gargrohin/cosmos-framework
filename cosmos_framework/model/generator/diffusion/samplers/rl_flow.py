# SPDX-License-Identifier: OpenMDW-1.1
"""First-order flow samplers for on-policy RL: deterministic Euler and a stochastic sampler whose
denoising transitions are Gaussian, with the log-probability of each stochastic transition.

Conventions (as ``FlowUniPCMultistepScheduler``): x_sigma = (1 - sigma) x0 + sigma eps, the network
predicts the velocity v = eps - x0, sigma runs from ~1 (noise) to 0 (data) over the same K+1 sigmas
and K timesteps (sigma * 1000) that UniPC uses for the same ``num_steps`` and ``shift``.

Euler step k:       x' = x + (sigma' - sigma) v
Stochastic step k (DDIM-eta transition written for rectified flow; a = 1 - sigma):
    s      = eta * sigma' * sqrt(1 - (a sigma' / (a' sigma))^2)   (eta = 1: the DDPM posterior std)
    x0_hat = x - sigma v,  eps_hat = x + (1 - sigma) v
    mean   = (1 - sigma') x0_hat + sqrt(sigma'^2 - s^2) eps_hat
           = x + (sigma' - sigma) v + (sqrt(sigma'^2 - s^2) - sigma') eps_hat   (computed in this form)
    x'     = mean + s xi,  xi ~ N(0, I) on the free (noised) positions only
The second form equals the Euler step bit for bit when s = 0. The total noise level of x' stays sigma'
(s^2 + (sigma'^2 - s^2) = sigma'^2), so with exact x0/eps predictions the marginals are the ODE's for any
eta (DDIM's family); with the network's posterior-mean predictions the variance s^2 is O(step size), so the
error shrinks with the step size (a std proportional to sigma' alone does NOT: tested in rl_flow_test.py).
Positions that the model conditions on (latent frame 0, action row 0) and the zero-padded action
columns get the Euler update (their velocity is zero, so they do not move) and no noise.

log pi of a stochastic transition = sum over free positions of log N(x'; mean, s^2), in FP32.
The starting noise is N(0, I) and does not depend on the weights, so it cancels from any ratio.

``RLFlowSampler`` plugs into ``OmniMoTModel.generate_samples_from_batch(sampler=...)`` (the generic
``sampler(velocity_fn, noise, num_steps=, shift=, seed=, step_callback=)`` path); ``RLFlowScorer``
plugs in the same way and re-scores recorded transitions (optionally with gradients) instead of
sampling. ``install_free_mask_capture`` must be installed on the model first: it records which
positions are noised for each call.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import torch

from cosmos_framework.model.generator.diffusion.samplers.fm_solvers_unipc import FlowUniPCMultistepScheduler

LOG_2PI = math.log(2.0 * math.pi)


def flow_schedule(base_cfg, num_steps: int, shift: float, device) -> tuple[torch.Tensor, list[float]]:
    """The UniPC sampler's timesteps ([K], on device) and sigmas (K+1 floats, last 0) for these settings."""
    sch = FlowUniPCMultistepScheduler(
        num_train_timesteps=base_cfg.num_train_timesteps, shift=base_cfg.shift, use_dynamic_shifting=False
    )
    sch.set_timesteps(num_steps, device=device, shift=shift)
    return sch.timesteps, [float(s) for s in sch.sigmas]


def ddpm_std(sigma: float, sigma_next: float) -> float:
    """Std of the DDPM posterior q(x_{sigma'} | x_sigma, x0) for x_sigma = (1 - sigma) x0 + sigma eps."""
    a, a_next = 1.0 - sigma, 1.0 - sigma_next
    if sigma_next <= 0.0 or a_next <= 0.0:
        return 0.0
    r = (a * sigma_next) / (a_next * sigma)
    return sigma_next * math.sqrt(max(1.0 - r * r, 0.0))


def transition_mean(x, v, sigma: float, sigma_next: float, std: float, free) -> torch.Tensor:
    """Mean of x' given x and the velocity at x. FP32 [N]; std = 0 gives the Euler step exactly."""
    euler = x + (sigma_next - sigma) * v
    if std == 0.0:
        return euler
    c = math.sqrt(max(sigma_next**2 - std**2, 0.0)) - sigma_next
    eps_hat = x + (1.0 - sigma) * v
    return torch.where(free, euler + c * eps_hat, euler)


def gaussian_logp(x_next, mean, std: float, free) -> torch.Tensor:
    """Sum over free positions of log N(x_next; mean, std^2), FP32 scalar."""
    z = (x_next.float() - mean.float()) / std
    cell = -0.5 * z * z - math.log(std) - 0.5 * LOG_2PI
    return torch.where(free, cell, torch.zeros_like(cell)).sum()


def install_free_mask_capture(model) -> dict:
    """Wrap model._prepare_inference_data (instance attribute) to record, per call, which flat positions
    are noised: condition mask 0 and starting value != 0 (padded action columns start at exactly 0).
    Returns the dict it fills: {"free": [bool [N]], "n_vision": [int]}."""
    if getattr(model, "_rl_free_capture", None) is not None:
        return model._rl_free_capture
    store: dict = {"free": None, "n_vision": None}
    orig = model._prepare_inference_data

    def capture(*args, **kwargs):
        res = orig(*args, **kwargs)
        gen_data_clean, initial_noise, condition_mask = res[1], res[4], res[6]
        store["free"] = [(cm == 0) & (n != 0) for n, cm in zip(initial_noise, condition_mask)]
        store["n_vision"] = [int(t.numel()) for t in gen_data_clean.x0_tokens_vision]
        return res

    model._prepare_inference_data = capture
    model._rl_free_capture = store
    return store


def derive_seed(*parts: int) -> int:
    return int(np.random.SeedSequence([int(p) & 0xFFFFFFFF for p in parts]).generate_state(1)[0] & 0x7FFFFFFF)


@dataclass
class Transition:
    """One recorded stochastic transition of one sample (flat FP32 tensors)."""

    step: int
    sigma: float
    sigma_next: float
    std: float
    x: torch.Tensor  # state before the step [N]
    x_next: torch.Tensor  # state after the step [N]
    logp: float  # log N(x_next; mean, std^2) summed over free positions, at sampling time
    n_free: int


class RLFlowSampler(torch.nn.Module):
    """Euler (eta = 0) or DDIM-eta stochastic sampler on the UniPC schedule, with log-prob recording.

    eta:        noise level in [0, 1]; std of step k = eta * ddpm_std(sigma_k, sigma_{k+1}).
    sde_steps:  step indices that are stochastic (None = every step with sigma_{k+1} > 0).
                ``random_step=(lo, hi)`` instead picks ONE step per call uniformly in [lo, hi] (hybrid).
    scope:      "all" = noise on every free position (video and action); "action" = action rows only.
    sde_seed:   seed for the injected noise; None derives it from the call's seed.
    record:     keep a Transition per stochastic step in ``self.trace`` (list per sample).
    """

    def __init__(
        self,
        base_cfg,
        capture: dict,
        *,
        eta: float = 0.0,
        sde_steps: Iterable[int] | None = None,
        random_step: tuple[int, int] | None = None,
        scope: str = "all",
        sde_seed: int | None = None,
        record: bool = False,
        record_device: str = "cpu",
    ):
        super().__init__()
        if scope not in ("all", "action"):
            raise ValueError(f"scope must be 'all' or 'action', got {scope!r}")
        self.cfg = base_cfg
        self.capture = capture
        self.eta = float(eta)
        self.sde_steps = None if sde_steps is None else {int(k) for k in sde_steps}
        self.random_step = random_step
        self.scope = scope
        self.sde_seed = sde_seed
        self.record = record
        self.record_device = record_device
        self.trace: list[list[Transition]] = []
        self.last_info: dict = {}

    def _free(self, i: int, device) -> torch.Tensor:
        free = self.capture["free"][i].to(device)
        if self.scope == "action":
            free = free.clone()
            free[: self.capture["n_vision"][i]] = False
        return free

    @torch.no_grad()
    def forward(
        self,
        velocity_fn: Callable,
        noise: list[torch.Tensor],
        num_steps: int = 30,
        shift: float | None = None,
        seed: int | list[int] | None = None,
        step_callback: Callable[[int, int], None] | None = None,
    ) -> list[torch.Tensor]:
        if not isinstance(noise, list):
            raise TypeError("RLFlowSampler expects the list form of the noise (one flat tensor per sample)")
        shift = float(self.cfg.shift if shift is None else shift)
        device = noise[0].device
        timesteps, sigmas = flow_schedule(self.cfg, num_steps, shift, device)
        seeds = seed if isinstance(seed, list) else [seed] * len(noise)
        call_seed = int(seeds[0] or 0)
        sde_seed = derive_seed(call_seed, 0x5DE) if self.sde_seed is None else int(self.sde_seed)
        if self.random_step is not None:
            lo, hi = self.random_step
            steps = {int(np.random.default_rng(derive_seed(sde_seed, 0x57E9)).integers(lo, hi + 1))}
        elif self.sde_steps is not None:
            steps = set(self.sde_steps)
        else:
            steps = set(range(num_steps))
        steps = {k for k in steps if sigmas[k + 1] > 0.0} if self.eta > 0 else set()
        gen = torch.Generator(device=device)
        gen.manual_seed(sde_seed)
        frees = [self._free(i, device) for i in range(len(noise))]
        latent = [n.float() for n in noise]
        self.trace = [[] for _ in noise]
        for k in range(num_steps):
            if step_callback is not None:
                step_callback(k, num_steps)
            vel = velocity_fn(latent, timesteps[k].reshape(1, 1))
            sigma, sigma_next = sigmas[k], sigmas[k + 1]
            std = self.eta * ddpm_std(sigma, sigma_next) if k in steps else 0.0
            nxt = []
            for i, (x, v) in enumerate(zip(latent, vel)):
                v = v.float()
                mean = transition_mean(x, v, sigma, sigma_next, std, frees[i])
                if std > 0.0:
                    xi = torch.randn(x.shape, generator=gen, device=device, dtype=torch.float32)
                    x_next = torch.where(frees[i], mean + std * xi, mean)
                    if self.record:
                        self.trace[i].append(
                            Transition(
                                k, sigma, sigma_next, std,
                                x.to(self.record_device, copy=True), x_next.to(self.record_device, copy=True),
                                float(gaussian_logp(x_next, mean, std, frees[i])), int(frees[i].sum()),
                            )
                        )
                else:
                    x_next = mean
                nxt.append(x_next)
            latent = nxt
        self.last_info = {"sde_seed": sde_seed, "stochastic_steps": sorted(steps), "eta": self.eta, "scope": self.scope}
        return latent


class RLFlowScorer(torch.nn.Module):
    """Re-scores recorded transitions inside generate_samples_from_batch (same observation batch).

    ``items``: the Transitions of ONE sample (batch size 1). For each, the velocity at the recorded x and
    timestep is recomputed and log N(x_next; mean, std^2) evaluated. With ``grad=True`` the forward runs
    under torch.enable_grad() and ``self.logp`` / ``self.mean`` keep their graphs (backward after the
    call returns). ``ref_context`` (a context-manager factory, e.g. LoRA off) adds a no-grad reference
    mean per item in ``self.ref_mean``. Returns the starting noise unchanged (the outputs are unused).
    """

    input_requires_grad = False  # set True to make the recorded state a grad leaf (debug aid)

    def __init__(self, base_cfg, capture: dict, items: list[Transition], *, grad: bool = False, ref_context=None):
        super().__init__()
        self.cfg = base_cfg
        self.capture = capture
        self.items = items
        self.grad = grad
        self.ref_context = ref_context
        self.logp: list[torch.Tensor] = []
        self.mean: list[torch.Tensor] = []
        self.ref_mean: list[torch.Tensor] = []

    def forward(self, velocity_fn, noise, num_steps=30, shift=None, seed=None, step_callback=None):
        if len(noise) != 1:
            raise ValueError("RLFlowScorer scores one sample per call")
        shift = float(self.cfg.shift if shift is None else shift)
        device = noise[0].device
        timesteps, sigmas = flow_schedule(self.cfg, num_steps, shift, device)
        free = self.capture["free"][0].to(device)
        if any(it.n_free != int(free.sum()) for it in self.items):
            raise ValueError("free-position count differs from the recorded one (wrong observation?)")
        self.logp, self.mean, self.ref_mean = [], [], []
        for it in self.items:
            if abs(sigmas[it.step] - it.sigma) > 1e-7 or abs(sigmas[it.step + 1] - it.sigma_next) > 1e-7:
                raise ValueError("schedule differs from the recorded one")
            x = it.x.to(device, torch.float32)
            x_next = it.x_next.to(device, torch.float32)
            t = timesteps[it.step].reshape(1, 1)
            with torch.enable_grad() if self.grad else nullcontext():
                x_in = x.clone().requires_grad_(True) if (self.grad and self.input_requires_grad) else x
                v = velocity_fn([x_in], t)[0].float()
                mean = transition_mean(x, v, it.sigma, it.sigma_next, it.std, free)
                self.logp.append(gaussian_logp(x_next, mean, it.std, free))
                self.mean.append(mean)
            if self.ref_context is not None:
                with torch.no_grad(), self.ref_context():
                    v_ref = velocity_fn([x], t)[0].float()
                    self.ref_mean.append(transition_mean(x, v_ref, it.sigma, it.sigma_next, it.std, free))
        return noise
