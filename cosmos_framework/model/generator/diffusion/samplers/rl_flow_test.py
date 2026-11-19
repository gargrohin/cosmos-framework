# SPDX-License-Identifier: OpenMDW-1.1
"""CPU tests of rl_flow with an exact velocity field (Gaussian data, so E[x0|x] is known in closed form)."""

import attrs
import pytest
import torch

from cosmos_framework.model.generator.diffusion.samplers.rl_flow import (
    RLFlowSampler,
    RLFlowScorer,
    flow_schedule,
)
from cosmos_framework.model.generator.diffusion.samplers.unipc import UniPCSamplerConfig

M, S0 = 0.7, 0.3  # data: x0 ~ N(M, S0^2) per dimension


def exact_velocity(x: torch.Tensor, sigma: float) -> torch.Tensor:
    a = 1.0 - sigma
    var = a * a * S0 * S0 + sigma * sigma
    d = x - a * M
    x0 = M + a * S0 * S0 / var * d
    eps = sigma / var * d
    return eps - x0


def make(n=4096, n_cond=96, n_pad=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(n, generator=g)
    noise[:n_cond] = M  # "conditioned" positions hold clean data
    noise[-n_pad:] = 0.0  # padded positions start at 0 and have zero velocity
    free = torch.ones(n, dtype=torch.bool)
    free[:n_cond] = False
    free[-n_pad:] = False
    capture = {"free": [free], "n_vision": [n - 256]}
    return noise, free, capture


def velocity_fn_factory(free):
    def velocity_fn(latent, t):
        sigma = float(t.reshape(-1)[0]) / 1000.0
        return [torch.where(free, exact_velocity(x, sigma), torch.zeros_like(x)) for x in latent]

    return velocity_fn


CFG = UniPCSamplerConfig()


def test_eta_zero_is_euler_bitwise():
    noise, free, cap = make()
    vf = velocity_fn_factory(free)
    timesteps, sigmas = flow_schedule(CFG, 30, 5.0, "cpu")
    x = noise.clone()
    for k in range(30):
        x = x + (sigmas[k + 1] - sigmas[k]) * vf([x], timesteps[k].reshape(1, 1))[0]
    out = RLFlowSampler(CFG, cap, eta=0.0)(vf, [noise.clone()], num_steps=30, shift=5.0, seed=[1])[0]
    assert torch.equal(out, x)
    # a tiny eta moves the result by a tiny amount, proportional to eta
    d = [
        (RLFlowSampler(CFG, cap, eta=e)(vf, [noise.clone()], num_steps=30, shift=5.0, seed=[1])[0] - x).abs().max()
        for e in (1e-4, 1e-3)
    ]
    assert d[0] < 1e-3 and 5 < float(d[1] / d[0]) < 20


@pytest.mark.parametrize("eta", [0.3, 1.0])
def test_marginals_converge(eta):
    # Euler-30 itself is off for this narrow toy (std 0.237 vs 0.3: the last step jumps from sigma 0.147 to 0),
    # so: with many steps every eta reaches the data distribution, and at 30 steps a moderate eta stays at
    # Euler-30's answer. (Measured 11-19: K=400 std 0.2955/0.2952/0.2881 for eta 0/0.3/1; K=30 0.2365/0.2348/0.2124.)
    noise, free, cap = make(n=100_000)
    vf = velocity_fn_factory(free)
    out = RLFlowSampler(CFG, cap, eta=eta)(vf, [noise.clone()], num_steps=400, shift=5.0, seed=[3])[0][free]
    assert abs(float(out.mean()) - M) < 0.005 and abs(float(out.std()) - S0) < 0.015, (out.mean(), out.std())
    if eta <= 0.3:
        e30 = RLFlowSampler(CFG, cap, eta=0.0)(vf, [noise.clone()], num_steps=30, shift=5.0, seed=[3])[0][free]
        s30 = RLFlowSampler(CFG, cap, eta=eta)(vf, [noise.clone()], num_steps=30, shift=5.0, seed=[3])[0][free]
        assert abs(float(s30.std()) - float(e30.std())) < 0.005


def test_conditioned_and_padded_untouched():
    noise, free, cap = make()
    out = RLFlowSampler(CFG, cap, eta=1.0)(velocity_fn_factory(free), [noise.clone()], num_steps=30, shift=5.0, seed=[2])[0]
    assert torch.equal(out[~free], noise[~free])


def test_record_and_rescore_ratio_one():
    noise, free, cap = make()
    vf = velocity_fn_factory(free)
    s = RLFlowSampler(CFG, cap, eta=0.5, record=True)
    s(vf, [noise.clone()], num_steps=30, shift=5.0, seed=[4])
    items = s.trace[0]
    assert len(items) == 29  # the last step goes to sigma = 0: deterministic
    sc = RLFlowScorer(CFG, cap, items)
    sc(vf, [noise.clone()], num_steps=30, shift=5.0, seed=[4])
    for it, lp in zip(items, sc.logp):
        assert abs(float(lp) - it.logp) < 1e-3 * max(1.0, abs(it.logp)) * 1e-2
    # the injected noise is standard normal: logp ~ -n/2 (1 + log 2 pi) - n log std
    it = items[10]
    expect = -0.5 * it.n_free * (1 + 1.8378770664093453) - it.n_free * torch.log(torch.tensor(it.std))
    assert abs(it.logp - float(expect)) < 5 * (it.n_free**0.5)


def test_hybrid_single_step_and_seed_reproducible():
    noise, free, cap = make()
    vf = velocity_fn_factory(free)
    a = RLFlowSampler(CFG, cap, eta=1.0, random_step=(0, 20), record=True)
    o1 = a(vf, [noise.clone()], num_steps=30, shift=5.0, seed=[7])[0]
    assert len(a.trace[0]) == 1 and 0 <= a.trace[0][0].step <= 20
    o2 = a(vf, [noise.clone()], num_steps=30, shift=5.0, seed=[7])[0]
    assert torch.equal(o1, o2)
    o3 = a(vf, [noise.clone()], num_steps=30, shift=5.0, seed=[8])[0]
    assert not torch.equal(o1, o3)


def test_action_scope_only_noises_action_part():
    noise, free, cap = make()
    vf = velocity_fn_factory(free)
    euler = RLFlowSampler(CFG, cap, eta=0.0)(vf, [noise.clone()], num_steps=30, shift=5.0, seed=[5])[0]
    act = RLFlowSampler(CFG, cap, eta=1.0, scope="action")(vf, [noise.clone()], num_steps=30, shift=5.0, seed=[5])[0]
    nv = cap["n_vision"][0]
    assert torch.equal(act[:nv], euler[:nv]) and not torch.equal(act[nv:], euler[nv:])


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q"]))
