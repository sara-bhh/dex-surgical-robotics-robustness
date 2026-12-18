from types import SimpleNamespace

import torch

from dex.agents.dex import DEX


def make_test_agent(sigma, seed=200001):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    return SimpleNamespace(
        k=5,
        guidance_noise_std=sigma,
        guidance_generator=generator,
        max_action=1.0
    )


# Create reproducible synthetic inputs.
generator = torch.Generator(device="cpu")
generator.manual_seed(42)

obs = torch.randn(128, 22, generator=generator)
obs_demo = torch.randn(128, 22, generator=generator)
action_demo = (
    torch.rand(128, 5, generator=generator) - 0.5
)

original_actions = action_demo.clone()

# Independently calculate the original DEX guidance.
distances = torch.cdist(obs, obs_demo)
values, indices = distances.topk(5, dim=1, largest=False)
weights = torch.nn.functional.softmin(values, dim=1)

expected = torch.stack([
    torch.mm(
        weights[i].unsqueeze(0),
        action_demo[indices[i]]
    ).squeeze(0)
    for i in range(128)
])

# Test 1: Zero noise must preserve original guidance exactly.
clean_agent = make_test_agent(0.0)

rng_before = clean_agent.guidance_generator.get_state().clone()

clean = DEX.compute_propagated_actions(
    clean_agent, obs, obs_demo, action_demo
)

assert torch.equal(clean, expected)
assert torch.equal(
    rng_before,
    clean_agent.guidance_generator.get_state()
)

print("PASS: Zero noise preserves original guidance exactly")

# Test 2: Non-zero noise changes the guidance.
noisy_agent = make_test_agent(0.2)

global_rng_before = torch.random.get_rng_state().clone()

noisy = DEX.compute_propagated_actions(
    noisy_agent, obs, obs_demo, action_demo
)

assert not torch.equal(clean, noisy)

print("PASS: Non-zero noise changes propagated guidance")

# Test 3: Independent noise must not alter the global RNG.
assert torch.equal(
    global_rng_before,
    torch.random.get_rng_state()
)

print("PASS: Global PyTorch RNG remains unchanged")

# Test 4: Same noise seed produces the same perturbations.
repeat = DEX.compute_propagated_actions(
    make_test_agent(0.2), obs, obs_demo, action_demo
)

assert torch.equal(noisy, repeat)

print("PASS: Identical noise seeds reproduce perturbations")

# Test 5: Different seeds produce different perturbations.
different = DEX.compute_propagated_actions(
    make_test_agent(0.2, seed=200002),
    obs, obs_demo, action_demo
)

assert not torch.equal(noisy, different)

print("PASS: Different seeds generate different perturbations")

# Test 6: Even extreme corruption respects action bounds.
extreme = DEX.compute_propagated_actions(
    make_test_agent(10.0), obs, obs_demo, action_demo
)

assert extreme.min().item() >= -1.0
assert extreme.max().item() <= 1.0
assert torch.any(extreme.abs() == 1.0)

print("PASS: Corrupted guidance is correctly clipped")

# Test 7: Demonstration actions must remain unchanged.
assert torch.equal(original_actions, action_demo)

print("PASS: Original demonstration actions remain unchanged")

# Measure the actual perturbations at the proposed levels.
print("\n===== NOISE SEVERITY CHECK =====")

for sigma in [0.0, 0.05, 0.10, 0.20]:
    corrupted = DEX.compute_propagated_actions(
        make_test_agent(sigma), obs, obs_demo, action_demo
    )

    difference = corrupted - clean

    print(
        f"Sigma={sigma:.2f} | "
        f"Mean error={difference.mean().item():.6f} | "
        f"Measured std={difference.std().item():.6f} | "
        f"MSE={difference.pow(2).mean().item():.6f}"
    )

print("\nALL GUIDANCE NOISE TESTS PASSED")
