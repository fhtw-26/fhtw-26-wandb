import numpy as np
import pytest
import torch


def test_residual_projection_is_stable_trainable_and_saved(utilities, tmp_path):
    torch.manual_seed(7)
    model = utilities.ResidualConvBlock(3, 8, is_res=True).eval()
    x = torch.randn(2, 3, 16, 16)
    expected = model(x)
    torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
    before = model.conv1[0].weight.clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    expected.square().mean().backward()
    assert model.conv1[0].weight.grad is not None
    optimizer.step()
    assert not torch.equal(model.conv1[0].weight, before)
    path = tmp_path / 'weights.pt'
    torch.save(model.state_dict(), path)
    restored = utilities.ResidualConvBlock(3, 8, is_res=True).eval()
    restored.load_state_dict(torch.load(path, weights_only=True))
    torch.testing.assert_close(restored(x), model(x))


def test_forward_diffusion_matches_closed_form_and_zero_is_identity(utilities):
    perturb, _ = utilities.setup_ddpm(0.001, 0.02, 10, 'cpu')
    x = torch.full((2, 3, 4, 4), 0.25)
    noise = torch.ones_like(x)
    actual = perturb(x, torch.tensor([0, 7]), noise)
    alpha_bar = torch.cumprod(1 - torch.linspace(0.001, 0.02, 10), dim=0)[6]
    torch.testing.assert_close(actual[0], x[0])
    torch.testing.assert_close(actual[1], alpha_bar.sqrt() * x[1] + (1 - alpha_bar).sqrt() * noise[1])


def test_ddim_nondivisible_steps_finish_at_clean_image(utilities):
    calls = []

    def zero_noise(x, t, c):
        calls.append(float(t.item()))
        return torch.zeros_like(x)

    sampler = utilities.setup_ddim(0.001, 0.02, 10, 'cpu')
    initial = torch.full((1, 3, 4, 4), 0.1)
    sample, history = sampler(zero_noise, initial, torch.ones(1, 5), n=3)
    alpha_bar = torch.prod(1 - torch.linspace(0.001, 0.02, 10))
    torch.testing.assert_close(sample, initial / alpha_bar.sqrt())
    assert calls == pytest.approx([1.0, 0.7, 0.3])
    assert history.shape[0] == 3
    assert np.isfinite(history).all()
    for n in (0, 11):
        with pytest.raises(ValueError):
            sampler(zero_noise, initial, torch.ones(1, 5), n=n)


def test_validation_has_no_random_augmentation_and_repeatable_split(utilities, tmp_path):
    sprites = np.arange(20 * 16 * 16 * 3, dtype=np.uint8).reshape(20, 16, 16, 3)
    np.save(tmp_path / 'sprites_1788_16x16.npy', sprites)
    np.save(tmp_path / 'sprite_labels_nc_1788_16x16.npy', np.eye(5)[np.arange(20) % 5])
    train, valid = utilities.get_dataloaders(tmp_path, 4, 16, seed=42)
    train2, valid2 = utilities.get_dataloaders(tmp_path, 4, 16, seed=42)
    assert train.dataset.indices == train2.dataset.indices
    assert valid.dataset.indices == valid2.dataset.indices
    assert set(train.dataset.indices).isdisjoint(valid.dataset.indices)
    for _ in range(10):
        torch.testing.assert_close(valid.dataset[0][0], valid2.dataset[0][0], rtol=0, atol=0)
