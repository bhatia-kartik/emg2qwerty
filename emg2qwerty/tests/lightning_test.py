import torch
from omegaconf import DictConfig, OmegaConf

from emg2qwerty.charset import charset
from emg2qwerty.lightning import ConformerCTCModule, TDSConvCTCModule


def _common_configs() -> dict[str, DictConfig]:
    return {
        "optimizer": OmegaConf.create({}),
        "lr_scheduler": OmegaConf.create({}),
        "decoder": OmegaConf.create(
            {"_target_": "emg2qwerty.decoder.CTCGreedyDecoder"}
        ),
    }


def test_conformer_ctc_forward_handles_padded_batch():
    module = ConformerCTCModule(
        in_features=16 * 33,
        conformer_dim=8,
        conformer_depth=1,
        conformer_heads=4,
        conformer_ffn_dim=32,
        conformer_kernel_size=3,
        **_common_configs(),
    )
    module.eval()
    inputs = torch.randn(8, 2, 2, 16, 33)
    input_lengths = torch.tensor([8, 6], dtype=torch.int32)

    with torch.no_grad():
        emissions, emission_lengths = module(inputs, input_lengths)

    assert emissions.shape == (8, 2, charset().num_classes)
    assert emission_lengths.tolist() == [8, 6]
    assert torch.isfinite(emissions).all()


def test_conformer_training_step_uses_encoder_lengths(monkeypatch):
    module = ConformerCTCModule(
        in_features=16 * 33,
        conformer_dim=8,
        conformer_depth=1,
        conformer_heads=4,
        conformer_ffn_dim=32,
        conformer_kernel_size=3,
        **_common_configs(),
    )
    monkeypatch.setattr(module, "log", lambda *args, **kwargs: None)
    labels = charset()
    targets = torch.tensor(
        [
            [labels.key_to_label("a"), labels.key_to_label("b")],
            [labels.key_to_label("c"), 0],
        ]
    )
    batch = {
        "inputs": torch.randn(8, 2, 2, 16, 33),
        "input_lengths": torch.tensor([8, 6], dtype=torch.int32),
        "targets": targets,
        "target_lengths": torch.tensor([2, 1], dtype=torch.int32),
    }

    loss = module.training_step(batch)
    loss.backward()

    assert torch.isfinite(loss)
    assert any(parameter.grad is not None for parameter in module.parameters())


def test_tds_ctc_forward_keeps_temporal_length_adjustment():
    module = TDSConvCTCModule(
        in_features=16 * 33,
        mlp_features=[8],
        block_channels=[4],
        kernel_width=3,
        **_common_configs(),
    )
    inputs = torch.randn(8, 2, 2, 16, 33)
    input_lengths = torch.tensor([8, 6], dtype=torch.int32)

    emissions, emission_lengths = module._forward_with_lengths(
        inputs, input_lengths
    )

    assert emissions.shape == (6, 2, charset().num_classes)
    assert emission_lengths.tolist() == [6, 4]
