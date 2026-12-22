"""Phi and Persimmon decoder bodies take positions before the forward batch.

Breakable and full prefill CUDA graph capture call the transformer body as
``layer_model.forward(input_ids, positions, forward_batch, **kwargs)``.
"""

import inspect
import types
import unittest

import torch
from torch import nn

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.models.persimmon import PersimmonModel
from sglang.srt.models.phi import PhiModel

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HIDDEN = 4


class _RecordingLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, position_ids, forward_batch, hidden_states):
        self.calls.append((position_ids, forward_batch))
        return hidden_states


def _make_body(cls, num_layers=2):
    # Build the decoder body without its parallel layers, which need a
    # distributed setup; only forward's argument handling is under test.
    model = cls.__new__(cls)
    nn.Module.__init__(model)
    model.embed_tokens = nn.Embedding(16, HIDDEN)
    model.layers = nn.ModuleList(_RecordingLayer() for _ in range(num_layers))
    model.start_layer = 0
    model.end_layer = num_layers
    model.final_layernorm = nn.Identity()
    if cls is PersimmonModel:
        model.pp_group = types.SimpleNamespace(is_first_rank=True, is_last_rank=True)
    return model


class TestPhiPersimmonLayerModelArgs(CustomTestCase):
    def test_signature_matches_capture_order(self):
        for cls in (PhiModel, PersimmonModel):
            with self.subTest(model=cls.__name__):
                params = list(inspect.signature(cls.forward).parameters)
                self.assertEqual(
                    params[:4], ["self", "input_ids", "positions", "forward_batch"]
                )

    def test_positional_call_like_graph_capture(self):
        input_ids = torch.tensor([1, 2, 3])
        positions = torch.tensor([0, 1, 2])
        forward_batch = object()
        for cls in (PhiModel, PersimmonModel):
            with self.subTest(model=cls.__name__):
                model = _make_body(cls)
                out = model.forward(input_ids, positions, forward_batch)
                self.assertEqual(out.shape, (3, HIDDEN))
                for layer in model.layers:
                    self.assertEqual(len(layer.calls), 1)
                    got_positions, got_batch = layer.calls[0]
                    self.assertIs(got_positions, positions)
                    self.assertIs(got_batch, forward_batch)

    def test_keyword_call_with_inputs_embeds(self):
        positions = torch.tensor([0, 1])
        forward_batch = object()
        embeds = torch.randn(2, HIDDEN)
        for cls in (PhiModel, PersimmonModel):
            with self.subTest(model=cls.__name__):
                model = _make_body(cls)
                out = model(
                    input_ids=None,
                    positions=positions,
                    forward_batch=forward_batch,
                    inputs_embeds=embeds,
                )
                torch.testing.assert_close(out, embeds)
                got_positions, got_batch = model.layers[0].calls[0]
                self.assertIs(got_positions, positions)
                self.assertIs(got_batch, forward_batch)


if __name__ == "__main__":
    unittest.main()
