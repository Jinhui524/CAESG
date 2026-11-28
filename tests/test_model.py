"""CAESG graph construction and prediction tests."""

import math
import unittest

import torch

from caesg.config import ExperimentConfig
from caesg.data import collate_prefix_batch
from caesg.model import (
    DirectedGraphLayer,
    NodeFeatureEncoder,
    TemporalInfluence,
    inverse_softplus,
)
from caesg.train import make_optimizer
from tests.helpers import inputs, setup_data, small_model


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)

    def test_gate_time_decay_pair_orientation_and_padding(self):
        influence = TemporalInfluence(3)
        with torch.no_grad():
            influence.theta_alpha[0, 1] = torch.log(torch.expm1(torch.tensor(2.0)))
        activity = torch.tensor([[0, 1, 0], [0, 1, 0]])
        elapsed = torch.tensor([[0.0, 1.0, 2.0], [0.0, 4.0, 4.0]])
        mask = torch.tensor([[True, True, True], [True, True, False]])
        omega, edge_mask, beta = influence.edge_scores(activity, elapsed, mask, 2)
        expected = 2.0 * math.exp(-float(beta.detach()) * math.log1p(1.0))
        self.assertAlmostEqual(omega[0, 1, 0].item(), expected, places=6)
        self.assertGreater(omega[0, 1, 0], omega[1, 1, 0])
        self.assertAlmostEqual(
            omega[0, 2, 1].item(),
            0.5 * math.exp(-float(beta.detach()) * math.log1p(2.0)),
            places=6,
        )
        self.assertFalse(edge_mask[1, 2, 0].item())
        self.assertFalse(edge_mask[:, 0].any().item())
        lengths = torch.tensor([3, 2])
        intensity, _, _ = influence.candidate_intensity(
            activity, elapsed, lengths, mask
        )
        self.assertEqual(intensity.shape, (2, 3))
        self.assertTrue(torch.all(intensity > 0))

    def test_edge_scores_match_per_lag_reference(self):
        influence = TemporalInfluence(4)
        activity = torch.randint(0, 4, (2, 6))
        elapsed = torch.tensor(
            [[0.0, 0.5, 2.0, 2.0, 7.0, 30.0], [0.0, 1.0, 1.0, 4.0, 4.0, 9.0]]
        )
        mask = torch.tensor([[True] * 6, [True] * 5 + [False]])
        window = 4
        omega, edge_mask, beta = influence.edge_scores(activity, elapsed, mask, window)
        alpha = influence.positive_parameters()[0]
        reference = torch.zeros_like(omega)
        reference_mask = torch.zeros_like(edge_mask)
        for lag in range(1, window + 1):
            source, target = activity[:, :-lag], activity[:, lag:]
            gap = (elapsed[:, lag:] - elapsed[:, :-lag]).clamp_min(0.0)
            value = alpha[source, target] * torch.exp(-beta * torch.log1p(gap))
            valid = mask[:, :-lag] & mask[:, lag:]
            reference[:, lag:, lag - 1] = value * valid.to(value.dtype)
            reference_mask[:, lag:, lag - 1] = valid
        self.assertTrue(torch.allclose(omega, reference, atol=1e-6))
        self.assertTrue(torch.equal(edge_mask, reference_mask))

    def test_gap_is_normalized_exactly_once(self):
        for scale in (1.0, 0.01, 0.5, 4.0):
            influence = TemporalInfluence(2, time_scale=scale)
            gap = torch.tensor([[1.0, 4.0]])
            expected = torch.log1p(gap)
            torch.testing.assert_close(influence.log_gap(gap), expected)
            with torch.no_grad():
                influence.theta_beta.fill_(inverse_softplus(0.5))
            beta = float(influence.positive_parameters()[1].detach())
            torch.testing.assert_close(
                influence.kernel(gap),
                torch.exp(-beta * torch.log1p(gap)),
            )

    def test_graph_layer_masks_padded_events(self):
        torch.manual_seed(0)
        layer = DirectedGraphLayer(
            hidden_dim=6,
            num_activities=3,
            attribute_names=["resource"],
            numeric_attribute_names=["amount"],
            history_window=4,
            dropout=0.0,
        )
        hidden = torch.randn(2, 5, 6)
        activity = torch.randint(0, 3, (2, 5))
        elapsed = torch.tensor([[0.0, 1.0, 1.0, 5.0, 6.0], [0.0, 2.0, 3.0, 3.0, 11.0]])
        attributes = {"resource": torch.randint(0, 4, (2, 5))}
        numeric = {"amount": torch.randn(2, 5)}
        missing = {"resource": torch.zeros(2, 5, dtype=torch.bool)}
        node_mask = torch.tensor([[True] * 5, [True, True, True, False, False]])
        window = 4
        omega = torch.rand(2, 5, window)
        edge_mask = torch.zeros(2, 5, window, dtype=torch.bool)
        for lag in range(1, window + 1):
            edge_mask[:, lag:, lag - 1] = node_mask[:, :-lag] & node_mask[:, lag:]
        output = layer(
            hidden,
            activity,
            elapsed,
            attributes,
            numeric,
            missing,
            omega,
            edge_mask,
            node_mask,
        )
        self.assertEqual(output.shape, hidden.shape)
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.equal(output[1, 3:], torch.zeros_like(output[1, 3:])))
        second = layer(
            output,
            activity,
            elapsed,
            attributes,
            numeric,
            missing,
            omega,
            edge_mask,
            node_mask,
        )
        self.assertTrue(torch.isfinite(second).all())

    def test_future_events_cannot_change_earlier_nodes(self):
        layer = DirectedGraphLayer(
            hidden_dim=4,
            num_activities=3,
            attribute_names=[],
            numeric_attribute_names=[],
            history_window=3,
            dropout=0.0,
        )
        hidden = torch.randn(1, 4, 4)
        mask = torch.tensor([[True, True, True, False]])
        hidden *= mask.unsqueeze(-1)
        activity = torch.tensor([[0, 1, 2, 0]])
        elapsed = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
        omega = torch.zeros(1, 4, 3)
        edge_mask = torch.zeros(1, 4, 3, dtype=torch.bool)
        omega[0, 1, 0] = 0.25
        omega[0, 2, 0] = 0.75
        edge_mask[0, 1, 0] = True
        edge_mask[0, 2, 0] = True
        edge_mask[0, 2, 1] = True
        empty = {}
        output = layer(
            hidden, activity, elapsed, empty, empty, empty, omega, edge_mask, mask
        )
        self.assertEqual(output.shape, hidden.shape)
        self.assertTrue(torch.isfinite(output).all())
        perturbed = hidden.clone()
        perturbed[:, 2] += 100.0
        perturbed_output = layer(
            perturbed, activity, elapsed, empty, empty, empty, omega, edge_mask, mask
        )
        torch.testing.assert_close(output[:, :2], perturbed_output[:, :2])

    def test_batch_padding_invariance_and_gradients(self):
        _, encoder, ds = setup_data()
        model = small_model(encoder).eval()
        single = collate_prefix_batch([ds[0]])
        mixed = collate_prefix_batch([ds[0], ds[2]])
        torch.testing.assert_close(
            model(**inputs(single))[0], model(**inputs(mixed))[0], atol=1e-6, rtol=1e-5
        )
        optimizer = make_optimizer(model, ExperimentConfig(weight_decay=0.1))
        before_alpha = model.influence.theta_alpha.detach().clone()
        before_beta = model.influence.theta_beta.detach().clone()
        loss = torch.nn.functional.cross_entropy(
            model(**inputs(mixed)), mixed["labels"]
        )
        loss.backward()
        self.assertGreater(model.influence.theta_alpha.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.influence.theta_beta.grad.abs().item(), 0.0)
        optimizer.step()
        self.assertFalse(torch.equal(before_alpha, model.influence.theta_alpha))
        self.assertFalse(torch.equal(before_beta, model.influence.theta_beta))
        self.assertTrue(torch.isfinite(model.influence.theta_alpha).all())

    def test_sparse_history_window_and_causal_edges(self):
        _, encoder, ds = setup_data()
        model = small_model(encoder).eval()
        batch = collate_prefix_batch([ds[2]])
        logits, aux = model(**inputs(batch), return_aux=True)
        self.assertEqual(logits.shape[-1], encoder.num_activities)
        edge_mask = aux["edge_mask"][0]
        for target in range(edge_mask.size(0)):
            valid_lags = torch.where(edge_mask[target])[0].tolist()
            self.assertTrue(all(lag < target for lag in valid_lags))
            if target > 0:
                self.assertIn(0, valid_lags)
        self.assertLessEqual(int(edge_mask.sum()), 4 * 4)
        self.assertTrue(torch.isfinite(aux["intensity"]).all())

    def test_continuous_delta_changes_prediction(self):
        _, encoder, ds = setup_data()
        model = small_model(encoder).eval()
        batch = collate_prefix_batch([ds[1]])
        original = model(**inputs(batch))
        changed = dict(inputs(batch))
        changed["delta"] = batch["delta"].clone()
        changed["delta"][0, 1] += 3.0
        altered = model(**changed)
        self.assertFalse(torch.allclose(original, altered))

    def test_continuous_elapsed_is_log_compressed(self):
        out = NodeFeatureEncoder.continuous_time_features(
            torch.tensor([1.0, 8.0]),
            torch.tensor([10000.0, 0.0]),
        )
        self.assertTrue(torch.isfinite(out).all())
        self.assertLess(float(out[0, 1]), 20.0)
        self.assertAlmostEqual(float(out[1, 1]), 0.0)
        clamped = NodeFeatureEncoder.continuous_time_features(
            torch.tensor([0.0]), torch.tensor([-5.0])
        )
        self.assertTrue(torch.isfinite(clamped).all())

    def test_intensity_prior_is_normalized_and_bounded(self):
        _, encoder, ds = setup_data()
        model = small_model(encoder).eval()
        logits, aux = model(**inputs(collate_prefix_batch([ds[2]])), return_aux=True)
        self.assertTrue(torch.isfinite(logits).all())
        torch.testing.assert_close(
            torch.logsumexp(aux["normalized_log_intensity"], dim=-1),
            torch.zeros(1),
            atol=1e-6,
            rtol=1e-6,
        )
        self.assertGreaterEqual(aux["intensity_scale"].item(), 0.0)
        self.assertLessEqual(aux["intensity_scale"].item(), 1.0)
        self.assertTrue(torch.all(aux["omega_scale"] >= 0.0))
        self.assertTrue(torch.all(aux["omega_scale"] <= 1.0))

    def test_edge_descriptors_preserve_directed_changes(self):
        layer = DirectedGraphLayer(
            hidden_dim=4,
            num_activities=2,
            attribute_names=["resource"],
            numeric_attribute_names=["amount"],
            history_window=2,
            dropout=0.0,
        )
        elapsed = torch.tensor([[0.0, 2.0, 5.0]])
        descriptors = layer._static_edge_features(
            elapsed,
            torch.full((1, 3, 2, 1), 2.0),
            {"resource": torch.tensor([[2, 3, 2]])},
            {"amount": torch.tensor([[1.0, 4.0, 2.0]])},
            {"resource": torch.tensor([[False, True, False]])},
            layer._slot_positions(3, 2, elapsed.device),
            3,
            2,
        )
        expected = torch.tensor(
            [
                [3.0, math.log1p(3.0), math.log(2.0), 0.0, 1.0, -2.0, 2.0],
                [5.0, math.log1p(5.0), math.log(2.0), 1.0, 0.0, 1.0, 1.0],
            ]
        )
        torch.testing.assert_close(descriptors[0, 2], expected)

    def test_immediate_predecessor_without_older_history_has_finite_gradients(self):
        _, encoder, ds = setup_data()
        model = small_model(encoder, history_window=1)
        batch = collate_prefix_batch([ds[0], ds[2]])
        logits, aux = model(**inputs(batch), return_aux=True)
        self.assertEqual(aux["edge_mask"].size(-1), 1)
        self.assertEqual(aux["attention_entropy"].item(), 0.0)
        torch.nn.functional.cross_entropy(logits, batch["labels"]).backward()
        for parameter in model.parameters():
            if parameter.grad is not None:
                self.assertTrue(torch.isfinite(parameter.grad).all())
