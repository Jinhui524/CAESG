"""CAESG event encoder, temporal influence and directed graph layers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F


def inverse_softplus(value: float) -> float:
    value_tensor = torch.tensor(float(value), dtype=torch.float32)
    return float(torch.log(torch.expm1(value_tensor)))


def inverse_sigmoid(value: float, maximum: float = 1.0) -> float:
    """Return a logit initializing ``maximum * sigmoid(raw)`` to ``value``."""

    if maximum <= 0.0:
        raise ValueError("maximum must be positive")
    ratio = min(max(float(value) / float(maximum), 1e-5), 1.0 - 1e-5)
    return float(math.log(ratio / (1.0 - ratio)))


def sinusoidal_position_encoding(
    length: int, dimension: int, device: torch.device
) -> torch.Tensor:
    """Return the standard fixed sinusoidal encoding for positions 0..length-1."""

    if length == 0:
        return torch.empty((0, dimension), device=device)
    positions = torch.arange(length, dtype=torch.float32, device=device).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, dimension, 2, dtype=torch.float32, device=device)
        * (-math.log(10000.0) / max(dimension, 1))
    )
    encoding = torch.zeros((length, dimension), device=device)
    encoding[:, 0::2] = torch.sin(positions * div_term)
    encoding[:, 1::2] = torch.cos(positions * div_term[: encoding[:, 1::2].shape[1]])
    return encoding


class NodeFeatureEncoder(nn.Module):
    """Embed activities, attributes, time buckets, continuous time and position."""

    def __init__(
        self,
        num_activities: int,
        attribute_vocab_sizes: Mapping[str, int],
        duration_bin_count: int,
        elapsed_bin_count: int,
        embedding_dim: int,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.activity_embedding = nn.Embedding(num_activities, embedding_dim)
        self.attribute_names = list(attribute_vocab_sizes.keys())
        self.attribute_embeddings = nn.ModuleDict(
            {
                f"attr_{idx}": nn.Embedding(size, embedding_dim, padding_idx=0)
                for idx, size in enumerate(attribute_vocab_sizes.values())
            }
        )
        self.attribute_embedding_keys = {
            name: f"attr_{idx}" for idx, name in enumerate(self.attribute_names)
        }
        self.duration_embedding = nn.Embedding(duration_bin_count, embedding_dim)
        self.elapsed_embedding = nn.Embedding(elapsed_bin_count, embedding_dim)
        self.continuous_time_projection = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        input_dim = embedding_dim * (3 + len(self.attribute_names)) + 2 * hidden_dim
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    @staticmethod
    def continuous_time_features(
        delta: torch.Tensor, elapsed: torch.Tensor
    ) -> torch.Tensor:
        """Return ``[..., 2]`` log-scaled ``(delta, elapsed)`` channels."""

        log_elapsed = torch.log1p(elapsed.clamp_min(0.0))
        stacked = torch.stack([delta, log_elapsed], dim=-1)
        return torch.nan_to_num(stacked, nan=0.0, posinf=0.0, neginf=0.0)

    def forward(
        self,
        activity: torch.Tensor,
        attributes: Mapping[str, torch.Tensor],
        duration_bin: torch.Tensor,
        elapsed_bin: torch.Tensor,
        node_mask: torch.Tensor,
        delta: torch.Tensor | None = None,
        elapsed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pieces = [self.activity_embedding(activity)]
        for name in self.attribute_names:
            pieces.append(
                self.attribute_embeddings[self.attribute_embedding_keys[name]](
                    attributes[name]
                )
            )
        pieces.extend(
            [self.duration_embedding(duration_bin), self.elapsed_embedding(elapsed_bin)]
        )
        batch_size, sequence_length = activity.shape
        position = sinusoidal_position_encoding(
            sequence_length, self.hidden_dim, activity.device
        )
        position = position.unsqueeze(0).expand(batch_size, -1, -1)
        if delta is None:
            delta = torch.zeros_like(position[..., 0])
        if elapsed is None:
            elapsed = torch.zeros_like(position[..., 0])
        continuous_time = self.continuous_time_features(delta, elapsed)
        continuous_time = self.continuous_time_projection(continuous_time)
        output = self.projection(
            torch.cat(pieces + [position, continuous_time], dim=-1)
        )
        return output * node_mask.unsqueeze(-1).to(output.dtype)


class TemporalInfluence(nn.Module):
    """Hawkes-inspired temporal excitation and candidate intensity prior."""

    def __init__(
        self,
        num_activities: int,
        initial_alpha: float = 0.5,
        initial_beta: float = 0.5,
        initial_mu: float = 0.1,
        epsilon: float = 1e-6,
        time_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.epsilon = epsilon
        self.num_activities = num_activities
        self.register_buffer(
            "time_scale",
            torch.tensor(max(float(time_scale), epsilon), dtype=torch.float32),
        )
        self.theta_alpha = nn.Parameter(
            torch.full(
                (num_activities, num_activities),
                inverse_softplus(initial_alpha),
            )
        )
        self.theta_beta = nn.Parameter(torch.tensor(inverse_softplus(initial_beta)))
        self.theta_mu = nn.Parameter(
            torch.full((num_activities,), inverse_softplus(initial_mu))
        )

    def positive_parameters(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        alpha = F.softplus(self.theta_alpha)
        beta = F.softplus(self.theta_beta) + self.epsilon
        mu = F.softplus(self.theta_mu) + self.epsilon
        return alpha, beta, mu

    def log_gap(self, gap: torch.Tensor) -> torch.Tensor:
        """Log-transform a gap already scaled by the training median interval."""

        return torch.log1p(gap)

    def kernel(self, gap: torch.Tensor) -> torch.Tensor:
        """Apply Hawkes-inspired decay to the log time gap."""

        beta = self.positive_parameters()[1]
        return torch.exp(-beta * self.log_gap(gap))

    def edge_scores(
        self,
        activity: torch.Tensor,
        elapsed: torch.Tensor,
        node_mask: torch.Tensor,
        history_window: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return lag-aligned omega [B,L,H], edge mask and beta."""

        if history_window < 1:
            raise ValueError("history_window must be at least one")
        batch_size, sequence_length = activity.shape
        window = min(history_window, max(sequence_length - 1, 1))
        alpha, beta, _ = self.positive_parameters()
        lags = torch.arange(1, window + 1, device=activity.device).view(1, 1, window)
        positions = torch.arange(sequence_length, device=activity.device).view(
            1, sequence_length, 1
        )
        target_positions = positions.expand(batch_size, sequence_length, window)
        source_positions = (
            (positions - lags).clamp_min(0).expand(batch_size, sequence_length, window)
        )
        source_mask = (
            torch.gather(
                node_mask.to(torch.int8), 1, source_positions.reshape(batch_size, -1)
            )
            .view(batch_size, sequence_length, window)
            .bool()
        )
        valid = (positions - lags >= 0) & node_mask.unsqueeze(-1) & source_mask
        gather_target = target_positions.reshape(batch_size, -1)
        gather_source = source_positions.reshape(batch_size, -1)
        target_activity = torch.gather(activity, 1, gather_target).view(
            batch_size, sequence_length, window
        )
        source_activity = torch.gather(activity, 1, gather_source).view(
            batch_size, sequence_length, window
        )
        target_time = torch.gather(elapsed, 1, gather_target).view(
            batch_size, sequence_length, window
        )
        source_time = torch.gather(elapsed, 1, gather_source).view(
            batch_size, sequence_length, window
        )
        gap = (target_time - source_time).clamp_min(0.0)
        pair_alpha = alpha[source_activity, target_activity]
        pair_omega = pair_alpha * self.kernel(gap)
        omega = torch.where(valid, pair_omega, torch.zeros_like(pair_omega))
        return omega, valid, beta

    def candidate_intensity(
        self,
        activity: torch.Tensor,
        elapsed: torch.Tensor,
        lengths: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute all-candidate intensity at the end of each prefix."""

        alpha, beta, mu = self.positive_parameters()
        batch_index = torch.arange(activity.size(0), device=activity.device)
        last_index = lengths.to(activity.device) - 1
        last_time = elapsed[batch_index, last_index]
        gap = (last_time.unsqueeze(1) - elapsed).clamp_min(0.0)
        kernel = self.kernel(gap) * node_mask.to(elapsed.dtype)
        source_alpha = alpha[activity]
        intensity = mu.unsqueeze(0) + (source_alpha * kernel.unsqueeze(-1)).sum(dim=1)
        return intensity, beta, mu


class DirectedGraphLayer(nn.Module):
    """Edge-conditioned causal attention over a fixed recent-history window."""

    def __init__(
        self,
        hidden_dim: int,
        num_activities: int,
        attribute_names: Sequence[str],
        numeric_attribute_names: Sequence[str],
        history_window: int,
        dropout: float,
        pair_dim: int = 16,
        lag_dim: int = 8,
        time_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if history_window < 1:
            raise ValueError("history_window must be at least one")
        self.hidden_dim = hidden_dim
        self.history_window = history_window
        self.register_buffer(
            "time_scale",
            torch.tensor(max(float(time_scale), 1e-6), dtype=torch.float32),
        )
        self.attribute_names = list(attribute_names)
        self.numeric_attribute_names = list(numeric_attribute_names)
        self.num_activities = num_activities
        self.pair_projection = nn.Sequential(
            nn.Linear(2, pair_dim),
            nn.ReLU(),
        )
        self.lag_embedding = nn.Embedding(history_window + 1, lag_dim)
        static_dim = (
            3 + 2 * len(self.attribute_names) + 2 * len(self.numeric_attribute_names)
        )
        self.static_dim = static_dim
        edge_input_dim = 3 * hidden_dim + pair_dim + lag_dim + static_dim
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.query_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.edge_value_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.edge_score = nn.Linear(hidden_dim, 1)
        self.self_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.omega_scale_max = 1.0
        self.theta_omega_scale = nn.Parameter(
            torch.tensor(inverse_sigmoid(0.1, self.omega_scale_max))
        )
        self.last_attention_entropy = torch.tensor(0.0)
        self.last_seq_gate_mean = torch.tensor(0.0)
        self._slot_cache: dict = {}

    def omega_scale_value(self) -> torch.Tensor:
        return self.omega_scale_max * torch.sigmoid(self.theta_omega_scale)

    @property
    def omega_scale(self) -> torch.Tensor:
        """Bounded non-negative value used in edge attention."""

        return self.omega_scale_value()

    def _slot_positions(
        self,
        sequence_length: int,
        window: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Return the cached ``[window * L]`` source index of every edge slot."""

        key = (sequence_length, window, str(device))
        cached = self._slot_cache.get(key)
        if cached is not None:
            return cached
        positions = torch.arange(sequence_length, device=device).view(
            1, sequence_length
        )
        lags = torch.arange(1, window + 1, device=device).view(window, 1)
        sources = (positions - lags).clamp_min(0).reshape(-1).contiguous()
        self._slot_cache[key] = sources
        return sources

    @staticmethod
    def _gather_slots(
        values: torch.Tensor,
        index: torch.Tensor,
        sequence_length: int,
        window: int,
    ) -> torch.Tensor:
        """Gather ``[B, L, ...]`` into ``[B, L, window, ...]`` along the event axis."""

        batch = values.size(0)
        is_bool = values.dtype == torch.bool
        source = values.to(torch.int8) if is_bool else values
        gathered = torch.index_select(source, 1, index)
        if source.dim() == 2:
            gathered = gathered.view(batch, window, sequence_length).transpose(1, 2)
        else:
            gathered = gathered.view(
                batch, window, sequence_length, source.size(-1)
            ).transpose(1, 2)
        return gathered.bool() if is_bool else gathered

    def _lag_embeddings(
        self, sequence_length: int, window: int, device: torch.device, batch_size: int
    ) -> torch.Tensor:
        """Return ``[B, L, W, lag_dim]`` lag embeddings."""

        key = ("lag_ids", sequence_length, window, str(device))
        lags = self._slot_cache.get(key)
        if lags is None:
            lags = torch.arange(1, window + 1, device=device).view(1, window, 1)
            lags = lags.expand(1, window, sequence_length).transpose(1, 2).contiguous()
            self._slot_cache[key] = lags
        return self.lag_embedding(lags).expand(batch_size, -1, -1, -1)

    def _static_edge_features(
        self,
        elapsed: torch.Tensor,
        pair_alpha: torch.Tensor,
        attributes: Mapping[str, torch.Tensor],
        numeric_attributes: Mapping[str, torch.Tensor],
        attribute_missing: Mapping[str, torch.Tensor],
        sources: torch.Tensor,
        sequence_length: int,
        window: int,
    ) -> torch.Tensor:
        """Return ``[B, L, W, static_dim]`` change descriptors for every slot."""

        source_elapsed = self._gather_slots(elapsed, sources, sequence_length, window)
        gap = (elapsed.unsqueeze(2) - source_elapsed).clamp_min(0.0)
        log_gap = torch.log1p(gap)
        pieces = [gap.unsqueeze(-1), log_gap.unsqueeze(-1)]
        pieces.append(torch.log(pair_alpha.clamp_min(1e-6)))
        for name in self.attribute_names:
            values = attributes[name]
            source_values = self._gather_slots(values, sources, sequence_length, window)
            same = (values.unsqueeze(2) == source_values).to(gap.dtype)
            missing = attribute_missing[name]
            missing_change = (
                self._gather_slots(missing, sources, sequence_length, window)
                != missing.unsqueeze(2)
            ).to(gap.dtype)
            pieces.extend([same.unsqueeze(-1), missing_change.unsqueeze(-1)])
        for name in self.numeric_attribute_names:
            values = numeric_attributes[name]
            difference = values.unsqueeze(2) - self._gather_slots(
                values, sources, sequence_length, window
            )
            pieces.extend([difference.unsqueeze(-1), difference.abs().unsqueeze(-1)])
        return torch.cat(pieces, dim=-1)

    def forward(
        self,
        hidden: torch.Tensor,
        activity: torch.Tensor,
        elapsed: torch.Tensor,
        attributes: Mapping[str, torch.Tensor],
        numeric_attributes: Mapping[str, torch.Tensor],
        attribute_missing: Mapping[str, torch.Tensor],
        omega: torch.Tensor,
        edge_mask: torch.Tensor,
        node_mask: torch.Tensor,
        alpha: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, sequence_length, _ = hidden.shape
        window = omega.size(-1)
        sources = self._slot_positions(sequence_length, window, hidden.device)
        source_hidden = self._gather_slots(hidden, sources, sequence_length, window)
        target_hidden = hidden.unsqueeze(2).expand(
            batch_size, sequence_length, window, self.hidden_dim
        )
        source_activity = self._gather_slots(activity, sources, sequence_length, window)
        target_activity = activity.unsqueeze(2)
        if alpha is None:
            pair_statistic = torch.ones_like(omega).unsqueeze(-1)
        else:
            pair_statistic = alpha.to(omega.dtype)[
                source_activity, target_activity
            ].unsqueeze(-1)
        pair = self.pair_projection(
            torch.cat(
                [pair_statistic, torch.log(pair_statistic.clamp_min(1e-6))], dim=-1
            )
        )
        lag_emb = self._lag_embeddings(
            sequence_length, window, hidden.device, batch_size
        )
        static = self._static_edge_features(
            elapsed,
            pair_statistic,
            attributes,
            numeric_attributes,
            attribute_missing,
            sources,
            sequence_length,
            window,
        )
        hidden_difference = target_hidden - source_hidden
        edge_input = torch.cat(
            [
                source_hidden,
                target_hidden,
                hidden_difference,
                pair,
                lag_emb,
                static,
            ],
            dim=-1,
        )
        edge_repr = self.edge_encoder(edge_input)
        query = self.query_projection(hidden).unsqueeze(2)
        score = (query * self.key_projection(source_hidden)).sum(dim=-1) / math.sqrt(
            self.hidden_dim
        ) + self.edge_score(edge_repr).squeeze(-1)
        score = score + self.omega_scale_value() * torch.log1p(omega)
        values = self.value_projection(source_hidden) + self.edge_value_projection(
            edge_repr
        )

        seq_score = score[:, :, 0]
        seq_values = values[:, :, 0]
        seq_valid = edge_mask[:, :, 0]

        # The immediate predecessor has a separate gate.
        hist_mask = edge_mask.clone()
        hist_mask[:, :, 0] = False
        has_history = hist_mask.any(dim=-1, keepdim=True)
        # Fully masked rows need finite logits for a finite softmax gradient.
        safe_mask = hist_mask | ~has_history
        masked_scores = score.masked_fill(~safe_mask, float("-inf"))
        weights = torch.softmax(masked_scores, dim=-1)
        weights = torch.where(hist_mask, weights, torch.zeros_like(weights))
        weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
        hist_message = (weights.unsqueeze(-1) * values).sum(dim=2)

        seq_gate = torch.sigmoid(seq_score).unsqueeze(-1)
        seq_message = seq_values * seq_gate * seq_valid.unsqueeze(-1).to(hidden.dtype)
        message = self.self_projection(hidden) + seq_message + hist_message
        output = self.norm(hidden + self.dropout(F.relu(message)))
        output = output * node_mask.unsqueeze(-1).to(output.dtype)

        valid_targets = node_mask & (hist_mask.any(dim=-1))
        entropy = -(
            weights * torch.log(weights.clamp_min(torch.finfo(weights.dtype).tiny))
        ).sum(dim=-1)
        if valid_targets.any():
            self.last_attention_entropy = (
                entropy.masked_select(valid_targets).mean().detach()
            )
        else:
            self.last_attention_entropy = hidden.new_zeros(())
        self.last_seq_gate_mean = (
            seq_gate.squeeze(-1).masked_select(seq_valid).mean().detach()
            if seq_valid.any()
            else hidden.new_zeros(())
        )
        return output


class CAESG(nn.Module):
    """Next-activity predictor over sparse causal history graphs."""

    MODEL_VERSION = "causal_history_v6"

    def __init__(
        self,
        num_activities: int,
        attribute_vocab_sizes: Mapping[str, int],
        duration_bin_count: int,
        elapsed_bin_count: int,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
        graph_layers: int = 2,
        dropout: float = 0.2,
        history_window: int = 32,
        attribute_names: Sequence[str] | None = None,
        numeric_attribute_names: Sequence[str] | None = None,
        initial_alpha: float = 0.5,
        initial_beta: float = 0.5,
        initial_mu: float = 0.1,
        intensity_scale_init: float = 0.1,
        intensity_scale_max: float = 1.0,
        omega_scale_init: float = 0.1,
        omega_scale_max: float = 1.0,
        time_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_activities = num_activities
        self.history_window = int(history_window)
        if graph_layers < 0:
            raise ValueError("graph_layers must be non-negative")
        if self.history_window < 1:
            raise ValueError("history_window must be at least one")
        resolved_attribute_names = list(attribute_names or attribute_vocab_sizes.keys())
        resolved_numeric_names = list(numeric_attribute_names or [])
        self.node_encoder = NodeFeatureEncoder(
            num_activities=num_activities,
            attribute_vocab_sizes=attribute_vocab_sizes,
            duration_bin_count=duration_bin_count,
            elapsed_bin_count=elapsed_bin_count,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.influence = TemporalInfluence(
            num_activities,
            initial_alpha=initial_alpha,
            initial_beta=initial_beta,
            initial_mu=initial_mu,
            time_scale=time_scale,
        )
        self.graph_layers = nn.ModuleList(
            [
                DirectedGraphLayer(
                    hidden_dim=hidden_dim,
                    num_activities=num_activities,
                    attribute_names=resolved_attribute_names,
                    numeric_attribute_names=resolved_numeric_names,
                    history_window=self.history_window,
                    dropout=dropout,
                    time_scale=time_scale,
                )
                for _ in range(graph_layers)
            ]
        )
        if intensity_scale_max <= 0.0:
            raise ValueError("intensity_scale_max must be positive")
        if not 0.0 < intensity_scale_init <= intensity_scale_max:
            raise ValueError(
                "intensity_scale_init must lie in (0, intensity_scale_max]"
            )
        self.intensity_scale_max = float(intensity_scale_max)
        self.theta_intensity_scale = nn.Parameter(
            torch.tensor(
                inverse_sigmoid(intensity_scale_init, self.intensity_scale_max)
            )
        )
        if not 0.0 < omega_scale_init <= omega_scale_max:
            raise ValueError("omega_scale_init must lie in (0, omega_scale_max]")
        for layer in self.graph_layers:
            layer.omega_scale_max = float(omega_scale_max)
            with torch.no_grad():
                layer.theta_omega_scale.fill_(
                    inverse_sigmoid(omega_scale_init, omega_scale_max)
                )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 3, num_activities),
        )

    def forward(
        self,
        activity: torch.Tensor,
        attributes: Mapping[str, torch.Tensor],
        duration_bin: torch.Tensor,
        elapsed_bin: torch.Tensor,
        delta: torch.Tensor,
        elapsed: torch.Tensor,
        lengths: torch.Tensor,
        node_mask: torch.Tensor,
        numeric_attributes: Mapping[str, torch.Tensor],
        attribute_missing: Mapping[str, torch.Tensor],
        return_aux: bool = False,
    ):
        hidden = self.node_encoder(
            activity,
            attributes,
            duration_bin,
            elapsed_bin,
            node_mask,
            delta=delta,
            elapsed=elapsed,
        )
        omega, edge_mask, _ = self.influence.edge_scores(
            activity, elapsed, node_mask, self.history_window
        )
        alpha, _, _ = self.influence.positive_parameters()
        for layer in self.graph_layers:
            hidden = layer(
                hidden,
                activity,
                elapsed,
                attributes,
                numeric_attributes,
                attribute_missing,
                omega,
                edge_mask,
                node_mask,
                alpha=alpha,
            )
        batch_index = torch.arange(hidden.size(0), device=hidden.device)
        last_index = lengths.to(hidden.device) - 1
        last = hidden[batch_index, last_index]
        previous_index = (last_index - 1).clamp_min(0)
        previous = hidden[batch_index, previous_index]
        last_delta = last - previous
        mask = node_mask.unsqueeze(-1).to(hidden.dtype)
        mean = (hidden * mask).sum(dim=1) / lengths.clamp_min(1).to(
            hidden.dtype
        ).unsqueeze(-1)
        graph_representation = torch.cat([last, mean, last_delta], dim=-1)
        logits = self.classifier(graph_representation)
        intensity, beta, mu = self.influence.candidate_intensity(
            activity, elapsed, lengths, node_mask
        )
        intensity_scale = self.intensity_scale_max * torch.sigmoid(
            self.theta_intensity_scale
        )
        log_intensity = torch.log(intensity.clamp_min(self.influence.epsilon))
        normalized_log_intensity = log_intensity - torch.logsumexp(
            log_intensity, dim=-1, keepdim=True
        )
        logits = logits + intensity_scale * normalized_log_intensity
        if return_aux:
            if self.graph_layers:
                attention_entropy = torch.stack(
                    [layer.last_attention_entropy for layer in self.graph_layers]
                ).mean()
                seq_gate_mean = torch.stack(
                    [layer.last_seq_gate_mean for layer in self.graph_layers]
                ).mean()
                omega_scale = torch.stack(
                    [layer.omega_scale_value() for layer in self.graph_layers]
                )
            else:
                attention_entropy = hidden.new_zeros(())
                seq_gate_mean = hidden.new_zeros(())
                omega_scale = hidden.new_zeros(0)
            return logits, {
                "omega": omega,
                "edge_mask": edge_mask,
                "alpha": alpha,
                "beta": beta,
                "mu": mu,
                "intensity": intensity,
                "intensity_scale": intensity_scale,
                "normalized_log_intensity": normalized_log_intensity,
                "omega_scale": omega_scale,
                "attention_entropy": attention_entropy,
                "seq_gate_mean": seq_gate_mean,
            }
        return logits
