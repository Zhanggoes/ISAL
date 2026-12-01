"""Information-selective anchor learning for multi-view clustering.

Unfolded encoding follows Xu et al., AAAI 2026.

The public runner enables the feature gate and its selection/reconstruction
losses. Historical auxiliary options remain disabled for compatibility with
the verified model states. Response-quality inference is in method/inference.py.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from utils.cl_loss import con_inter_view, con_reg_loss


def _col_normalize(matrix: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """L2-normalize every column of a 2-D matrix."""
    return matrix / matrix.norm(dim=0, keepdim=True).clamp_min(eps)


def _col_l1_normalize_safe(
    matrix: torch.Tensor,
    eps: float = 1e-12,
    min_denom: float = 1e-6,
) -> torch.Tensor:
    """Safely L1-normalize every column of a non-negative matrix."""
    denom = matrix.sum(dim=0, keepdim=True).clamp_min(min_denom)
    return matrix / (denom + eps)


def _mean_stack(tensors: List[torch.Tensor]) -> torch.Tensor:
    if not tensors:
        raise ValueError("Expected at least one tensor.")
    return torch.stack(tensors, dim=0).mean(dim=0)


class ISAL(nn.Module):
    """Train the gated unfolded representation and shared clustering head."""

    def __init__(
        self,
        m_list,
        k,
        a,
        v,
        layer=5,
        seed=1,
        device="cpu",
        anchor_init=None,
        lamb=1e-1,
        temperature=1.0,
        reg=1.0,
        info=True,
        zero_unfold_bias=True,
        use_inverse_updates=False,
        nonnegative_coefficients=True,
        normalize_unfold_anchors=True,

        # Soft A-Gate (restored from the useful earlier version).
        use_component_gate=True,
        component_gate_logit_init=-1.2,
        component_gate_temp=0.7,
        component_gate_binary_weight=5e-3,
        component_gate_density_weight=1e-2,
        component_gate_recon_weight=5e-4,
        component_gate_tv_weight=0.0,
        component_gate_target_ratio=0.20,
        component_gate_density_mode="per_anchor",
        component_gate_balance_weight=0.0,
        anchor_effective_graph_weight=0.0,
        component_gate_warmup_epoch=10,
        component_gate_ramp_epoch=40,

        # Optional residual A-Gate compatibility.
        component_gate_residual=False,
        component_gate_residual_logit_init=1.0986122886681098,

        # Inter-View Fuzzy Contrastive consistency (IVFC).
        use_ivfc=False,
        ivfc_weight=6e-4,
        ivfc_temp=0.40,
        ivfc_label_temp=1.00,
        ivfc_conf_power=1.00,
        ivfc_conf_threshold=0.55,
        ivfc_view_agree=True,
        ivfc_view_agree_ratio=1.0,
        ivfc_use_consensus=True,
        ivfc_leave_one_out=True,
        ivfc_min_valid_ratio=0.03,
        ivfc_pos_topk=20,
        ivfc_pos_topk_ratio=0.10,
        ivfc_start_epoch=55,
        ivfc_ramp_epoch=20,
        ivfc_scale_cap=1.0,
        ivfc_use_recon_quality=True,
        ivfc_recon_power=0.50,
        ivfc_recon_clip=8.0,
        ivfc_view_weight_strength=0.0,
        ivfc_view_weight_temp=1.00,
        ivfc_adaptive_conf_threshold=True,
        ivfc_decay_start_epoch=85,
        ivfc_decay_end_epoch=98,
        ivfc_decay_min_ratio=0.0,
        # Student relation used by IVFC. ``coefficient`` preserves the
        # historical implementation. ``gated_strong_contribution`` makes the
        # contrastive graph explicitly depend on A-Gate and retained strong
        # coefficients without adding trainable parameters.
        ivfc_feature_mode="coefficient",
        ivfc_strong_mass_ratio=0.80,

        # G-PGA.
        use_gpga=True,
        gpga_start_epoch=40,
        gpga_gate_delay_epoch=5,
        gpga_ramp_epoch=20,
        gpga_scale_cap=1.0,
        gpga_geo_weight=1e-2,
        gpga_sep_weight=1e-3,
        gpga_sep_margin=0.30,
        gpga_smooth_l1_beta=0.05,
        gpga_eps=1e-8,

        # Gate-aware Strong-Coefficient Structural Consistency (GSCSC).
        use_gscsc=False,
        gscsc_start_epoch=55,
        gscsc_ramp_epoch=20,
        gscsc_scale_cap=1.0,
        gscsc_weight=1e-3,
        gscsc_label_weight=1.0,
        gscsc_mass_ratio=0.80,
        gscsc_topk=10,
        gscsc_smooth_l1_beta=0.05,
        gscsc_agreement_temp=0.10,
        gscsc_eps=1e-8,

        # Clean Gate-induced Strong-Coefficient Graph Consistency (GSC).
        # This is the minimal paper candidate: no pseudo labels, confidence
        # thresholds, positive mining, view weighting, or dataset routing.
        use_clean_gsc=False,
        clean_gsc_weight=1.0,
        clean_gsc_mass_ratio=0.80,
        clean_gsc_temperature=0.20,
        clean_gsc_start_epoch=50,
        clean_gsc_ramp_epoch=20,
        clean_gsc_scale_cap=1.0,
        clean_gsc_eps=1e-8,
    ):
        super().__init__()

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        self.m_list = list(m_list)
        self.k = int(k)
        self.a = int(a)
        self.v = int(v)
        self.r = int(a * k)
        self.layer = int(layer)
        self.device = (
            torch.device(device)
            if not isinstance(device, torch.device)
            else device
        )
        self.temperature = float(temperature)
        self.lamb = float(lamb)
        self.reg = float(reg)
        self.zero_unfold_bias = bool(zero_unfold_bias)
        self.use_inverse_updates = bool(use_inverse_updates)
        self.nonnegative_coefficients = bool(nonnegative_coefficients)
        self.normalize_unfold_anchors = bool(normalize_unfold_anchors)
        self.con_metric = "cosine"

        if len(self.m_list) != self.v:
            raise ValueError(
                f"len(m_list)={len(self.m_list)} must equal v={self.v}."
            )
        if self.r <= 0 or self.layer <= 0:
            raise ValueError("a*k and layer must be positive.")

        # A-Gate settings.
        self.use_component_gate = bool(use_component_gate)
        self.component_gate_temp = float(component_gate_temp)
        self.component_gate_binary_weight = float(component_gate_binary_weight)
        self.component_gate_density_weight = float(component_gate_density_weight)
        self.component_gate_recon_weight = float(component_gate_recon_weight)
        self.component_gate_tv_weight = float(component_gate_tv_weight)
        self.component_gate_target_ratio = float(component_gate_target_ratio)
        self.component_gate_density_mode = str(
            component_gate_density_mode
        ).lower()
        self.component_gate_balance_weight = float(component_gate_balance_weight)
        self.anchor_effective_graph_weight = float(anchor_effective_graph_weight)
        self.component_gate_warmup_epoch = int(component_gate_warmup_epoch)
        self.component_gate_ramp_epoch = int(component_gate_ramp_epoch)
        self.component_gate_residual = bool(component_gate_residual)
        self.component_gate_residual_logit_init = float(
            component_gate_residual_logit_init
        )
        if self.component_gate_density_mode not in {"per_anchor", "global"}:
            raise ValueError(
                "component_gate_density_mode must be per_anchor or global."
            )

        self.use_ivfc = bool(use_ivfc)
        self.ivfc_weight = float(ivfc_weight)
        self.ivfc_temp = float(ivfc_temp)
        self.ivfc_label_temp = float(ivfc_label_temp)
        self.ivfc_conf_power = float(ivfc_conf_power)
        self.ivfc_conf_threshold = float(ivfc_conf_threshold)
        self.ivfc_view_agree = bool(ivfc_view_agree)
        self.ivfc_view_agree_ratio = float(ivfc_view_agree_ratio)
        self.ivfc_use_consensus = bool(ivfc_use_consensus)
        self.ivfc_leave_one_out = bool(ivfc_leave_one_out)
        self.ivfc_min_valid_ratio = float(ivfc_min_valid_ratio)
        self.ivfc_pos_topk = int(ivfc_pos_topk)
        self.ivfc_pos_topk_ratio = float(ivfc_pos_topk_ratio)
        self.ivfc_start_epoch = int(ivfc_start_epoch)
        self.ivfc_ramp_epoch = int(ivfc_ramp_epoch)
        self.ivfc_scale_cap = float(ivfc_scale_cap)
        self.ivfc_use_recon_quality = bool(ivfc_use_recon_quality)
        self.ivfc_recon_power = float(ivfc_recon_power)
        self.ivfc_recon_clip = float(ivfc_recon_clip)
        self.ivfc_view_weight_strength = float(ivfc_view_weight_strength)
        self.ivfc_view_weight_temp = float(ivfc_view_weight_temp)
        self.ivfc_adaptive_conf_threshold = bool(
            ivfc_adaptive_conf_threshold
        )
        self.ivfc_decay_start_epoch = int(ivfc_decay_start_epoch)
        self.ivfc_decay_end_epoch = int(ivfc_decay_end_epoch)
        self.ivfc_decay_min_ratio = float(ivfc_decay_min_ratio)
        self.ivfc_feature_mode = str(ivfc_feature_mode)
        self.ivfc_strong_mass_ratio = float(ivfc_strong_mass_ratio)

        # G-PGA settings.
        self.use_gpga = bool(use_gpga)
        self.gpga_start_epoch = int(gpga_start_epoch)
        self.gpga_gate_delay_epoch = int(gpga_gate_delay_epoch)
        self.gpga_ramp_epoch = int(gpga_ramp_epoch)
        self.gpga_scale_cap = float(gpga_scale_cap)
        self.gpga_geo_weight = float(gpga_geo_weight)
        self.gpga_sep_weight = float(gpga_sep_weight)
        self.gpga_sep_margin = float(gpga_sep_margin)
        self.gpga_smooth_l1_beta = float(gpga_smooth_l1_beta)
        self.gpga_eps = float(gpga_eps)

        # GSCSC settings.  The hard support is used only as a selector; the
        # retained coefficient values and the gated anchors remain
        # differentiable.
        self.use_gscsc = bool(use_gscsc)
        self.gscsc_start_epoch = int(gscsc_start_epoch)
        self.gscsc_ramp_epoch = int(gscsc_ramp_epoch)
        self.gscsc_scale_cap = float(gscsc_scale_cap)
        self.gscsc_weight = float(gscsc_weight)
        self.gscsc_label_weight = float(gscsc_label_weight)
        self.gscsc_mass_ratio = float(gscsc_mass_ratio)
        self.gscsc_topk = int(gscsc_topk)
        self.gscsc_smooth_l1_beta = float(gscsc_smooth_l1_beta)
        self.gscsc_agreement_temp = float(gscsc_agreement_temp)
        self.gscsc_eps = float(gscsc_eps)

        self.use_clean_gsc = bool(use_clean_gsc)
        self.clean_gsc_weight = float(clean_gsc_weight)
        self.clean_gsc_mass_ratio = float(clean_gsc_mass_ratio)
        self.clean_gsc_temperature = float(clean_gsc_temperature)
        self.clean_gsc_start_epoch = int(clean_gsc_start_epoch)
        self.clean_gsc_ramp_epoch = int(clean_gsc_ramp_epoch)
        self.clean_gsc_scale_cap = float(clean_gsc_scale_cap)
        self.clean_gsc_eps = float(clean_gsc_eps)

        if self.gpga_geo_weight < 0.0 or self.gpga_sep_weight < 0.0:
            raise ValueError("G-PGA weights must be non-negative.")
        if self.ivfc_weight < 0.0 or self.ivfc_scale_cap < 0.0:
            raise ValueError("IVFC weight and scale cap must be non-negative.")
        if self.ivfc_temp <= 0.0 or self.ivfc_label_temp <= 0.0:
            raise ValueError("IVFC temperatures must be positive.")
        if not 0.0 <= self.ivfc_conf_threshold <= 1.0:
            raise ValueError("ivfc_conf_threshold must lie in [0, 1].")
        if not 0.0 <= self.ivfc_view_agree_ratio <= 1.0:
            raise ValueError("ivfc_view_agree_ratio must lie in [0, 1].")
        if not 0.0 <= self.ivfc_min_valid_ratio <= 1.0:
            raise ValueError("ivfc_min_valid_ratio must lie in [0, 1].")
        if not 0.0 <= self.ivfc_decay_min_ratio <= 1.0:
            raise ValueError("ivfc_decay_min_ratio must lie in [0, 1].")
        if self.ivfc_view_weight_temp <= 0.0:
            raise ValueError("ivfc_view_weight_temp must be positive.")
        if self.ivfc_feature_mode not in {
            "coefficient", "gated_contribution", "gated_strong_contribution"
        }:
            raise ValueError(
                "ivfc_feature_mode must be coefficient, gated_contribution, "
                "or gated_strong_contribution."
            )
        if not 0.0 < self.ivfc_strong_mass_ratio <= 1.0:
            raise ValueError("ivfc_strong_mass_ratio must lie in (0, 1].")
        if not -1.0 < self.gpga_sep_margin < 1.0:
            raise ValueError("gpga_sep_margin must lie in (-1, 1).")
        if self.gpga_smooth_l1_beta <= 0.0:
            raise ValueError("gpga_smooth_l1_beta must be positive.")
        if self.gpga_scale_cap < 0.0:
            raise ValueError("gpga_scale_cap must be non-negative.")
        if (
            self.gscsc_weight < 0.0
            or self.gscsc_label_weight < 0.0
            or self.gscsc_scale_cap < 0.0
        ):
            raise ValueError("GSCSC weight and scale cap must be non-negative.")
        if not 0.0 < self.gscsc_mass_ratio <= 1.0:
            raise ValueError("gscsc_mass_ratio must lie in (0, 1].")
        if self.gscsc_topk <= 0:
            raise ValueError("gscsc_topk must be positive.")
        if self.gscsc_smooth_l1_beta <= 0.0:
            raise ValueError("gscsc_smooth_l1_beta must be positive.")
        if self.gscsc_agreement_temp <= 0.0:
            raise ValueError("gscsc_agreement_temp must be positive.")
        if self.clean_gsc_weight < 0.0 or self.clean_gsc_scale_cap < 0.0:
            raise ValueError("Clean GSC weight and scale cap must be non-negative.")
        if not 0.0 < self.clean_gsc_mass_ratio <= 1.0:
            raise ValueError("clean_gsc_mass_ratio must lie in (0, 1].")
        if self.clean_gsc_temperature <= 0.0:
            raise ValueError("clean_gsc_temperature must be positive.")

        self.anchor_list = nn.ParameterList()
        self.fc_Z = nn.ModuleList()
        self.component_gate_logit_list = nn.ParameterList()
        self.component_gate_residual_logit_list = nn.ParameterList()

        use_precomputed_anchor = (
            anchor_init is not None
            and isinstance(anchor_init, list)
            and len(anchor_init) == self.v
        )
        if info:
            print(
                "Init by pre-computed anchors"
                if use_precomputed_anchor
                else "Random init anchors"
            )

        for vi in range(self.v):
            expected_shape = (self.m_list[vi], self.r)
            if use_precomputed_anchor:
                if tuple(anchor_init[vi].shape) != expected_shape:
                    raise ValueError(
                        f"Wrong anchor size for view {vi}: "
                        f"{anchor_init[vi].shape}, expected {expected_shape}."
                    )
                anchor_tensor = torch.as_tensor(
                    anchor_init[vi],
                    dtype=torch.float32,
                    device=self.device,
                )
            else:
                anchor_tensor = torch.randn(
                    *expected_shape,
                    dtype=torch.float32,
                    device=self.device,
                )
            self.anchor_list.append(nn.Parameter(anchor_tensor))

            view_layers = nn.ModuleList()
            for _ in range(self.layer):
                linear = nn.Linear(
                    self.r,
                    self.r,
                    bias=True,
                    dtype=torch.float32,
                    device=self.device,
                )
                with torch.no_grad():
                    linear.weight.copy_(
                        torch.eye(
                            self.r,
                            dtype=torch.float32,
                            device=self.device,
                        )
                    )
                    if self.zero_unfold_bias:
                        linear.bias.zero_()
                view_layers.append(linear)
            self.fc_Z.append(view_layers)

            gate_init = torch.full(
                expected_shape,
                float(component_gate_logit_init),
                dtype=torch.float32,
                device=self.device,
            )
            self.component_gate_logit_list.append(
                nn.Parameter(
                    gate_init,
                    requires_grad=self.use_component_gate,
                )
            )

            residual_logit = nn.Parameter(
                torch.tensor(
                    self.component_gate_residual_logit_init,
                    dtype=torch.float32,
                    device=self.device,
                ),
                requires_grad=(
                    self.use_component_gate and self.component_gate_residual
                ),
            )
            self.component_gate_residual_logit_list.append(residual_logit)

        self.label_fc = nn.Sequential(
            nn.Linear(
                self.r,
                self.k,
                device=self.device,
                dtype=torch.float32,
            ),
            nn.ELU(),
            nn.Softmax(dim=1),
        )

    # ----------------------------- schedules -----------------------------
    @staticmethod
    def _linear_scale(epoch: int, start_epoch: int, ramp_epoch: int) -> float:
        if epoch < start_epoch:
            return 0.0
        if ramp_epoch <= 0:
            return 1.0
        progress = (epoch - start_epoch) / float(ramp_epoch)
        return max(0.0, min(1.0, progress))

    def _get_component_gate_scale(self, epoch: int) -> float:
        if not self.use_component_gate:
            return 0.0
        return self._linear_scale(
            epoch,
            self.component_gate_warmup_epoch,
            self.component_gate_ramp_epoch,
        )

    def _get_ivfc_scale(self, epoch: int) -> float:
        if not self.use_ivfc:
            return 0.0
        scale = self.ivfc_scale_cap * self._linear_scale(
            epoch, self.ivfc_start_epoch, self.ivfc_ramp_epoch
        )
        if (
            self.ivfc_decay_start_epoch > 0
            and self.ivfc_decay_end_epoch > self.ivfc_decay_start_epoch
            and epoch >= self.ivfc_decay_start_epoch
        ):
            progress = min(
                1.0,
                (epoch - self.ivfc_decay_start_epoch)
                / float(
                    self.ivfc_decay_end_epoch
                    - self.ivfc_decay_start_epoch
                ),
            )
            decay = 1.0 - progress * (1.0 - self.ivfc_decay_min_ratio)
            scale *= decay
        return float(scale)

    def _get_gpga_scale(self, epoch: int) -> float:
        if not self.use_gpga:
            return 0.0
        start_epoch = self.gpga_start_epoch
        if self.use_component_gate:
            gate_stable_epoch = (
                self.component_gate_warmup_epoch
                + self.component_gate_ramp_epoch
                + self.gpga_gate_delay_epoch
            )
            start_epoch = max(start_epoch, gate_stable_epoch)
        return self.gpga_scale_cap * self._linear_scale(
            epoch,
            start_epoch,
            self.gpga_ramp_epoch,
        )

    def _get_gscsc_scale(self, epoch: int) -> float:
        if not self.use_gscsc:
            return 0.0
        start_epoch = self.gscsc_start_epoch
        if self.use_component_gate:
            start_epoch = max(
                start_epoch,
                self.component_gate_warmup_epoch + self.component_gate_ramp_epoch,
            )
        return self.gscsc_scale_cap * self._linear_scale(
            epoch, start_epoch, self.gscsc_ramp_epoch
        )

    def _get_clean_gsc_scale(self, epoch: int) -> float:
        if not self.use_clean_gsc:
            return 0.0
        start_epoch = self.clean_gsc_start_epoch
        if self.use_component_gate:
            start_epoch = max(
                start_epoch,
                self.component_gate_warmup_epoch + self.component_gate_ramp_epoch,
            )
        return self.clean_gsc_scale_cap * self._linear_scale(
            epoch, start_epoch, self.clean_gsc_ramp_epoch
        )

    # ----------------------------- A-Gate -----------------------------
    def _get_component_gate(self, vi: int, scale: float) -> torch.Tensor:
        if not self.use_component_gate:
            return torch.ones_like(self.component_gate_logit_list[vi])
        raw_gate = torch.sigmoid(
            self.component_gate_logit_list[vi] / self.component_gate_temp
        )
        return (1.0 - scale) * torch.ones_like(raw_gate) + scale * raw_gate

    def _get_component_gate_residual_rho(self, vi: int) -> torch.Tensor:
        if not (self.use_component_gate and self.component_gate_residual):
            return torch.ones((), device=self.device, dtype=torch.float32)
        return torch.sigmoid(self.component_gate_residual_logit_list[vi])

    def _get_effective_component_gate(
        self,
        vi: int,
        component_gate: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        rho = self._get_component_gate_residual_rho(vi).to(
            dtype=component_gate.dtype
        )
        if not self.component_gate_residual:
            return component_gate, rho
        effective_gate = 1.0 + rho * (component_gate - 1.0)
        return effective_gate, rho

    @staticmethod
    def _component_gate_binary_loss(gate: torch.Tensor) -> torch.Tensor:
        return torch.mean(gate * (1.0 - gate))

    def _component_gate_density_loss(self, gate: torch.Tensor) -> torch.Tensor:
        if self.component_gate_density_mode == "global":
            return (gate.mean() - self.component_gate_target_ratio) ** 2
        return torch.mean(
            (gate.mean(dim=0) - self.component_gate_target_ratio) ** 2
        )

    @staticmethod
    def _component_gate_balance_loss(gate: torch.Tensor) -> torch.Tensor:
        col_usage = gate.mean(dim=0)
        mean_usage = col_usage.mean().detach().clamp_min(1e-12)
        return torch.mean((col_usage / mean_usage - 1.0) ** 2)

    def _component_gate_tv_loss(self, gate: torch.Tensor) -> torch.Tensor:
        r = gate.size(1)
        side = int(math.sqrt(r))
        if side * side == r:
            gate_2d = gate.view(-1, side, side)
            vertical = torch.abs(
                gate_2d[:, 1:, :] - gate_2d[:, :-1, :]
            ).mean()
            horizontal = torch.abs(
                gate_2d[:, :, 1:] - gate_2d[:, :, :-1]
            ).mean()
            return vertical + horizontal
        if r <= 1:
            return torch.zeros((), device=gate.device, dtype=gate.dtype)
        return torch.abs(gate[:, 1:] - gate[:, :-1]).mean()

    def _anchor_effective_graph_loss(
        self,
        anchor_eff: torch.Tensor,
    ) -> torch.Tensor:
        if self.r <= 1:
            return torch.zeros(
                (), device=anchor_eff.device, dtype=anchor_eff.dtype
            )
        anchor_norm = F.normalize(anchor_eff, p=2, dim=0)
        sim_sq = (anchor_norm.T @ anchor_norm).pow(2)
        group_id = (
            torch.arange(self.r, device=anchor_eff.device)
            // max(self.a, 1)
        )
        off_group = group_id[:, None] != group_id[None, :]
        if off_group.sum() == 0:
            off_group = ~torch.eye(
                self.r,
                device=anchor_eff.device,
                dtype=torch.bool,
            )
        return sim_sq[off_group].mean()

    # ----------------------------- utilities -----------------------------
    def _ensure_sample_first(
        self,
        x: torch.Tensor,
        vi: int,
    ) -> torch.Tensor:
        if x.dim() != 2:
            raise ValueError(f"View {vi} must be 2-D, got {tuple(x.shape)}.")
        feature_dim = self.m_list[vi]
        if x.shape[1] == feature_dim:
            return x
        if x.shape[0] == feature_dim:
            return x.T.contiguous()
        raise ValueError(
            f"View {vi} shape {tuple(x.shape)} is incompatible with "
            f"feature dimension {feature_dim}."
        )

    # ----------------------------- IVFC -----------------------------
    def _ivfc_alignment(
        self,
        effective_anchors: List[torch.Tensor],
        coefficients: List[torch.Tensor],
        predictions: List[torch.Tensor],
        reconstruction_losses: List[torch.Tensor],
        scale: float,
    ):
        """Simplified leave-one-view-out pseudo-label contrast on coefficients.

        The simplified IVFC keeps only the paper-facing core: other views build
        a detached teacher, reliable same-teacher-label samples form positives,
        and the current view's Z features are optimized by a SupCon loss.
        """
        zero = torch.zeros((), device=self.device)
        uniform_weights = torch.full(
            (self.v,), 1.0 / max(self.v, 1), device=self.device
        )
        disabled = (
            not self.use_ivfc
            or self.v <= 1
            or scale <= 0.0
            or self.ivfc_weight <= 0.0
        )
        if disabled:
            return {
                "loss": zero,
                "term": zero,
                "valid_ratio": zero,
                "valid_row_ratio": zero,
                "positive_count": zero,
                "teacher_agreement": zero,
                "active_views": zero,
                "view_weights": uniform_weights,
            }

        losses: List[torch.Tensor] = []
        valid_ratios: List[torch.Tensor] = []
        valid_row_ratios: List[torch.Tensor] = []
        positive_counts: List[torch.Tensor] = []
        agreements: List[torch.Tensor] = []

        for target in range(self.v):
            if self.ivfc_leave_one_out:
                source_ids = [vi for vi in range(self.v) if vi != target]
            else:
                source_ids = list(range(self.v))
            source_q = torch.stack(
                [predictions[vi].detach() for vi in source_ids], dim=0
            )
            if self.ivfc_use_consensus:
                teacher = source_q.mean(dim=0)
            else:
                teacher = source_q[0]
            teacher = teacher.clamp_min(1e-12)
            teacher = teacher.pow(1.0 / self.ivfc_label_temp)
            teacher = teacher / teacher.sum(dim=1, keepdim=True).clamp_min(
                1e-12
            )
            confidence, teacher_label = teacher.max(dim=1)

            source_label = source_q.argmax(dim=2)
            agreement = (source_label == teacher_label[None, :]).float().mean(
                dim=0
            )
            threshold = self.ivfc_conf_threshold
            if self.ivfc_adaptive_conf_threshold and self.ivfc_min_valid_ratio > 0:
                retain = max(
                    1,
                    int(math.ceil(confidence.numel() * self.ivfc_min_valid_ratio)),
                )
                adaptive = torch.topk(confidence, k=retain).values.min().item()
                threshold = min(threshold, float(adaptive))
            valid = confidence >= threshold
            if self.ivfc_view_agree:
                valid = valid & (agreement >= self.ivfc_view_agree_ratio)
            valid_ratio = valid.float().mean()
            valid_ratios.append(valid_ratio.detach())
            agreements.append(agreement.mean().detach())

            coefficient = coefficients[target]
            feature = coefficient.T
            feature = F.normalize(feature, p=2, dim=1, eps=1e-12)
            logits = (feature @ feature.T) / self.ivfc_temp
            batch_size = int(logits.shape[0])
            eye = torch.eye(batch_size, device=self.device, dtype=torch.bool)

            candidate = (
                teacher_label[:, None] == teacher_label[None, :]
            ) & valid[:, None] & valid[None, :] & (~eye)
            label_similarity = teacher @ teacher.T
            requested_topk = max(
                self.ivfc_pos_topk,
                int(math.ceil(batch_size * self.ivfc_pos_topk_ratio)),
            )
            if requested_topk > 0:
                topk = min(requested_topk, max(batch_size - 1, 1))
                score = label_similarity.masked_fill(~candidate, float("-inf"))
                indices = torch.topk(score, k=topk, dim=1).indices
                selected = torch.zeros_like(candidate)
                selected.scatter_(1, indices, True)
                candidate = candidate & selected

            valid_row = candidate.any(dim=1)
            valid_row_ratios.append(valid_row.float().mean().detach())
            positive_counts.append(candidate.float().sum().detach())
            if not valid_row.any():
                continue

            denominator_logits = logits.masked_fill(eye, float("-inf"))
            log_probability = denominator_logits - torch.logsumexp(
                denominator_logits, dim=1, keepdim=True
            )
            log_probability = log_probability.masked_fill(eye, 0.0)
            confidence_weight = confidence.clamp_min(1e-12).pow(
                self.ivfc_conf_power
            )
            pair_weight = (
                confidence_weight[:, None] * confidence_weight[None, :]
            ).detach()
            positive_weight = pair_weight * candidate.to(pair_weight.dtype)
            row_denominator = positive_weight.sum(dim=1).clamp_min(1e-12)
            row_loss = -(positive_weight * log_probability).sum(
                dim=1
            ) / row_denominator
            losses.append(row_loss[valid_row].mean())

        if not losses:
            return {
                "loss": zero,
                "term": zero,
                "valid_ratio": torch.stack(valid_ratios).mean(),
                "valid_row_ratio": torch.stack(valid_row_ratios).mean(),
                "positive_count": torch.stack(positive_counts).mean(),
                "teacher_agreement": torch.stack(agreements).mean(),
                "active_views": zero,
                "view_weights": uniform_weights,
            }
        ivfc_loss = torch.stack(losses).mean()
        return {
            "loss": ivfc_loss,
            "term": float(scale) * self.ivfc_weight * ivfc_loss,
            "valid_ratio": torch.stack(valid_ratios).mean(),
            "valid_row_ratio": torch.stack(valid_row_ratios).mean(),
            "positive_count": torch.stack(positive_counts).mean(),
            "teacher_agreement": torch.stack(agreements).mean(),
            "active_views": torch.tensor(
                float(len(losses)), device=self.device
            ),
            "view_weights": uniform_weights,
        }

    # ---------------------- clean Gate strong graph ----------------------
    def _clean_gsc_alignment(
        self,
        effective_gates: List[torch.Tensor],
        coefficients: List[torch.Tensor],
        scale: float,
    ):
        """Align Gate-conditioned strong-coefficient sample graphs.

        Each view produces one row-stochastic sample-neighbour distribution.
        A view is trained against the detached leave-one-view-out mean graph.
        No pseudo labels, confidence selection, top-k mining, or extra network
        parameters are used.
        """
        zero = torch.zeros((), device=self.device)
        if (
            not self.use_clean_gsc
            or self.v <= 1
            or scale <= 0.0
            or self.clean_gsc_weight <= 0.0
        ):
            return {"loss": zero, "term": zero, "agreement": zero,
                    "support_ratio": zero}

        graphs: List[torch.Tensor] = []
        support_ratios: List[torch.Tensor] = []
        for gate, coefficient in zip(effective_gates, coefficients):
            # Anchor reliability is learned by A-Gate; multiplying it into Z
            # makes the second contribution explicitly depend on the first.
            reliability = gate.mean(dim=0).clamp_min(self.clean_gsc_eps)
            conditioned = coefficient.clamp_min(0.0) * reliability[:, None]
            probability = conditioned / conditioned.sum(
                dim=0, keepdim=True
            ).clamp_min(self.clean_gsc_eps)
            values, indices = torch.sort(probability, dim=0, descending=True)
            keep = (
                torch.cumsum(values, dim=0) - values
            ) < self.clean_gsc_mass_ratio
            support = torch.zeros_like(probability).scatter(
                0, indices, keep.to(probability.dtype)
            ).detach()
            strong = probability * support
            strong = strong / strong.sum(
                dim=0, keepdim=True
            ).clamp_min(self.clean_gsc_eps)
            feature = F.normalize(strong.T, p=2, dim=1, eps=self.clean_gsc_eps)
            similarity = feature @ feature.T
            eye = torch.eye(
                similarity.size(0), device=similarity.device, dtype=torch.bool
            )
            logits = similarity / self.clean_gsc_temperature
            logits = logits.masked_fill(eye, -1e4)
            graphs.append(torch.softmax(logits, dim=1))
            support_ratios.append(support.mean().detach())

        losses: List[torch.Tensor] = []
        agreements: List[torch.Tensor] = []
        for target in range(self.v):
            teacher = torch.stack(
                [graphs[source].detach() for source in range(self.v)
                 if source != target], dim=0
            ).mean(dim=0)
            teacher = teacher / teacher.sum(
                dim=1, keepdim=True
            ).clamp_min(self.clean_gsc_eps)
            student = graphs[target].clamp_min(self.clean_gsc_eps)
            losses.append(F.kl_div(
                student.log(), teacher, reduction="batchmean"
            ))
            agreements.append(
                F.cosine_similarity(student.detach(), teacher, dim=1).mean()
            )

        loss = torch.stack(losses).mean()
        return {
            "loss": loss,
            "term": float(scale) * self.clean_gsc_weight * loss,
            "agreement": torch.stack(agreements).mean(),
            "support_ratio": torch.stack(support_ratios).mean(),
        }

    # ----------------------------- G-PGA -----------------------------
    def _gpga_prototype_geometry(
        self,
        effective_anchor: torch.Tensor,
        coefficient: torch.Tensor,
        prediction: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build a k x k cosine geometry from gated reconstruction prototypes.

        prediction is detached so G-PGA cannot change cluster memberships just
        to reduce the auxiliary loss.  Gradients flow through the gated
        reconstruction representation into the unfolded anchor/coefficient
        path.
        """
        representation = (effective_anchor @ coefficient).T
        representation = F.normalize(
            representation, p=2, dim=1, eps=self.gpga_eps
        )

        assignment = prediction.detach().clamp_min(self.gpga_eps)
        cluster_sum = assignment.sum(dim=0).clamp_min(self.gpga_eps)
        prototype = (assignment.T @ representation) / cluster_sum[:, None]
        prototype = F.normalize(
            prototype, p=2, dim=1, eps=self.gpga_eps
        )
        geometry = (prototype @ prototype.T).clamp(-1.0, 1.0)
        mass = (cluster_sum / cluster_sum.sum().clamp_min(self.gpga_eps)).detach()
        return geometry, mass

    def _gpga_geometry_alignment(
        self,
        effective_anchors: List[torch.Tensor],
        coefficients: List[torch.Tensor],
        predictions: List[torch.Tensor],
        scale: float,
    ):
        zero = torch.zeros((), device=self.device)
        disabled = (
            not self.use_gpga
            or self.v <= 1
            or scale <= 0.0
            or (self.gpga_geo_weight <= 0.0 and self.gpga_sep_weight <= 0.0)
        )
        if disabled:
            return {
                "geo_loss": zero,
                "sep_loss": zero,
                "raw_loss": zero,
                "term": zero,
                "geo_distance": zero,
                "offdiag_mean": zero,
                "offdiag_abs": zero,
                "mass_min": zero,
                "mass_max": zero,
                "active_ratio": zero,
            }

        geometries: List[torch.Tensor] = []
        masses: List[torch.Tensor] = []
        for vi in range(self.v):
            geometry, mass = self._gpga_prototype_geometry(
                effective_anchors[vi], coefficients[vi], predictions[vi]
            )
            geometries.append(geometry)
            masses.append(mass)

        offdiag = ~torch.eye(
            self.k, device=self.device, dtype=torch.bool
        )
        geo_losses: List[torch.Tensor] = []
        sep_losses: List[torch.Tensor] = []
        geo_distances: List[torch.Tensor] = []
        offdiag_means: List[torch.Tensor] = []
        offdiag_abs_values: List[torch.Tensor] = []

        for target_view in range(self.v):
            source_geometries = torch.stack(
                [
                    geometries[source_view].detach()
                    for source_view in range(self.v)
                    if source_view != target_view
                ],
                dim=0,
            )
            source_masses = torch.stack(
                [
                    masses[source_view]
                    for source_view in range(self.v)
                    if source_view != target_view
                ],
                dim=0,
            )
            teacher = source_geometries.mean(dim=0)
            teacher_mass = source_masses.mean(dim=0).detach()
            pair_weight = torch.sqrt(
                teacher_mass[:, None] * teacher_mass[None, :]
            )
            pair_weight = pair_weight * offdiag.to(pair_weight.dtype)
            denominator = pair_weight.sum().clamp_min(self.gpga_eps)

            student = geometries[target_view]
            pair_error = F.smooth_l1_loss(
                student,
                teacher,
                reduction="none",
                beta=self.gpga_smooth_l1_beta,
            )
            geo_losses.append((pair_weight * pair_error).sum() / denominator)
            geo_distances.append(
                (pair_weight * torch.abs(student.detach() - teacher)).sum()
                / denominator
            )

            target_mass = masses[target_view]
            target_pair_weight = torch.sqrt(
                target_mass[:, None] * target_mass[None, :]
            )
            target_pair_weight = (
                target_pair_weight * offdiag.to(target_pair_weight.dtype)
            )
            target_denominator = target_pair_weight.sum().clamp_min(
                self.gpga_eps
            )
            separation = torch.relu(student - self.gpga_sep_margin).pow(2)
            sep_losses.append(
                (target_pair_weight * separation).sum() / target_denominator
            )
            offdiag_means.append(
                (target_pair_weight * student.detach()).sum()
                / target_denominator
            )
            offdiag_abs_values.append(
                (target_pair_weight * student.detach().abs()).sum()
                / target_denominator
            )

        geo_total = torch.stack(geo_losses).mean()
        sep_total = torch.stack(sep_losses).mean()
        raw_total = (
            self.gpga_geo_weight * geo_total
            + self.gpga_sep_weight * sep_total
        ).clamp_min(0.0)
        term = float(scale) * raw_total

        mass_stack = torch.stack(masses, dim=0)
        active_threshold = 0.5 / max(self.k, 1)
        return {
            "geo_loss": geo_total,
            "sep_loss": sep_total,
            "raw_loss": raw_total,
            "term": term,
            "geo_distance": torch.stack(geo_distances).mean().detach(),
            "offdiag_mean": torch.stack(offdiag_means).mean().detach(),
            "offdiag_abs": torch.stack(offdiag_abs_values).mean().detach(),
            "mass_min": mass_stack.min().detach(),
            "mass_max": mass_stack.max().detach(),
            "active_ratio": (mass_stack > active_threshold).float().mean().detach(),
        }

    # ----------------------------- GSCSC -----------------------------
    def _gscsc_view_graph(
        self,
        effective_anchor: torch.Tensor,
        coefficient: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build a sample graph from the cumulative-mass strong coefficients.

        Anchor coordinates are not compared across views.  Instead, the
        selected coefficients are projected through each view's gated anchors,
        and only the resulting within-view sample geometry is compared.
        """
        probability = coefficient.clamp_min(0.0)
        probability = probability / probability.sum(
            dim=0, keepdim=True
        ).clamp_min(self.gscsc_eps)

        sorted_value, sorted_index = torch.sort(
            probability, dim=0, descending=True
        )
        cumulative = torch.cumsum(sorted_value, dim=0)
        # Keep the coefficient that crosses eta as well as all coefficients
        # before it.  The selector is intentionally non-differentiable.
        keep_sorted = (cumulative - sorted_value) < self.gscsc_mass_ratio
        support = torch.zeros_like(probability).scatter(
            0, sorted_index, keep_sorted.to(probability.dtype)
        )
        strong_probability = probability * support.detach()
        strong_probability = strong_probability / strong_probability.sum(
            dim=0, keepdim=True
        ).clamp_min(self.gscsc_eps)

        contribution = (effective_anchor @ strong_probability).T
        contribution = F.normalize(
            contribution, p=2, dim=1, eps=self.gscsc_eps
        )
        graph = (contribution @ contribution.T).clamp(-1.0, 1.0)

        log_r = max(math.log(max(self.r, 2)), self.gscsc_eps)
        entropy = -(
            probability
            * torch.log(probability.clamp_min(self.gscsc_eps))
        ).sum(dim=0) / log_r
        confidence = (1.0 - entropy).clamp(0.05, 1.0).detach()
        return graph, confidence, entropy.detach(), support.mean().detach()

    def _gscsc_alignment(
        self,
        effective_anchors: List[torch.Tensor],
        coefficients: List[torch.Tensor],
        predictions: List[torch.Tensor],
        scale: float,
    ):
        zero = torch.zeros((), device=self.device)
        disabled = (
            not self.use_gscsc
            or self.v <= 1
            or scale <= 0.0
            or self.gscsc_weight <= 0.0
        )
        if disabled:
            return {
                "loss": zero,
                "label_loss": zero,
                "term": zero,
                "distance": zero,
                "edge_ratio": zero,
                "support_ratio": zero,
                "coefficient_entropy": zero,
                "agreement": zero,
            }

        graphs: List[torch.Tensor] = []
        confidences: List[torch.Tensor] = []
        entropies: List[torch.Tensor] = []
        support_ratios: List[torch.Tensor] = []
        for vi in range(self.v):
            graph, confidence, entropy, support_ratio = self._gscsc_view_graph(
                effective_anchors[vi], coefficients[vi]
            )
            graphs.append(graph)
            confidences.append(confidence)
            entropies.append(entropy.mean())
            support_ratios.append(support_ratio)

        batch_size = int(graphs[0].shape[0])
        if batch_size <= 1:
            return {
                "loss": zero,
                "label_loss": zero,
                "term": zero,
                "distance": zero,
                "edge_ratio": zero,
                "support_ratio": torch.stack(support_ratios).mean(),
                "coefficient_entropy": torch.stack(entropies).mean(),
                "agreement": zero,
            }

        losses: List[torch.Tensor] = []
        label_losses: List[torch.Tensor] = []
        distances: List[torch.Tensor] = []
        edge_ratios: List[torch.Tensor] = []
        agreements: List[torch.Tensor] = []
        topk = min(self.gscsc_topk, batch_size - 1)
        eye = torch.eye(batch_size, device=self.device, dtype=torch.bool)

        for target_view in range(self.v):
            source_graphs = torch.stack(
                [
                    graphs[source_view].detach()
                    for source_view in range(self.v)
                    if source_view != target_view
                ],
                dim=0,
            )
            teacher = source_graphs.mean(dim=0)
            source_confidence = torch.stack(
                [
                    confidences[source_view]
                    for source_view in range(self.v)
                    if source_view != target_view
                ],
                dim=0,
            ).mean(dim=0)

            # Relations on which the source views disagree are not suitable
            # consistency targets.  With two views there is one teacher and
            # this factor is exactly one.
            source_variance = source_graphs.var(dim=0, unbiased=False)
            agreement = torch.exp(
                -source_variance / self.gscsc_agreement_temp
            ).detach()

            neighbor_score = teacher.masked_fill(eye, float("-inf"))
            neighbor_index = torch.topk(
                neighbor_score, k=topk, dim=1, largest=True
            ).indices
            edge_mask = torch.zeros_like(teacher, dtype=torch.bool)
            edge_mask.scatter_(1, neighbor_index, True)
            edge_mask = (edge_mask | edge_mask.T) & (~eye)

            reliability = torch.sqrt(
                confidences[target_view][:, None]
                * source_confidence[None, :]
            )
            weight = (
                reliability * agreement * edge_mask.to(teacher.dtype)
            ).detach()
            denominator = weight.sum().clamp_min(self.gscsc_eps)

            error = F.smooth_l1_loss(
                graphs[target_view],
                teacher,
                reduction="none",
                beta=self.gscsc_smooth_l1_beta,
            )
            losses.append((weight * error).sum() / denominator)

            # Transfer the reliable coefficient topology to the actual
            # clustering output.  This is the missing link between A-Gate/Z
            # and Q: neighbouring samples under the cross-view strong-
            # coefficient teacher should have compatible soft assignments.
            q_target = predictions[target_view]
            q_distance = (
                q_target[:, None, :] - q_target[None, :, :]
            ).pow(2).sum(dim=2)
            positive_strength = ((teacher + 1.0) * 0.5).clamp(0.0, 1.0)
            label_weight = (weight * positive_strength).detach()
            label_denominator = label_weight.sum().clamp_min(self.gscsc_eps)
            label_losses.append(
                (label_weight * q_distance).sum() / label_denominator
            )
            distances.append(
                (weight * (graphs[target_view] - teacher).abs()).sum()
                / denominator
            )
            edge_ratios.append(edge_mask.to(teacher.dtype).mean())
            agreements.append(
                agreement[edge_mask].mean()
                if edge_mask.any()
                else zero
            )

        structure_loss = torch.stack(losses).mean()
        label_loss = torch.stack(label_losses).mean()
        loss = structure_loss + self.gscsc_label_weight * label_loss
        return {
            "loss": loss,
            "label_loss": label_loss,
            "term": scale * self.gscsc_weight * loss,
            "distance": torch.stack(distances).mean().detach(),
            "edge_ratio": torch.stack(edge_ratios).mean().detach(),
            "support_ratio": torch.stack(support_ratios).mean(),
            "coefficient_entropy": torch.stack(entropies).mean(),
            "agreement": torch.stack(agreements).mean().detach(),
        }

    # ----------------------------- forward -----------------------------
    def forward(
        self,
        batch,
        test: bool = False,
        epoch: int = 0,
        index: Optional[torch.Tensor] = None,
    ):
        del index

        batch = [
            self._ensure_sample_first(batch[vi], vi).to(self.device)
            for vi in range(self.v)
        ]

        A = [self.anchor_list[vi] for vi in range(self.v)]
        Z: List[torch.Tensor] = [None] * self.v  # type: ignore[assignment]
        A_eff_list: List[torch.Tensor] = [None] * self.v  # type: ignore[assignment]
        component_gate_list: List[torch.Tensor] = [None] * self.v  # type: ignore[assignment]
        component_gate_effective_list: List[torch.Tensor] = [None] * self.v  # type: ignore[assignment]
        component_gate_residual_rho_list: List[torch.Tensor] = [None] * self.v  # type: ignore[assignment]

        identity = torch.eye(self.r, device=self.device)
        component_gate_scale = self._get_component_gate_scale(epoch)
        ivfc_scale = self._get_ivfc_scale(epoch)
        gpga_scale = self._get_gpga_scale(epoch)
        gscsc_scale = self._get_gscsc_scale(epoch)
        clean_gsc_scale = self._get_clean_gsc_scale(epoch)

        for layer_idx in range(self.layer):
            for vi in range(self.v):
                component_gate = self._get_component_gate(
                    vi, component_gate_scale
                )
                effective_gate, residual_rho = (
                    self._get_effective_component_gate(vi, component_gate)
                )

                A_eff = _col_normalize(A[vi] * effective_gate)
                component_gate_list[vi] = component_gate
                component_gate_effective_list[vi] = effective_gate
                component_gate_residual_rho_list[vi] = residual_rho
                A_eff_list[vi] = A_eff

                gram_z = A_eff.T @ A_eff + self.lamb * identity
                rhs_z = A_eff.T @ batch[vi].T
                Z_ls = (
                    torch.linalg.inv(gram_z) @ rhs_z
                    if self.use_inverse_updates
                    else torch.linalg.solve(gram_z, rhs_z)
                )
                Z_unconstrained = self.fc_Z[vi][layer_idx](Z_ls.T).T
                Z[vi] = (
                    torch.relu(Z_unconstrained)
                    if self.nonnegative_coefficients
                    else Z_unconstrained
                )

                gram_a = Z[vi] @ Z[vi].T + self.lamb * identity
                rhs_a = batch[vi].T @ Z[vi].T
                A_new = (
                    rhs_a @ torch.linalg.inv(gram_a)
                    if self.use_inverse_updates
                    else torch.linalg.solve(gram_a.T, rhs_a.T).T
                )
                A[vi] = (
                    _col_normalize(A_new)
                    if self.normalize_unfold_anchors
                    else A_new
                )

        Q_list = [self.label_fc(Z[vi].T) for vi in range(self.v)]
        Q_mean = _mean_stack(Q_list)
        predicted_label = torch.argmax(Q_mean, dim=1)

        label_matrices = [q.T for q in Q_list]
        Z_normalized = [_col_l1_normalize_safe(z) for z in Z]
        coef = torch.stack(Z_normalized, dim=0).mean(dim=0)

        # Reconstruction diagnostics are only consumed by training losses.
        # Skipping the full feature-by-sample products during test avoids a
        # large temporary allocation on high-dimensional datasets such as CCV.
        if test:
            uniform_recon_losses = [
                torch.zeros((), device=self.device) for _ in range(self.v)
            ]
            uniform_recon_loss = torch.zeros((), device=self.device)
        else:
            uniform_recon_losses = [
                F.mse_loss(A_eff_list[vi] @ Z[vi], batch[vi].T)
                for vi in range(self.v)
            ]
            uniform_recon_loss = torch.stack(uniform_recon_losses).sum()

        ivfc_stats = self._ivfc_alignment(
            effective_anchors=A_eff_list,
            coefficients=Z,
            predictions=Q_list,
            reconstruction_losses=uniform_recon_losses,
            scale=ivfc_scale if not test else 0.0,
        )

        clean_gsc_stats = self._clean_gsc_alignment(
            effective_gates=component_gate_effective_list,
            coefficients=Z,
            scale=clean_gsc_scale if not test else 0.0,
        )

        gpga_stats = self._gpga_geometry_alignment(
            effective_anchors=A_eff_list,
            coefficients=Z,
            predictions=Q_list,
            scale=gpga_scale if not test else 0.0,
        )
        gscsc_stats = self._gscsc_alignment(
            effective_anchors=A_eff_list,
            coefficients=Z,
            predictions=Q_list,
            scale=gscsc_scale if not test else 0.0,
        )

        zero = torch.zeros((), device=self.device)
        base_loss = zero
        component_gate_binary_loss = zero
        component_gate_density_loss = zero
        component_gate_tv_loss = zero
        component_gate_balance_loss = zero
        component_effective_graph_loss = zero
        main_loss = zero
        total_loss = zero
        gate_regularization = zero
        reconstruction_term = zero

        if not test:
            base_loss = con_inter_view(
                Q_list,
                metric=self.con_metric,
                device=self.device,
            ) + self.reg * con_reg_loss(label_matrices)

            if self.use_component_gate:
                for vi in range(self.v):
                    component_gate_binary_loss = (
                        component_gate_binary_loss
                        + self._component_gate_binary_loss(
                            component_gate_list[vi]
                        )
                    )
                    component_gate_density_loss = (
                        component_gate_density_loss
                        + self._component_gate_density_loss(
                            component_gate_list[vi]
                        )
                    )
                    component_gate_tv_loss = (
                        component_gate_tv_loss
                        + self._component_gate_tv_loss(
                            component_gate_list[vi]
                        )
                    )
                    component_gate_balance_loss = (
                        component_gate_balance_loss
                        + self._component_gate_balance_loss(
                            component_gate_list[vi]
                        )
                    )
                    component_effective_graph_loss = (
                        component_effective_graph_loss
                        + self._anchor_effective_graph_loss(A_eff_list[vi])
                    )

                gate_regularization = component_gate_scale * (
                    self.component_gate_binary_weight
                    * component_gate_binary_loss
                    + self.component_gate_density_weight
                    * component_gate_density_loss
                    + self.component_gate_recon_weight
                    * uniform_recon_loss
                    + self.component_gate_tv_weight
                    * component_gate_tv_loss
                    + self.component_gate_balance_weight
                    * component_gate_balance_loss
                    + self.anchor_effective_graph_weight
                    * component_effective_graph_loss
                )
                reconstruction_term = (
                    component_gate_scale
                    * self.component_gate_recon_weight
                    * uniform_recon_loss
                )

            main_loss = base_loss + gate_regularization
            total_loss = (
                main_loss
                + ivfc_stats["term"]
                + clean_gsc_stats["term"]
                + gpga_stats["term"]
                + gscsc_stats["term"]
            )

        gate_flat = torch.cat(
            [gate.reshape(-1) for gate in component_gate_list]
        )

        return {
            "loss": total_loss,
            "label": predicted_label,
            "coef": coef,
            "view_coef": Z_normalized,
            "A_eff": A_eff_list,
            "A_final": A,
            "Q_list": Q_list,
            "Q_mean": Q_mean,
            "component_gate": component_gate_list,
            "component_gate_effective": component_gate_effective_list,
            "component_gate_residual_rho": component_gate_residual_rho_list,
            "base_loss": base_loss,
            "component_gate_binary_loss": component_gate_binary_loss,
            "component_gate_density_loss": component_gate_density_loss,
            "component_gate_recon_loss": uniform_recon_loss,
            "component_gate_tv_loss": component_gate_tv_loss,
            "component_gate_balance_loss": component_gate_balance_loss,
            "component_effective_graph_loss": component_effective_graph_loss,
            "component_gate_scale": component_gate_scale,
            "gate_regularization": gate_regularization,
            "reconstruction_term": reconstruction_term,
            "main_loss": main_loss,
            "ivfc_scale": ivfc_scale,
            "ivfc_loss": ivfc_stats["loss"],
            "ivfc_term": ivfc_stats["term"],
            "ivfc_valid_ratio": ivfc_stats["valid_ratio"],
            "ivfc_valid_row_ratio": ivfc_stats["valid_row_ratio"],
            "ivfc_positive_count": ivfc_stats["positive_count"],
            "ivfc_teacher_agreement": ivfc_stats["teacher_agreement"],
            "ivfc_active_views": ivfc_stats["active_views"],
            "ivfc_view_weights": ivfc_stats["view_weights"],
            "clean_gsc_scale": clean_gsc_scale,
            "clean_gsc_loss": clean_gsc_stats["loss"],
            "clean_gsc_term": clean_gsc_stats["term"],
            "clean_gsc_agreement": clean_gsc_stats["agreement"],
            "clean_gsc_support_ratio": clean_gsc_stats["support_ratio"],
            "gpga_scale": gpga_scale,
            "gpga_geo_loss": gpga_stats["geo_loss"],
            "gpga_sep_loss": gpga_stats["sep_loss"],
            "gpga_raw_loss": gpga_stats["raw_loss"],
            "gpga_term": gpga_stats["term"],
            "gpga_geo_distance": gpga_stats["geo_distance"],
            "gpga_offdiag_mean": gpga_stats["offdiag_mean"],
            "gpga_offdiag_abs": gpga_stats["offdiag_abs"],
            "gpga_mass_min": gpga_stats["mass_min"],
            "gpga_mass_max": gpga_stats["mass_max"],
            "gpga_active_ratio": gpga_stats["active_ratio"],
            "gscsc_scale": gscsc_scale,
            "gscsc_loss": gscsc_stats["loss"],
            "gscsc_label_loss": gscsc_stats["label_loss"],
            "gscsc_term": gscsc_stats["term"],
            "gscsc_distance": gscsc_stats["distance"],
            "gscsc_edge_ratio": gscsc_stats["edge_ratio"],
            "gscsc_support_ratio": gscsc_stats["support_ratio"],
            "gscsc_coefficient_entropy": gscsc_stats[
                "coefficient_entropy"
            ],
            "gscsc_agreement": gscsc_stats["agreement"],
            "uniform_recon_loss": uniform_recon_loss,
            "gate_mean": gate_flat.mean().detach(),
            "gate_std": gate_flat.std(unbiased=False).detach(),
        }
