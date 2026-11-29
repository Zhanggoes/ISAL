"""Batching, optimizer and learning-rate schedule of the main experiment."""
from typing import List, Sequence
import torch
from torch import optim
from torch.utils.data import Dataset

class MultiViewDataset(Dataset):
    """Convert every view to n x d_v and return one multi-view sample."""

    def __init__(self, data, label, device: torch.device):
        self.label = torch.as_tensor(
            label, dtype=torch.long, device=device
        ).view(-1)
        self.n = int(self.label.shape[0])
        self.views: List[torch.Tensor] = []

        for view_index, x in enumerate(data):
            x_tensor = torch.as_tensor(
                x, dtype=torch.float32, device=device
            )
            if x_tensor.dim() != 2:
                raise ValueError(
                    f"View {view_index} must be 2-D, got "
                    f"{tuple(x_tensor.shape)}."
                )
            if x_tensor.shape[0] == self.n:
                self.views.append(x_tensor.contiguous())
            elif x_tensor.shape[1] == self.n:
                self.views.append(x_tensor.T.contiguous())
            else:
                raise ValueError(
                    f"View {view_index} shape {tuple(x_tensor.shape)} "
                    f"is incompatible with n={self.n}."
                )

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int):
        return [view[index] for view in self.views], self.label[index]


def make_optimizer(
    model,
    base_lr: float = 1e-2,
    gate_lr: float = 2e-2,
    base_weight_decay: float = 1e-4,
    gate_weight_decay: float = 1e-4,
) -> optim.Optimizer:
    gate_container = getattr(model, "component_gate_logit_list", None)
    gate_params = (
        [p for p in gate_container.parameters() if p.requires_grad]
        if gate_container is not None
        else []
    )
    gate_ids = {id(parameter) for parameter in gate_params}
    base_params = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in gate_ids
    ]

    groups = [
        {
            "params": base_params,
            "lr": float(base_lr),
            "weight_decay": float(base_weight_decay),
            "group_name": "base",
        }
    ]
    if gate_params:
        groups.append(
            {
                "params": gate_params,
                "lr": float(gate_lr),
                "weight_decay": float(gate_weight_decay),
                "group_name": "gate",
            }
        )
    return optim.Adam(groups)


def set_epoch_lr(
    optimizer: optim.Optimizer,
    initial_lrs: Sequence[float],
    epoch_number: int,
) -> None:
    if epoch_number <= 80:
        factor = 1.0
    elif epoch_number <= 90:
        factor = 0.5
    else:
        factor = 0.2

    for group, initial_lr in zip(optimizer.param_groups, initial_lrs):
        group["lr"] = initial_lr * factor
