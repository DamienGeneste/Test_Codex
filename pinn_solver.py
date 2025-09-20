"""Physics-Informed Neural Network (PINN) solver for the 1D heat equation.

This module trains a fully-connected neural network that approximates the
solution of the heat equation on the domain x \in [0, 1], t \in [0, 1]
subject to homogeneous Dirichlet boundary conditions and a sinusoidal initial
condition.  The script can be executed directly to train the PINN, visualise
its prediction, and persist artifacts such as the trained weights and the
sampled solution grid.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

Tensor = torch.Tensor


@dataclass
class TrainingConfig:
    """Configuration parameters for training the PINN."""

    x_range: Tuple[float, float] = (0.0, 1.0)
    t_range: Tuple[float, float] = (0.0, 1.0)
    alpha: float = 0.01  # thermal diffusivity coefficient
    hidden_layers: Sequence[int] = (64, 64, 64)
    learning_rate: float = 1e-3
    epochs: int = 2000
    log_every: int = 100
    n_interior: int = 2048
    n_boundary: int = 256
    n_initial: int = 256
    residual_weight: float = 1.0
    boundary_weight: float = 1.0
    initial_weight: float = 1.0
    use_lbfgs: bool = True
    lbfgs_max_iter: int = 500
    lbfgs_n_interior: int = 4096
    lbfgs_n_boundary: int = 512
    lbfgs_n_initial: int = 512
    results_dir: str = "results"
    seed: Optional[int] = 1234
    device: str = "cpu"


class FullyConnectedPINN(nn.Module):
    """Simple fully-connected neural network used as the PINN backbone."""

    def __init__(self, in_features: int, out_features: int, hidden_layers: Sequence[int]) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        last_features = in_features
        for width in hidden_layers:
            layers.append(nn.Linear(last_features, width))
            layers.append(nn.Tanh())
            last_features = width
        layers.append(nn.Linear(last_features, out_features))
        self.model = nn.Sequential(*layers)

    def forward(self, inputs: Tensor) -> Tensor:  # type: ignore[override]
        return self.model(inputs)


def sample_interior_points(
    n_points: int,
    x_range: Tuple[float, float],
    t_range: Tuple[float, float],
    device: torch.device,
) -> Tensor:
    """Uniformly sample points in the spatio-temporal interior."""

    x = torch.rand(n_points, 1, device=device) * (x_range[1] - x_range[0]) + x_range[0]
    t = torch.rand(n_points, 1, device=device) * (t_range[1] - t_range[0]) + t_range[0]
    return torch.cat([x, t], dim=1)


def sample_boundary_points(
    n_points: int,
    x_range: Tuple[float, float],
    t_range: Tuple[float, float],
    device: torch.device,
) -> Tuple[Tensor, Tensor]:
    """Sample points on the spatial boundaries x = x_min and x = x_max."""

    t = torch.rand(n_points, 1, device=device) * (t_range[1] - t_range[0]) + t_range[0]
    x_left = torch.full_like(t, x_range[0])
    x_right = torch.full_like(t, x_range[1])
    left_points = torch.cat([x_left, t], dim=1)
    right_points = torch.cat([x_right, t], dim=1)
    return left_points, right_points


def sample_initial_points(
    n_points: int,
    x_range: Tuple[float, float],
    t_range: Tuple[float, float],
    device: torch.device,
) -> Tensor:
    """Sample points on the initial condition boundary t = t_min."""

    x = torch.rand(n_points, 1, device=device) * (x_range[1] - x_range[0]) + x_range[0]
    t = torch.full_like(x, t_range[0])
    return torch.cat([x, t], dim=1)


def initial_condition(x: Tensor) -> Tensor:
    """Initial condition u(x, 0) = sin(pi * x)."""

    return torch.sin(math.pi * x)


def boundary_condition(_: Tensor, __: Tensor) -> Tensor:
    """Homogeneous Dirichlet boundary condition u(0, t) = u(1, t) = 0."""

    return torch.zeros_like(_)


def heat_equation_residual(model: nn.Module, x: Tensor, t: Tensor, alpha: float) -> Tensor:
    """Compute the residual of the heat equation u_t - alpha * u_xx."""

    x_req = x.clone().detach().requires_grad_(True)
    t_req = t.clone().detach().requires_grad_(True)
    inputs = torch.cat([x_req, t_req], dim=1)
    u = model(inputs)
    ones = torch.ones_like(u)

    u_t = torch.autograd.grad(u, t_req, grad_outputs=ones, create_graph=True, retain_graph=True)[0]
    u_x = torch.autograd.grad(u, x_req, grad_outputs=ones, create_graph=True, retain_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x_req, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
    return u_t - alpha * u_xx


def compute_pinn_losses(
    model: nn.Module,
    config: TrainingConfig,
    interior_points: Optional[Tensor] = None,
    boundary_points: Optional[Tuple[Tensor, Tensor]] = None,
    initial_points: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Compute residual, boundary, and initial losses for the PINN."""

    device = next(model.parameters()).device

    if interior_points is None:
        interior_points = sample_interior_points(config.n_interior, config.x_range, config.t_range, device)
    else:
        interior_points = interior_points.to(device)

    x_int = interior_points[:, :1]
    t_int = interior_points[:, 1:]
    residual = heat_equation_residual(model, x_int, t_int, config.alpha)
    residual_loss = residual.pow(2).mean()

    if boundary_points is None:
        left_points, right_points = sample_boundary_points(config.n_boundary, config.x_range, config.t_range, device)
    else:
        left_points, right_points = (boundary_points[0].to(device), boundary_points[1].to(device))

    bc_left = boundary_condition(left_points[:, :1], left_points[:, 1:])
    bc_right = boundary_condition(right_points[:, :1], right_points[:, 1:])
    left_loss = (model(left_points) - bc_left).pow(2).mean()
    right_loss = (model(right_points) - bc_right).pow(2).mean()
    boundary_loss = left_loss + right_loss

    if initial_points is None:
        initial_points = sample_initial_points(config.n_initial, config.x_range, config.t_range, device)
    else:
        initial_points = initial_points.to(device)

    ic_target = initial_condition(initial_points[:, :1])
    initial_loss = (model(initial_points) - ic_target).pow(2).mean()

    return residual_loss, boundary_loss, initial_loss


def train_pinn(config: TrainingConfig) -> Tuple[nn.Module, List[Dict[str, float]]]:
    """Train the PINN using Adam followed by optional L-BFGS refinement."""

    device = torch.device(config.device)
    model = FullyConnectedPINN(2, 1, config.hidden_layers).to(device)
    model.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    history: List[Dict[str, float]] = []

    for epoch in range(config.epochs):
        optimizer.zero_grad()
        residual_loss, boundary_loss, initial_loss = compute_pinn_losses(model, config)
        total_loss = (
            config.residual_weight * residual_loss
            + config.boundary_weight * boundary_loss
            + config.initial_weight * initial_loss
        )
        total_loss.backward()
        optimizer.step()

        entry = {
            "epoch": float(epoch + 1),
            "total_loss": float(total_loss.detach().cpu().item()),
            "residual_loss": float(residual_loss.detach().cpu().item()),
            "boundary_loss": float(boundary_loss.detach().cpu().item()),
            "initial_loss": float(initial_loss.detach().cpu().item()),
        }
        history.append(entry)

        if (epoch + 1) % config.log_every == 0 or epoch == 0:
            print(
                f"Epoch {epoch + 1:6d}/{config.epochs}: "
                f"total={entry['total_loss']:.6e}, "
                f"residual={entry['residual_loss']:.6e}, "
                f"boundary={entry['boundary_loss']:.6e}, "
                f"initial={entry['initial_loss']:.6e}"
            )

    if config.use_lbfgs:
        lbfgs_interior = sample_interior_points(
            config.lbfgs_n_interior, config.x_range, config.t_range, device
        )
        lbfgs_boundary = sample_boundary_points(
            config.lbfgs_n_boundary, config.x_range, config.t_range, device
        )
        lbfgs_initial = sample_initial_points(
            config.lbfgs_n_initial, config.x_range, config.t_range, device
        )

        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            max_iter=config.lbfgs_max_iter,
            tolerance_grad=1e-9,
            tolerance_change=1e-9,
            line_search_fn="strong_wolfe",
        )
        lbfgs_state: Dict[str, float] = {}

        def closure() -> Tensor:
            lbfgs.zero_grad()
            residual_loss, boundary_loss, initial_loss = compute_pinn_losses(
                model,
                config,
                interior_points=lbfgs_interior,
                boundary_points=lbfgs_boundary,
                initial_points=lbfgs_initial,
            )
            total_loss = (
                config.residual_weight * residual_loss
                + config.boundary_weight * boundary_loss
                + config.initial_weight * initial_loss
            )
            total_loss.backward()
            lbfgs_state["total_loss"] = float(total_loss.detach().cpu().item())
            lbfgs_state["residual_loss"] = float(residual_loss.detach().cpu().item())
            lbfgs_state["boundary_loss"] = float(boundary_loss.detach().cpu().item())
            lbfgs_state["initial_loss"] = float(initial_loss.detach().cpu().item())
            return total_loss

        lbfgs.step(closure)
        if lbfgs_state:
            history.append(
                {
                    "epoch": float(config.epochs + 1),
                    "total_loss": lbfgs_state["total_loss"],
                    "residual_loss": lbfgs_state["residual_loss"],
                    "boundary_loss": lbfgs_state["boundary_loss"],
                    "initial_loss": lbfgs_state["initial_loss"],
                }
            )
            print(
                "LBFGS refinement: "
                f"total={lbfgs_state['total_loss']:.6e}, "
                f"residual={lbfgs_state['residual_loss']:.6e}, "
                f"boundary={lbfgs_state['boundary_loss']:.6e}, "
                f"initial={lbfgs_state['initial_loss']:.6e}"
            )

    return model, history


def evaluate_on_grid(
    model: nn.Module,
    x_range: Tuple[float, float],
    t_range: Tuple[float, float],
    num_x: int = 128,
    num_t: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate the trained PINN on a regular space-time grid."""

    device = next(model.parameters()).device
    x = np.linspace(x_range[0], x_range[1], num_x)
    t = np.linspace(t_range[0], t_range[1], num_t)
    X, T = np.meshgrid(x, t, indexing="ij")
    grid = np.stack([X.ravel(), T.ravel()], axis=-1)
    inputs = torch.tensor(grid, dtype=torch.float32, device=device)
    with torch.no_grad():
        U = model(inputs).cpu().numpy().reshape(num_x, num_t)
    return X, T, U


def plot_solution(X: np.ndarray, T: np.ndarray, U: np.ndarray, path: Path) -> None:
    """Create a contour plot of the solution and save it to disk."""

    plt.figure(figsize=(8, 4))
    contour = plt.contourf(X, T, U, levels=50, cmap="viridis")
    plt.colorbar(contour, label="u(x, t)")
    plt.xlabel("x")
    plt.ylabel("t")
    plt.title("PINN approximation of the 1D heat equation")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def save_training_history(history: Iterable[Dict[str, float]], path: Path) -> None:
    """Persist the recorded training history as a CSV file."""

    history_list = list(history)
    if not history_list:
        return
    data = np.array(
        [
            [
                record["epoch"],
                record["total_loss"],
                record["residual_loss"],
                record["boundary_loss"],
                record["initial_loss"],
            ]
            for record in history_list
        ],
        dtype=float,
    )
    header = "epoch,total_loss,residual_loss,boundary_loss,initial_loss"
    np.savetxt(path, data, delimiter=",", header=header, comments="")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a Physics-Informed Neural Network for the 1D heat equation."
    )
    parser.add_argument("--epochs", type=int, default=2000, help="Number of Adam training epochs.")
    parser.add_argument(
        "--learning-rate", type=float, default=1e-3, help="Learning rate for the Adam optimizer."
    )
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=[64, 64, 64],
        help="Hidden layer sizes of the fully connected network.",
    )
    parser.add_argument(
        "--log-every", type=int, default=100, help="Frequency (in epochs) of logging to stdout."
    )
    parser.add_argument(
        "--interior-points",
        type=int,
        default=2048,
        help="Number of interior collocation points sampled per epoch.",
    )
    parser.add_argument(
        "--boundary-points",
        type=int,
        default=256,
        help="Number of boundary points sampled per epoch (per boundary).",
    )
    parser.add_argument(
        "--initial-points",
        type=int,
        default=256,
        help="Number of initial condition points sampled per epoch.",
    )
    parser.add_argument(
        "--alpha", type=float, default=0.01, help="Thermal diffusivity coefficient in the PDE."
    )
    parser.add_argument(
        "--residual-weight", type=float, default=1.0, help="Weight of the interior residual loss."
    )
    parser.add_argument(
        "--boundary-weight", type=float, default=1.0, help="Weight of the boundary condition loss."
    )
    parser.add_argument(
        "--initial-weight", type=float, default=1.0, help="Weight of the initial condition loss."
    )
    parser.add_argument(
        "--no-lbfgs",
        dest="use_lbfgs",
        action="store_false",
        help="Disable the optional L-BFGS refinement step.",
    )
    parser.set_defaults(use_lbfgs=True)
    parser.add_argument(
        "--lbfgs-max-iter",
        type=int,
        default=500,
        help="Maximum number of iterations for the L-BFGS optimizer.",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Directory where model weights, plots, and logs are stored.",
    )
    parser.add_argument("--seed", type=int, default=1234, help="Random seed for reproducibility.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Computation device to use. 'auto' selects CUDA if available.",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        nargs=2,
        metavar=("NUM_X", "NUM_T"),
        default=[128, 128],
        help="Number of evaluation points in the x and t dimensions for plotting.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    config = TrainingConfig(
        alpha=args.alpha,
        hidden_layers=tuple(args.layers),
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        log_every=args.log_every,
        n_interior=args.interior_points,
        n_boundary=args.boundary_points,
        n_initial=args.initial_points,
        residual_weight=args.residual_weight,
        boundary_weight=args.boundary_weight,
        initial_weight=args.initial_weight,
        use_lbfgs=args.use_lbfgs,
        lbfgs_max_iter=args.lbfgs_max_iter,
        results_dir=args.results_dir,
        seed=args.seed,
        device=device,
    )

    if config.seed is not None:
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)

    model, history = train_pinn(config)

    results_path = Path(config.results_dir)
    results_path.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), results_path / "pinn_model.pt")
    save_training_history(history, results_path / "training_log.csv")

    model.eval()
    grid_x, grid_t, grid_u = evaluate_on_grid(
        model,
        config.x_range,
        config.t_range,
        num_x=args.grid_size[0],
        num_t=args.grid_size[1],
    )
    np.savez(results_path / "pinn_solution.npz", x=grid_x, t=grid_t, u=grid_u)
    plot_solution(grid_x, grid_t, grid_u, results_path / "pinn_solution.png")
    print(f"Artifacts saved to {results_path.resolve()}")


if __name__ == "__main__":
    main()
