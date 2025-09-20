# Test_Codex PINN Solver

This repository provides a lightweight Physics-Informed Neural Network (PINN)
implementation for the one-dimensional heat equation. The solver uses a
fully-connected neural network trained with both Adam and (optionally) L-BFGS
optimisers to minimise interior residuals and boundary/initial condition
errors. Running the script produces training logs, saved model weights, and a
contour plot of the learned solution.

## Requirements

Install the runtime dependencies before executing the solver:

```bash
pip install torch numpy matplotlib
```

The script automatically selects CUDA when it is available. You can force CPU
usage with `--device cpu`.

## Usage

Train the PINN and generate solution artifacts by running:

```bash
python pinn_solver.py --epochs 2000
```

Key command-line options include:

- `--learning-rate`: Learning rate used by the Adam optimizer (default `1e-3`).
- `--layers`: Hidden layer sizes for the neural network (default `64 64 64`).
- `--no-lbfgs`: Disable the secondary L-BFGS optimisation stage.
- `--interior-points`, `--boundary-points`, `--initial-points`: Number of
  collocation samples drawn each epoch for the residual, boundary, and initial
  condition losses.
- `--results-dir`: Directory where the trained model (`pinn_model.pt`), contour
  plot (`pinn_solution.png`), solution grid (`pinn_solution.npz`), and training
  log (`training_log.csv`) are stored.

Refer to `python pinn_solver.py --help` for the full list of available options.

## Output

After training completes, check the specified results directory for:

- `pinn_model.pt`: Trained neural network weights.
- `training_log.csv`: CSV file containing the loss values recorded during
  optimisation.
- `pinn_solution.npz`: NumPy archive with the evaluated solution grid.
- `pinn_solution.png`: Contour plot visualising the learned solution over the
  space-time domain.

These artifacts make it straightforward to inspect or further process the PINN
solution.
