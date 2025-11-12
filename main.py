import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
from scipy.special import factorial
import math

# Ensure a "data" directory exists for saving plots
os.makedirs("data", exist_ok=True)

# Define the floating point type to use throughout the script
# Using float32 is standard for neural networks as it is computationally faster
dtype = torch.float64
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Set random seed for reproducibility
torch.manual_seed(1234)
np.random.seed(1234)

print(device)

# Define the ordinary differential equation
# d³u/dx³ = cos(πx)
# with boundary conditions:
# u(0) = 0
# u(1) = cos(π) = -1
# du/dx(1) = 1

# Define the domain
x_min = 0.0
x_max = 1.0

# Define the true analytic solution for verification
def analytic_sol_func(x):
  """
  Analytic solution to the ODE:
  u(x) = (π*x*(-x + π²*(2x - 3) + 1) - sin(πx)) / π³
  """
  pi = math.pi
  return (pi * x * (-x + (pi**2) * (2*x - 3) + 1) - np.sin(pi * x)) / (pi**3)

# We will approximate the solution u(x) with a truncated power series of degree N
# u(x) ≈ a₀ + a₁x/1! + a₂x²/2! + ... + aₙxⁿ/N!
N = 10  # The degree of the highest power term in the series

# Pre-calculate factorials (0!, 1!, ..., N!) for use in the series
fact = torch.tensor(factorial(np.arange(N + 1)), dtype=dtype, device=device)

# Create a set of points inside the domain to enforce the ODE
# These are called "collocation points"
num_points = 1000
xs = torch.linspace(x_min, x_max, num_points, dtype=dtype, device=device)

# Define a weight for the boundary condition part of the loss
bc_weight = 1.0


class CoefficientNet(nn.Module):
  """
  Neural network that outputs coefficients for the power series.
  Uses a GRU recurrent layer followed by a dense layer.
  """
  def __init__(self, input_size=1, hidden_size=64, num_coeffs=N+1):
    super(CoefficientNet, self).__init__()
    self.hidden_size = hidden_size
    self.num_coeffs = num_coeffs
    
    # GRU layer (equivalent to Lux.Recurrence(Lux.GRUCell(1 => 64)))
    self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
    
    # Dense layer (equivalent to Lux.Dense(64 => N+1))
    self.fc = nn.Linear(hidden_size, num_coeffs)
  
  def forward(self, x):
    """
    Forward pass through the network.
    Args:
      x: Input sequence of shape (batch_size, seq_len, input_size)
    Returns:
      Coefficient vector of shape (num_coeffs,)
    """
    # Process sequence through GRU
    # output shape: (batch_size, seq_len, hidden_size)
    # hidden shape: (1, batch_size, hidden_size)
    output, hidden = self.gru(x)
    # Take the final hidden state
    # Shape: (batch_size, hidden_size)
    final_state = hidden[-1]
    # Map to coefficients
    # Shape: (batch_size, num_coeffs)
    coeffs = self.fc(final_state)
    return coeffs.squeeze(0)  # Return shape: (num_coeffs,)

# Initialize the network
coeff_net = CoefficientNet().to(device)

def u_approx(x, a_vec):
  """
  Approximate solution using power series: u(x) = Σ aᵢ * x^(i-1) / (i-1)!
  Args:
    x: Input value(s), can be scalar or tensor
    a_vec: Coefficient vector of shape (N+1,)
  Returns:
    Approximate solution value(s)
  """
  result = torch.zeros_like(x)
  for i in range(N + 1):
    result += a_vec[i] * (x ** i) / fact[i]
  return result

def Du_approx(x, a_vec):
  """
  First derivative of the approximate solution
  """
  if N < 1:
    return torch.zeros_like(x)
  result = torch.zeros_like(x)
  for i in range(1, N + 1):
    result += a_vec[i] * (x ** (i - 1)) / fact[i - 1]
  return result

def D3u_approx(x, a_vec):
  """
  Third derivative of the approximate solution
  """
  if N < 3:
    return torch.zeros_like(x)
  result = torch.zeros_like(x)
  for i in range(3, N + 1):
    result += a_vec[i] * (x ** (i - 3)) / fact[i - 3]
  return result


def loss_fn(model):
  """
  Compute the total loss (PDE loss + boundary condition loss)
  Returns:
    Total loss value
  """
  # Create dummy input sequence (N+1 timesteps, each with a zero input)
  dummy_input = torch.zeros(1, N + 1, 1, dtype=dtype, device=device)

  # Get coefficients from the network
  a_vec = model(dummy_input)

  # Calculate the PDE loss
  # This is the mean squared error between d³u/dx³ and cos(πx)
  D3u_values = D3u_approx(xs, a_vec)
  target_values = torch.cos(math.pi * xs)
  loss_pde = torch.mean((D3u_values - target_values) ** 2)

  # Calculate the boundary condition loss
  x0 = torch.tensor(0.0, dtype=dtype, device=device)
  x1 = torch.tensor(1.0, dtype=dtype, device=device)

  bc1 = (u_approx(x0, a_vec) - 0.0) ** 2
  bc2 = (u_approx(x1, a_vec) - math.cos(math.pi)) ** 2
  bc3 = (Du_approx(x1, a_vec) - 1.0) ** 2

  loss_bc = bc1 + bc2 + bc3

  # Total loss is a weighted sum
  return loss_pde + bc_weight * loss_bc

# Stage 1: Train with Adam optimizer
maxiters = 500
optimizer = optim.Adam(coeff_net.parameters(), lr=0.1)

print("Stage 1: Training with Adam optimizer...")
pbar = tqdm(range(maxiters), desc="Training coefficient net")

for iteration in pbar:
  # Zero the gradients
  optimizer.zero_grad()

  # Compute loss
  loss = loss_fn(coeff_net)

  # Backward pass
  loss.backward()

  # Update parameters
  optimizer.step()

  # Update progress bar every 100 iterations or at the first/last iteration
  if iteration % 100 == 0 or iteration == 0 or iteration == maxiters - 1:
    pbar.set_postfix({"iter": iteration + 1, "loss": f"{loss.item():.6e}"})


# Stage 2: Fine-tune with LBFGS optimizer
maxiters_lbfgs = 100
optimizer_lbfgs = optim.LBFGS(coeff_net.parameters(), 
                               lr=1.0, 
                               max_iter=20,
                               history_size=50,
                               line_search_fn="strong_wolfe")

print("\nStage 2: Fine-tuning with LBFGS optimizer...")
pbar2 = tqdm(range(maxiters_lbfgs), desc="LBFGS fine-tune")

for iteration in pbar2:
  def closure():
    optimizer_lbfgs.zero_grad()
    loss = loss_fn(coeff_net)
    loss.backward()
    return loss
  
  loss = optimizer_lbfgs.step(closure)
  
  pbar2.set_postfix({"iter": iteration + 1, "loss": f"{loss.item():.6e}"})


# Extract the final learned coefficients
print("\nTraining complete.")

with torch.no_grad():
  dummy_input = torch.zeros(1, N + 1, 1, dtype=dtype, device=device)
  a_learned = coeff_net(dummy_input).cpu().numpy()

print("Learned coefficients:")
print(a_learned)


# Create a function for our predicted solution using the learned coefficients
def u_predict_func(x):
  """Predicted solution using learned coefficients"""
  result = 0.0
  for i in range(N + 1):
    result += a_learned[i] * (x ** i) / fact[i].cpu().numpy()
  return result

# Generate a dense set of points for smooth plotting
x_plot = np.linspace(x_min, x_max, 101)
u_real = np.array([analytic_sol_func(x) for x in x_plot])
u_predict = np.array([u_predict_func(x) for x in x_plot])

# Plot 1: Compare learned solution vs analytic solution
plt.figure(figsize=(10, 6))
plt.plot(x_plot, u_real, 'b--', label='Analytic Solution', linewidth=3)
plt.plot(x_plot, u_predict, 'r-', label='PINN Power Series', linewidth=2)
plt.title('ODE Solution Comparison')
plt.xlabel('x')
plt.ylabel('u(x)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('data/solution_comparison.png', dpi=300, bbox_inches='tight')
plt.close()


# Plot 2: Plot the absolute error of the solution
error = np.maximum(np.abs(u_real - u_predict), 1e-20)

plt.figure(figsize=(10, 6))
plt.semilogy(x_plot, error, 'r-', label='|Analytic - Predicted|', linewidth=2)
plt.title('Absolute Error of Power Series Solution')
plt.xlabel('x')
plt.ylabel('Error')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('data/error.png', dpi=300, bbox_inches='tight')
plt.close()

# Plot 3: Plot the error of the learned coefficients
# We need to compute the true coefficients using Taylor series expansion
# For simplicity, we will use numerical differentiation at x=0

def compute_true_coefficients(func, x0=0.0, order=N):
  """
  Compute Taylor series coefficients by numerical differentiation
  """
  coeffs = np.zeros(order + 1)
  h = 1e-8  # Small step for numerical differentiation
  # Use finite differences to approximate derivatives
  # This is a simplified approach; TaylorSeries.jl is more sophisticated
  for n in range(order + 1):
    if n == 0:
      coeffs[n] = func(x0)
    else:
      # Use central difference formula for higher derivatives
      # This is an approximation; ideally use a symbolic or automatic differentiation tool
      points = 2 * n + 1
      stencil = np.arange(-(points // 2), (points // 2) + 1) * h
      values = np.array([func(x0 + s) for s in stencil])
      # Use finite difference approximation
      # For simplicity, we use a basic forward difference
      # A more accurate method would use Richardson extrapolation
      derivative = 0.0
      for k in range(n + 1):
        sign = (-1) ** (n - k)
        coeff = math.comb(n, k)
        derivative += sign * coeff * func(x0 + k * h)
      derivative /= h ** n
      coeffs[n] = derivative

  return coeffs * factorial(np.arange(order + 1))

# Compute true coefficients
a_true = compute_true_coefficients(analytic_sol_func, x0=0.0, order=N)

# Calculate the absolute error between true and learned coefficients
coeff_error = np.maximum(np.abs(a_true - a_learned), 1e-20)

plt.figure(figsize=(10, 6))
plt.semilogy(range(N + 1), coeff_error, 'bo-', label='Coefficient Error', linewidth=2)
plt.title('Error in Learned Coefficients (log scale)')
plt.xlabel('Coefficient Index (n for aₙ)')
plt.ylabel('Absolute Error')
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)
plt.savefig('data/coefficient_error.png', dpi=300, bbox_inches='tight')
plt.close()

print("\nPlots saved to 'data' directory:")
print("- solution_comparison.png")
print("- error.png")
print("- coefficient_error.png")


