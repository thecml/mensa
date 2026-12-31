import math

import torch

_MAX_LOG_PARAMETER = 20.0

def safe_log(x):
    return torch.log(x+1e-6*(x<1e-6))

def safe_exp(x: torch.Tensor, max_val: float = _MAX_LOG_PARAMETER) -> torch.Tensor:
    return torch.exp(torch.clamp(x, max=max_val))

def weibull_terms(t: torch.Tensor, k: torch.Tensor, b: torch.Tensor):
    """Return the shape and log survival of each Weibull mixture component."""
    shape = safe_exp(k)
    log_cumulative_hazard = shape * (b.clamp_max(_MAX_LOG_PARAMETER) + t.log())
    # An overflowing component can give 0 * inf in backward even when the
    # mixture loss is finite. Leave headroom for sums and squared gradients.
    limit = math.log(torch.finfo(log_cumulative_hazard.dtype).max) / 2
    return shape, -safe_exp(log_cumulative_hazard, max_val=limit)

def weibull_log_pdf(t, k, lam):
    return safe_log(k) - safe_log(lam) + (k - 1) * safe_log(t/lam) - (t/lam)**k

def weibull_log_cdf(t, k, lam):
    return safe_log(1 - torch.exp(- (t / lam) ** k))

def weibull_log_survival(t, k, lam):
    return - (t / lam) ** k
