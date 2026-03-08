import torch
import torch.nn.functional as F

def compute_gmm_nll_and_manual_grads(V, mu, L, alpha, lambda_reg):
    m, d = V.shape
    K = mu.shape[0]
    
    weights = F.softmax(alpha, dim=0)
    Lambda = torch.matmul(L, L.transpose(-1, -2))
    
    log_det_Lambda = 2.0 * torch.sum(torch.log(torch.diagonal(L, dim1=-2, dim2=-1).clamp(min=1e-12)), dim=-1)
    diff = V.unsqueeze(1) - mu.unsqueeze(0)
    quad_term = torch.einsum('ikd,kdj,ikj->ik', diff, Lambda, diff)
    log_N = 0.5 * (log_det_Lambda - d * torch.log(torch.tensor(2.0 * torch.pi)) - quad_term)
    
    log_weighted_N = torch.log(weights.clamp(min=1e-12)) + log_N
    gamma = F.softmax(log_weighted_N, dim=1)
    Nk = gamma.sum(dim=0)
    nll = -torch.logsumexp(log_weighted_N, dim=1).sum()

    mu_diff_jl = mu.unsqueeze(1) - mu.unsqueeze(0)
    dist_sq = torch.sum(mu_diff_jl**2, dim=-1)
    mask = torch.eye(K, device=mu.device)
    dist_sq_safe = dist_sq + mask
    reg_val = lambda_reg * 0.5 * torch.sum((1.0 / dist_sq_safe) * (1.0 - mask))
    total_cost = nll + reg_val

    # GRADIENTES
    # 1. Medias
    grad_nll_mu = -torch.einsum('ik,kdj,ikj->kd', gamma, Lambda, diff)
    grad_reg_mu = 2.0 * lambda_reg * torch.sum(mu_diff_jl / (dist_sq_safe.unsqueeze(-1)**2) * (1.0 - mask.unsqueeze(-1)), dim=0)
    grad_mu_man = grad_nll_mu + grad_reg_mu

    # 2. Alpha
    grad_alpha_man = m * weights - Nk

    # 3. Cholesky L
    # grad_Lambda = 0.5 * (Sk - Nk * Lambda_inv)
    Sk = torch.einsum('ik,ikd,ikj->kdj', gamma, diff, diff)
    Lambda_inv = torch.inverse(Lambda)
    # Forzar simetría para estabilidad numérica
    grad_Lambda = 0.5 * (Sk - Nk.view(K, 1, 1) * Lambda_inv)
    grad_Lambda_sym = 0.5 * (grad_Lambda + grad_Lambda.transpose(-1, -2))
    
    # grad_L = 2 * grad_Lambda_sym @ L
    grad_L_man = 2.0 * torch.matmul(grad_Lambda_sym, L)

    return total_cost, grad_mu_man, grad_L_man, grad_alpha_man
