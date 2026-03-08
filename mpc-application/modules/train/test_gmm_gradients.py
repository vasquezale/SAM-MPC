import torch
import torch.nn.functional as F
from gmm_logic import compute_gmm_nll_and_manual_grads

def test_gmm_analytical_vs_autograd():
    # Semilla para reproducibilidad
    torch.manual_seed(42)
    
    # Configuración de prueba
    m, d, K = 100, 5, 3
    lambda_reg = 0.5
    
    # Datos aleatorios
    V = torch.randn(m, d)
    
    # Parámetros con gradiente habilitado
    mu = torch.randn(K, d, requires_grad=True)
    # L debe ser triangular inferior con diagonal positiva para Cholesky
    L_raw = torch.randn(K, d, d)
    L = (torch.tril(L_raw) + torch.eye(d) * 0.5).detach().requires_grad_(True)
    alpha = torch.randn(K, requires_grad=True)
    
    # 1. Calcular Costo y Gradientes Manuales
    cost, g_mu_man, g_L_man, g_alpha_man = compute_gmm_nll_and_manual_grads(V, mu, L, alpha, lambda_reg)
    
    # 2. Calcular Gradientes con Autograd
    cost.backward()
    
    # 3. COMPARACIÓN
    
    # Gradiente Medias
    diff_mu = torch.abs(mu.grad - g_mu_man).max()
    print(f"Max diff Medias: {diff_mu:.2e}")
    assert torch.allclose(mu.grad, g_mu_man, rtol=1e-4, atol=1e-4)
    
    # Gradiente Pesos
    diff_alpha = torch.abs(alpha.grad - g_alpha_man).max()
    print(f"Max diff Alpha: {diff_alpha:.2e}")
    assert torch.allclose(alpha.grad, g_alpha_man, rtol=1e-4, atol=1e-4)
    
    # Gradiente Cholesky (importante: proyectar autograd a tril)
    g_L_auto = torch.tril(L.grad)
    g_L_man_tril = torch.tril(g_L_man)
    diff_L = torch.abs(g_L_auto - g_L_man_tril).max()
    print(f"Max diff Cholesky: {diff_L:.2e}")
    assert torch.allclose(g_L_auto, g_L_man_tril, rtol=1e-4, atol=1e-4)

if __name__ == "__main__":
    test_gmm_analytical_vs_autograd()
