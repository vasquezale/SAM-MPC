import torch
import torch.nn.functional as F

# ================================================================= #
# IMPLEMENTACIÓN VECTORIZADA DE GMM CON GRADIENTES ANALÍTICOS       #
# ================================================================= #
# Este código implementa el descenso de gradiente para un GMM       #
# utilizando exclusivamente las fórmulas derivadas manualmente       #
# a partir del Matrix Cookbook.                                     #
# ================================================================= #

class GMMManual:
    def __init__(self, K, d, lambda_reg=0.1):
        """
        K: Número de componentes
        d: Dimensión de los datos
        lambda_reg: Coeficiente de repulsión entre medias
        """
        self.K = K
        self.d = d
        self.lambda_reg = lambda_reg
        
        # PARÁMETROS LIBRES (Sin requires_grad=True para cumplir la tarea)
        # 1. Medias: (K, d)
        self.mu = torch.randn(K, d)
        
        # 2. Factor de Cholesky de la Precisión: (K, d, d)
        # Lambda = L @ L.T garantiza que la precisión sea definida positiva.
        # Inicializado como identidad para cada componente.
        self.L = torch.eye(d).unsqueeze(0).repeat(K, 1, 1)
        
        # 3. Pesos vía parámetros Alpha (Softmax): (K,)
        # Al optimizar alpha, w_k = softmax(alpha)_k cumple suma=1 y w_k > 0.
        self.alpha = torch.zeros(K)

    def initialize_with_data(self, V):
        """
        Inicializa las medias (mu) tomando una muestra aleatoria de los datos V.
        V: Tensor de datos (m, d)
        """
        m = V.shape[0]
        indices = torch.randperm(m)[:self.K]
        self.mu = V[indices].clone()
        # Opcional: inicializar L como identidad escalada para cubrir más espacio
        self.L = torch.eye(self.d).unsqueeze(0).repeat(self.K, 1, 1) * 0.1
        
    def step(self, V, lr=0.001):
        """
        Realiza un paso de optimización por descenso de gradiente analítico.
        V: Tenso de datos de forma (m, d).
        """
        m, d = V.shape
        K = self.K
        
        # --- 1. FORWARD PASS ANALÍTICO (Cálculo de Responsabilidades) ---
        
        # Pesos (w_k)
        w = F.softmax(self.alpha, dim=0)
        
        # Matriz de Precisión Lambda_k = L_k @ L_k.T
        Lambda = torch.matmul(self.L, self.L.transpose(-1, -2))
        
        # Log-determinante de la precisión: ln|L @ L.T| = 2 * sum(ln(L_ii))
        # Propiedad 49 MC aplicada a Cholesky
        log_det_L = torch.sum(torch.log(torch.diagonal(self.L, dim1=-2, dim2=-1).clamp(min=1e-12)), dim=-1)
        
        # Diferencias (v_i - mu_k) -> Tensor de forma (m, K, d)
        # Usamos broadcasting para evitar ciclos for
        diff = V.unsqueeze(1) - self.mu.unsqueeze(0)
        
        # Forma cuadrática: r.T @ Lambda @ r -> Tensor (m, K)
        # einsum: i=muestra, k=componente, d,j=dimensiones espaciales
        quad = torch.einsum('ikd,kdj,ikj->ik', diff, Lambda, diff)
        
        # Log-Gaussiana: constante - 0.5*d*log(2pi) + 0.5*log|Lambda| - 0.5*quad
        log_N = 0.5 * (2.0 * log_det_L - d * torch.log(torch.tensor(2.0 * torch.pi)) - quad)
        
        # Log-verosimilitud ponderada: ln(w_k * N_ik)
        log_weighted_N = torch.log(w.clamp(min=1e-12)) + log_N
        
        # Responsabilidades (gamma_ik) mediante Softmax estable sobre componentes
        gamma = F.softmax(log_weighted_N, dim=1)
        Nk = gamma.sum(dim=0) # Suma de responsabilidades (N_k efectivo)
        
        # --- 2. CÁLCULO DE GRADIENTES ANALÍTICOS ---
        
        # A. Gradiente respecto a las MEDIAS (mu_k)
        # NLL: -sum_i gamma_ik * Lambda_k @ (v_i - mu_k) (MC Propiedad 84)
        grad_nll_mu = -torch.einsum('ik,kdj,ikj->kd', gamma, Lambda, diff)
        
        # Regularización (Repulsión): 2 * lambda * sum_{j!=k} (mu_j - mu_k) / ||mu_j - mu_k||^4
        # Basado en la derivación de la norma inversa al cuadrado
        mu_diff = self.mu.unsqueeze(1) - self.mu.unsqueeze(0) # (K, K, d) -> mu[j] - mu[k]
        dist_sq = torch.sum(mu_diff**2, dim=-1)
        mask = torch.eye(K)
        dist_sq_safe = dist_sq + mask # Evitar división por cero en j=k
        
        grad_reg_mu = 2.0 * self.lambda_reg * torch.sum(
            mu_diff / (dist_sq_safe.unsqueeze(-1)**2) * (1.0 - mask.unsqueeze(-1)), 
            dim=0 # Sumamos sobre j para cada k
        )
        grad_mu = grad_nll_mu + grad_reg_mu
        
        # B. Gradiente respecto a ALPHA (Pesos Softmax)
        # grad = sum_i (w_k - gamma_ik) = m * w_k - Nk (Cálculo Multivariado)
        grad_alpha = m * w - Nk
        
        # C. Gradiente respecto al FACTOR DE CHOLESKY (L_k)
        # grad_L = (Sk - Nk * Lambda_inv) @ L_k
        # Derivado vía diferenciales matriciales y traza (MC Propiedades 49, 100)
        Sk = torch.einsum('ik,ikd,ikj->kdj', gamma, diff, diff)
        Lambda_inv = torch.inverse(Lambda)
        grad_L = torch.matmul(Sk - Nk.view(K, 1, 1) * Lambda_inv, self.L)
        
        # --- 3. ACTUALIZACIÓN (Descenso de Gradiente Manual) ---
        self.mu -= lr * grad_mu
        self.alpha -= lr * grad_alpha
        # Nota: L debe permanecer triangular inferior
        self.L -= lr * torch.tril(grad_L)
        
        # Retornamos la pérdida para monitoreo
        with torch.no_grad():
            loss = -torch.logsumexp(log_weighted_N, dim=1).sum()
        return loss.item()

    def sample(self, num_samples=10000):
        """
        Genera muestras sintéticas a partir del GMM actual.
        """
        with torch.no_grad():
            weights = F.softmax(self.alpha, dim=0)
            # Elegir qué componente genera cada muestra
            component_choices = torch.multinomial(weights, num_samples, replacement=True)
            
            # Lambda = L @ L.T -> Sigma = Lambda_inv = (L @ L.T)_inv = L_inv.T @ L_inv
            # Pero es más fácil: si x ~ N(0, I), entonces mu + L_inv.T @ x ~ N(mu, Sigma)
            # Como L es Cholesky de la PRECISION (Lambda), la covarianza Sigma es (L @ L.T)^-1.
            # Una forma más directa: mu + torch.linalg.solve_triangular(L, x, upper=False)
            
            samples = torch.zeros(num_samples, self.d)
            for k in range(self.K):
                mask = (component_choices == k)
                n_k = mask.sum().item()
                if n_k > 0:
                    # Muestras de normal estándar
                    z = torch.randn(n_k, self.d)
                    # Resolver L_k @ x = z para obtener x con covarianza Sigma_k
                    # x = L_k^-T @ z
                    x = torch.linalg.solve_triangular(self.L[k], z.T, upper=False).T
                    samples[mask] = self.mu[k] + x
            return samples

if __name__ == "__main__":
    # Prueba de concepto: 3 componentes en 2D
    m, d, K = 1000, 2, 3
    V = torch.randn(m, d)
    
    model = GMMManual(K, d, lambda_reg=0.1)
    
    print("Entrenando GMM con gradientes manuales...")
    for i in range(101):
        loss = model.step(V, lr=1e-4)
        if i % 20 == 0:
            print(f"Iteración {i:3d} | Pérdida (NLL): {loss:.4f}")
