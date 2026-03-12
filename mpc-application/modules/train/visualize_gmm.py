import torch
from implementacion_gmm import GMMManual
import os

def gmm_to_histogram(params, bins=32, num_samples=100000):
    K = params['mu'].shape[0]
    d = params['mu'].shape[1]
    
    # Crear una instancia de GMMManual con los parámetros cargados
    model = GMMManual(K, d)
    model.mu = params['mu']
    model.L = params['L']
    model.alpha = params['alpha']
    
    # Muestrear del modelo
    samples = model.sample(num_samples)
    
    # Volver a escala [0, 255]
    samples_255 = samples * 255.0
    
    # Crear histograma
    hist, _ = torch.histogramdd(samples_255, bins=[bins, bins, bins], range=[0, 255, 0, 255, 0, 255])
    return hist

def main():
    if not os.path.exists("gmm_models.pt"):
        print("Error: No se encontró gmm_models.pt")
        return
        
    data = torch.load("gmm_models.pt")
    
    print("Convirtiendo GMM de objeto a histograma...")
    obj_hist = gmm_to_histogram(data['obj_gmm'])
    
    # Para el fondo, si no convergió, creamos uno vacío o uno simple
    # Pero aquí intentaremos convertirlo igual para ver qué salió
    print("Convirtiendo GMM de fondo a histograma...")
    try:
        bg_hist = gmm_to_histogram(data['bg_gmm'])
    except:
        bg_hist = torch.zeros_like(obj_hist)

    # Guardar en el formato de showhistograms.py
    torch.save({
        'object_hist': obj_hist,
        'not_object_hist': bg_hist
    }, "gmm_as_histogram.pt")
    print("Guardado en: gmm_as_histogram.pt")

if __name__ == "__main__":
    main()
