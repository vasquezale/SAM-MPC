import argparse
import torch
import cv2
import os
import numpy as np
from implementacion_gmm import GMMManual

# Configuración por defecto
DEFAULT_IMAGE_DIR = "./mpc-application/data/images"
DEFAULT_MASK_DIR = "./mpc-application/data/masks"
DEFAULT_IMAGE_NAME = "img"
DEFAULT_MASK_NAME = "img"
DEFAULT_OBJECT_THRESHOLD = int(0.9 * 255)
DEFAULT_NOT_OBJECT_THRESHOLD = int(0.1 * 255)
DEFAULT_K = 5
DEFAULT_ITERATIONS = 100
DEFAULT_LR = 1e-4
DEFAULT_MODEL_FILE = "gmm_models.pt"

def parse_arguments():
    parser = argparse.ArgumentParser(description="Train GMM models with captured images and masks.")
    parser.add_argument("-d", "--imagedir", default=DEFAULT_IMAGE_DIR, help="Image directory")
    parser.add_argument("-m", "--maskdir", default=DEFAULT_MASK_DIR, help="Mask directory")
    parser.add_argument("-k", "--components", type=int, default=DEFAULT_K, help="Number of Gaussian components")
    parser.add_argument("-i", "--iterations", type=int, default=DEFAULT_ITERATIONS, help="Training iterations")
    parser.add_argument("-l", "--lr", type=float, default=DEFAULT_LR, help="Learning rate")
    parser.add_argument("-f", "--model_file", default=DEFAULT_MODEL_FILE, help="Output model filename")
    return parser.parse_args()

def load_data(args):
    obj_pixels = []
    bg_pixels = []
    
    for filename in sorted(os.listdir(args.imagedir)):
        if filename.startswith(args.imagename if hasattr(args, 'imagename') else 'img') and filename.endswith(".png"):
            img_path = os.path.join(args.imagedir, filename)
            mask_path = os.path.join(args.maskdir, filename)
            
            if not os.path.exists(mask_path):
                continue
                
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            # Normalizar píxeles a [0, 1] para estabilidad del GMM
            img_tensor = torch.from_numpy(img).float() / 255.0
            mask_tensor = torch.from_numpy(mask)
            
            obj_p = img_tensor[mask_tensor >= DEFAULT_OBJECT_THRESHOLD]
            bg_p = img_tensor[mask_tensor < DEFAULT_NOT_OBJECT_THRESHOLD]
            
            obj_pixels.append(obj_p)
            bg_pixels.append(bg_p)
            
    return torch.cat(obj_pixels, dim=0), torch.cat(bg_pixels, dim=0)

def main():
    args = parse_arguments()
    print("Cargando datos...")
    try:
        V_obj, V_bg = load_data(args)
    except Exception as e:
        print(f"Error cargando datos: {e}")
        return

    print(f"Entrenando GMM para Objeto ({V_obj.shape[0]} píxeles)...")
    model_obj = GMMManual(K=args.components, d=3, lambda_reg=0.5)
    model_obj.initialize_with_data(V_obj)
    obj_losses = []
    for i in range(args.iterations):
        loss = model_obj.step(V_obj, lr=args.lr)
        obj_losses.append(loss)
        if i % 10 == 0:
            print(f"  Iter {i:3d} | Loss: {loss:.4f}")

    print(f"\nEntrenando GMM para Fondo ({V_bg.shape[0]} píxeles)...")
    # Para el fondo, usaremos un submuestreo para que no sea tan lento y sea más estable
    indices_bg = torch.randperm(V_bg.shape[0])[:50000]
    V_bg_sub = V_bg[indices_bg]
    
    model_bg = GMMManual(K=args.components, d=3, lambda_reg=0.5)
    model_bg.initialize_with_data(V_bg_sub)
    bg_losses = []
    for i in range(args.iterations):
        loss = model_bg.step(V_bg_sub, lr=args.lr)
        bg_losses.append(loss)
        if i % 10 == 0:
            print(f"  Iter {i:3d} | Loss: {loss:.4f}")

    # Guardar parámetros
    torch.save({
        'obj_gmm': {'mu': model_obj.mu, 'L': model_obj.L, 'alpha': model_obj.alpha},
        'bg_gmm': {'mu': model_bg.mu, 'L': model_bg.L, 'alpha': model_bg.alpha},
        'obj_losses': obj_losses,
        'bg_losses': bg_losses
    }, args.model_file)
    
    # Generar gráfico de diagnóstico
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.plot(obj_losses)
        plt.title("Loss: Objeto")
        plt.xlabel("Iteración")
        
        plt.subplot(1, 2, 2)
        plt.plot(bg_losses)
        plt.title("Loss: Fondo")
        plt.xlabel("Iteración")
        
        plt.tight_layout()
        plt.savefig("training_diagnostic.png")
        print("\nGráfico de diagnóstico guardado en: training_diagnostic.png")
    except Exception as e:
        print(f"\nNo se pudo generar el gráfico: {e}")
    
    print(f"Modelos guardados en: {args.model_file}")

if __name__ == "__main__":
    main()
