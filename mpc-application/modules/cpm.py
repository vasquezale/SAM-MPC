import argparse
import cv2
import os
import torch
import numpy as np


def prepare_lut(histsfile,p_o):
    
    print(f"Leyendo archivo de histogramas '{histsfile}'")
    data = torch.load(histsfile)

    # Laplacian smoothing to avoid zero divisions
    bins=data['object_hist'].shape[0]
    eps=1e-6/bins**3
    
    # Renormalize the histograms
    p_c_o = data['object_hist']+eps
    p_c_not_o = data['not_object_hist']+eps
    p_c_o /= torch.sum(p_c_o)
    p_c_not_o /= torch.sum(p_c_not_o)
    
    p_not_o = 1-p_o

    # Compute marginal color probability
    p_c = p_c_o * p_o + p_c_not_o * p_not_o

    # Compute object probability lut
    p_o_c = p_c_o * p_o / p_c

    return p_o_c,bins

def cpm(frame,p_o_c,bins):
    
    # Convert the image to a PyTorch tensor
    image_tensor = torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    # Flatten the image into a many x 3 tensor and map to the desired bin number
    image_tensor = (image_tensor.view(-1, 3).long() * (bins-1) / 255).long()

    # Use the scaled values as indices to look up the histogram
    object_prob_map = p_o_c[image_tensor[:, 0], image_tensor[:, 1], image_tensor[:, 2]]

    # Reshape the object probability map to the original image shape
    object_prob_map = object_prob_map.view(frame.shape[0], frame.shape[1])

    cpmap = object_prob_map.detach().cpu().numpy()

    return cpmap

def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Calcule mapas de probabilidad de color')

    # Add arguments
    parser.add_argument('-f', '--histograms', default='histograms.pt', type=str, help='Archivo de histogramas')
    parser.add_argument('-p', '--prior', default=0.5, type=float, help='Probabilidad a-priori de ser objeto.')
    parser.add_argument('images', nargs='*', default=[], help='Archivos de imágenes')

    args = parser.parse_args()
    
    # Compute prior probabilities
    if (args.prior <= 0):
        p_o = 0.5
    else:
        p_o = args.prior
    print(f"Probabilidad a-prior de objeto: {p_o}")
    
    p_o_c, bins = prepare_lut(args.histograms,p_o)

    if not args.images:
    
        # Initialize webcam capture
        cap = cv2.VideoCapture(0)

        print("Captura imágenes desde webcam.\n")
        
        print("Presione 'q' o 'x' sobre ventana de webcam para terminar.\n")

        while True:

            # Capture frame from webcam
            ret, frame = cap.read()

            # Display the frame
            cv2.imshow("Webcam Capture", frame)

            cpmap = cpm(frame,p_o_c,bins)
    
            cv2.imshow("Probability map", cpmap)
    
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == ord("x"):  # Quit
                break

        cap.release()

    else:
        keep_going=True
        while keep_going:
            for image_path in args.images:
                print(f"Usando {image_path}")
                frame = cv2.imread(image_path)

                # Display the frame
                cv2.imshow("Image file", frame)

                cpmap = cpm(frame,p_o_c,bins)
    
                cv2.imshow("Probability map", (255*cpmap).astype(np.uint8))

                key = cv2.waitKey() & 0xFF
                if key == ord("q") or key == ord("x"):  # Quit
                    keep_going=False
                    break

        
    print("Saliendo...")
        
    # Release resources
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
