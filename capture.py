import argparse
import cv2
import os

# Parse command-line arguments
parser = argparse.ArgumentParser()
parser.add_argument("-i", "--imagename", default="img", help="Image filename prefix")
parser.add_argument("-d", "--imagedir", default="./img", help="Image directory")
args = parser.parse_args()

# Create the image directory if it doesn't exist
os.makedirs(args.imagedir, exist_ok=True)

# Find the next available image number
existing_images = [int(os.path.splitext(filename)[0].split("_")[1])
                    for filename in os.listdir(args.imagedir)
                    if filename.startswith(args.imagename) and filename.endswith(".png")]
next_image_number = max(existing_images) + 1 if existing_images else 0

# Initialize webcam capture
cap = cv2.VideoCapture(0)

print("Inicio de captura.\n")
print("Seleccione ventana con capturas de cámara.\n")
print("Presione SPACE o ENTER para nueva captura.")
print("Presione 'q' o 'x' para terminar.\n")

while True:
    # Capture frame from webcam
    ret, frame = cap.read()

    if not ret:
        print("Error: no se pudo acceder a la cámara.")
        break
    
    # Display the frame
    cv2.imshow("Webcam Capture", frame)

    # Handle key presses
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q") or key == ord("x"):  # Quit
        break
    if key == 32 or key == 13:  # Spacebar
        filename = f"{args.imagedir}/{args.imagename}_{next_image_number:03d}.png"
        cv2.imwrite(filename, frame)
        print(f"Image saved: {filename}")
        next_image_number += 1

print("Saliendo...")
        
# Release resources
cap.release()
cv2.destroyAllWindows()
