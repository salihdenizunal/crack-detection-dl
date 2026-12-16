from inference.crack_inference import predict_crack
from inference.surface_inference import predict_surface
import sys

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python main.py <image_path>')
        sys.exit(1)
    img_path = sys.argv[1]
    crack = predict_crack(img_path)
    if crack:
        print('Crack detected.')
        surface = predict_surface(img_path)
        print(f'Surface type: {surface}')
    else:
        print('No crack detected.')