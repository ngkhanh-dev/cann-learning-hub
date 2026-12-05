import os

# Critical: resolve OpenMP conflict
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from ultralytics import YOLO

def main():
    model = YOLO("yolo11n.pt")

    model.train(
        data="dataset.yaml",  # Use corrected yaml
        epochs=100,
        imgsz=640,
        batch=8,
        workers=0,
        name="fruit_yolo11n_corrected",
        patience=50,
        # Clear cache and reload data
        cache=False,
    )
    
    print("\nTraining complete!")
    print("Label mapping is now correct:")
    print("  0: apple")
    print("  1: avocado")
    print("  2: banana")
    print("  3: lemon")
    print("  4: mandarin")
    print("  5: mango")
    print("  6: pear")
    print("  7: persimmon")
    print("  8: pomegranate")
    print("  9: strawberry")


if __name__ == '__main__':
    main()