# YOLOv5s COCO80 Sample Data

This lab uses a pretrained YOLOv5s model for the 80 COCO classes. A small set of images is sufficient to verify edge deployment, PyACL inference, CPU and NPU postprocessing, and profiling.

Recommended directory structure:

```text
src/data/
├── coco80.names
└── images/
    ├── bus.jpg
    └── zidane.jpg
```

Download a sample image:

```bash
mkdir -p src/data/images
wget -c -O src/data/images/bus.jpg https://ultralytics.com/images/bus.jpg
wget -c -O src/data/images/zidane.jpg https://ultralytics.com/images/zidane.jpg
```

If the board has no internet access, download the image on a PC or cloud server and upload it to the board:

```bash
scp -r src/data/images HwHiAiUser@192.168.137.100:/home/HwHiAiUser/edge_lab/04_YOLO_Edge_TBE_Ascend/src/data/
```

