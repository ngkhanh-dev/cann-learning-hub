# Chapter 6. Computer Vision Systems Development

This chapter introduces computer vision development on Ascend, focusing on DVPP, AIPP, and model deployment. The labs progress from image and video processing to edge deployment of YOLO object detection and multi-object tracking.

## Lectures

| Lecture | Overview | Link |
| --- | --- | --- |
| Lecture 6. Computer Vision Systems Development | Vision system fundamentals and workflows, DVPP and AIPP preprocessing, deployment from PyTorch to ONNX to OM, inference on Ascend NPUs, and performance comparisons across four inference paths. | [Open](./Lecture6/Lecture6_vision_system_dev.ipynb) |

### Lecture Outline

- 1. What is a computer vision system?
- 2. End-to-end vision development workflow
- 3. Three key technologies for Ascend vision development
- 4. Model deployment from PT to ONNX to OM
- 5. Hands-on vision inference on an Ascend NPU
- 6. Performance comparison of four inference paths

## Labs

| Lab | Overview | Environment | Link |
| --- | --- | --- | --- |
| Lab 6.1 Image and Video Processing with DVPP and AIPP | Use hardware-accelerated video and AI preprocessing and compare OpenCV on the CPU with DVPP on the NPU. | CANNLab | [Open](./Lab6_1/lab6.1_dvpp_aipp_cann.ipynb) |
| Lab 6.2 YOLO Object Detection and DeepSort Tracking with DVPP and AIPP | Deploy YOLOv8 and DeepSort multi-object tracking using DVPP video decoding and AIPP preprocessing acceleration. | CANNLab | [Open](./Lab6_2/lab6.2_dvpp_aipp_yolo_deepsort_cann.ipynb) |
| Lab 6.3 YOLO Image and Video Object Detection on Orange Pi | Deploy YOLOv8 at the edge for still images, video files, and live USB camera input with HDMI output. | Development board | [Open](./Lab6_3/lab6.3_dvpp_aipp_yolo_orangepi.ipynb) |

## Slides

- [Chapter 6. Computer Vision Systems Development (PDF)](https://www.qmpan.com/f/w4O2HQ/Chapter6_Intelligent_Vision_System_Development.pdf)
