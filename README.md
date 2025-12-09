## **Real-Time Depth Estimation on Intel NPU**

This project streams live video from the webcam and performs real-time depth estimation using an AI model accelerated by the Intel® NPU. The goal was to explore how OpenVINO and the NPU can be used together to run efficient on-device inference while keeping system resources light.

The implementation is based on (and adapted from) the official OpenVINO tutorial:
[**Depth Anything V2 – Real-Time Depth Estimation**](https://docs.openvino.ai/2024/notebooks/depth-anything-v2-with-output.html)

### **Why the NPU?**

Running the depth model on the NPU instead of the CPU provides several advantages:

* **Faster inference** – The NPU is specialized for neural network workloads, so depth prediction runs smoothly in real time.
* **Lower CPU usage** – Offloading the model to the NPU leaves the CPU mostly free for other tasks.
* **Reduced power consumption** – Since the CPU is no longer under heavy load, the system uses less energy.
### **What the Program Does**

* Opens a webcam stream.
* Runs a depth estimation model on each frame using the Intel NPU.
* Displays the depth map output in real time.
* Keeps processing efficient so the system remains responsive.

### **Use Case**

Great for experimenting with on-device AI, testing Intel NPU performance, or building applications that require lightweight real-time computer vision

### **Note**
The model used can be optimized by doing post-training quantization: https://docs.openvino.ai/2024/notebooks/depth-anything-v2-with-output.html#quantization

## **Installation & Usage (with `uv`)**

### **Prerequisites**

* Python 3.12+
* `uv` installed
* A system with Intel® NPU
* Intel [NPU driver](https://github.com/intel/linux-npu-driver) if you're on linux

```bash
pip install uv
```

---

### **1. Clone the Repository**

```bash
git clone https://github.com/shellkah/NPU-DepthStream.git
cd NPU-DepthStream
```

---

### **2. Create and Sync the Environment**

```bash
uv sync
```

### **4. Run the Program**

```bash
uv run main.py
```
