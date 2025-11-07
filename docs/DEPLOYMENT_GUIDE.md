# Deployment Guide - Real-Time Drowsiness Detection

## 📋 Table of Contents
1. [Model Export](#model-export)
2. [Inference Benchmarking](#inference-benchmarking)
3. [Live Camera Demo](#live-camera-demo)
4. [Production Deployment](#production-deployment)
5. [Edge Deployment](#edge-deployment)
6. [Troubleshooting](#troubleshooting)

---

## Model Export

### Export to ONNX

ONNX (Open Neural Network Exchange) provides cross-platform deployment with optimized inference.

```bash
# Export student model
python deployment/export_to_onnx.py \
  --model outputs/distillation/mobilenet_v3_small_XXXXXX/best_student_model.pt \
  --student mobilenet_v3_small \
  --output models_deployed/student_model.onnx

# Export with dynamic batch size
python deployment/export_to_onnx.py \
  --model path/to/model.pt \
  --student mobilenet_v3_small \
  --output student.onnx \
  --dynamic-batch
```

**Outputs**:
- `student_model.onnx`: ONNX model file
- Verification: Numerical comparison between PyTorch and ONNX

### Export to TorchScript

TorchScript provides optimized PyTorch inference without Python GIL.

```python
import torch
from knowledge_distillation.student_models import get_student_model

# Load model
model = get_student_model('mobilenet_v3_small', num_classes=1)
checkpoint = torch.load('best_student_model.pt')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Convert to TorchScript
dummy_input = torch.randn(1, 3, 224, 224)
scripted_model = torch.jit.trace(model, dummy_input)

# Optimize for inference
scripted_model = torch.jit.optimize_for_inference(scripted_model)

# Save
torch.jit.save(scripted_model, 'student_model_scripted.pt')
```

---

## Inference Benchmarking

### Run Benchmarks

```bash
# Benchmark PyTorch model (eager + TorchScript)
python deployment/benchmark_inference.py \
  --model outputs/distillation/mobilenet_v3_small_XXXXXX/best_student_model.pt \
  --student mobilenet_v3_small \
  --device cuda \
  --num-runs 1000

# Benchmark ONNX model
python deployment/benchmark_inference.py \
  --onnx models_deployed/student_model.onnx \
  --device cuda \
  --num-runs 1000

# CPU benchmark
python deployment/benchmark_inference.py \
  --model path/to/model.pt \
  --student mobilenet_v3_small \
  --device cpu \
  --num-runs 500
```

### Expected Results (RTX 3050)

| Backend | Device | Latency (ms) | FPS | Status |
|---------|--------|--------------|-----|--------|
| PyTorch Eager | CUDA | ~4-5 | ~200-250 | ✅ PASS |
| TorchScript | CUDA | ~3-4 | ~250-330 | ✅ PASS |
| ONNX Runtime | CUDA | ~2-3 | ~330-500 | ✅ PASS |
| PyTorch Eager | CPU | ~15-20 | ~50-65 | ✅ PASS |
| ONNX Runtime | CPU | ~10-12 | ~80-100 | ✅ PASS |

**Real-time Target**: ≥25 FPS (≤40ms latency) ✅

---

## Live Camera Demo

### Basic Usage

```bash
# Run with latest student model
python deployment/live_demo.py

# Run with specific PyTorch model
python deployment/live_demo.py \
  --model outputs/distillation/mobilenet_v3_small_XXXXXX/best_student_model.pt \
  --student mobilenet_v3_small

# Run with ONNX model (faster)
python deployment/live_demo.py \
  --onnx models_deployed/student_model.onnx

# Run on CPU
python deployment/live_demo.py --device cpu

# Use external camera
python deployment/live_demo.py --camera 1

# Use video file
python deployment/live_demo.py --video path/to/video.mp4
```

### Demo Features

1. **Face Detection**: Haar Cascade for real-time face localization
2. **Drowsiness Classification**: Student model inference
3. **Visual Feedback**:
   - Green box: Alert (confidence %)
   - Red box: Drowsy (confidence %)
   - FPS counter
   - Alert banner when drowsy

4. **Audio Alerts**:
   - Beep sound (1000 Hz, 500ms)
   - Triggered after 3 consecutive drowsy frames
   - 3-second cooldown between alerts

5. **Keyboard Controls**:
   - `q`: Quit
   - `s`: Save screenshot

### Configuration

Edit thresholds in `deployment/live_demo.py`:

```python
class DrowsinessDetector:
    def __init__(self, ...):
        self.alert_threshold = 0.5          # Drowsy if prob > 0.5
        self.alert_frames_required = 3      # 3 consecutive frames
        self.alert_cooldown = 3.0           # 3 seconds between alerts
```

### Performance Optimization

**For High FPS (>60)**:
```bash
# Use ONNX with GPU
python deployment/live_demo.py \
  --onnx student_model.onnx \
  --device cuda

# Process every 3rd frame (skip frames)
# Edit live_demo.py: Add frame skipping logic
```

**For Low Latency (<20ms)**:
```bash
# Use TorchScript
python deployment/live_demo.py \
  --model student_model_scripted.pt \
  --device cuda
```

---

## Production Deployment

### Docker Deployment

Create `Dockerfile`:

```dockerfile
FROM pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime

WORKDIR /app

# Install dependencies
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-inference.txt .
RUN pip install --no-cache-dir -r requirements-inference.txt

# Copy model and code
COPY models_deployed/student_model.onnx ./models/
COPY deployment/ ./deployment/
COPY config.py .

EXPOSE 8000

CMD ["python", "deployment/api_server.py"]
```

Build and run:
```bash
docker build -t drowsiness-detector .
docker run -p 8000:8000 --gpus all drowsiness-detector
```

### Flask API (Create `deployment/api_server.py`)

```python
from flask import Flask, request, jsonify
import cv2
import numpy as np
import base64

app = Flask(__name__)

# Load model once
detector = DrowsinessDetector('models/student_model.onnx', use_onnx=True)

@app.route('/predict', methods=['POST'])
def predict():
    # Decode image from base64
    img_data = base64.b64decode(request.json['image'])
    img_array = np.frombuffer(img_data, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    
    # Detect faces
    faces = detector.detect_faces(img)
    
    if len(faces) == 0:
        return jsonify({'error': 'No face detected'}), 400
    
    # Process first face
    x, y, w, h = faces[0]
    face_crop = img[y:y+h, x:x+w]
    
    # Predict
    face_tensor = detector.preprocess_face(face_crop)
    prob = detector.predict(face_tensor)
    
    return jsonify({
        'drowsy_probability': float(prob),
        'is_drowsy': prob > 0.5,
        'status': 'DROWSY' if prob > 0.5 else 'ALERT'
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000)
```

Test API:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"image": "<base64_encoded_image>"}'
```

---

## Edge Deployment

### Raspberry Pi 4

**Requirements**:
- Raspberry Pi 4 (4GB+ RAM)
- Picamera or USB webcam
- Python 3.9+

**Installation**:
```bash
# Install PyTorch (CPU only)
pip3 install torch torchvision --extra-index-url https://download.pytorch.org/whl/cpu

# Install ONNX Runtime (optimized for ARM)
pip3 install onnxruntime

# Install OpenCV
sudo apt-get install python3-opencv

# Copy model
scp student_model.onnx pi@raspberrypi:/home/pi/drowsiness/models/
```

**Expected Performance**:
- **Latency**: ~50-80ms (12-20 FPS)
- **Model**: Use TinyMobile (46K params) for better performance
- **Optimization**: Use ONNX Runtime with quantization (INT8)

### NVIDIA Jetson Nano

**Better Performance**:
- **GPU**: 128-core Maxwell
- **Latency**: ~15-25ms (40-60 FPS)
- **Model**: MobileNetV3-Small works well

**Installation**:
```bash
# Install JetPack SDK (includes CUDA, cuDNN)
# Follow: https://developer.nvidia.com/embedded/jetpack

# Install PyTorch for Jetson
pip3 install torch torchvision --extra-index-url https://download.pytorch.org/whl/cu113

# Install TensorRT (for maximum speed)
pip3 install tensorrt
```

**TensorRT Optimization**:
```python
import tensorrt as trt

# Convert ONNX to TensorRT
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(TRT_LOGGER)
network = builder.create_network(1)

parser = trt.OnnxParser(network, TRT_LOGGER)
with open('student_model.onnx', 'rb') as model:
    parser.parse(model.read())

# Build engine with FP16 precision
config = builder.create_builder_config()
config.set_flag(trt.BuilderFlag.FP16)
engine = builder.build_engine(network, config)

# Save
with open('student_model.trt', 'wb') as f:
    f.write(engine.serialize())
```

---

## Troubleshooting

### Issue: Low FPS (<25)

**Diagnosis**:
```bash
# Benchmark model
python deployment/benchmark_inference.py --model path/to/model.pt

# Check if GPU is being used
python -c "import torch; print(torch.cuda.is_available())"
```

**Solutions**:
1. Use ONNX Runtime instead of PyTorch
2. Enable GPU: `--device cuda`
3. Use TorchScript for JIT optimization
4. Reduce face detection frequency (every 3 frames)
5. Use smaller model (TinyMobile)

### Issue: ONNX Conversion Fails

**Error**: `RuntimeError: ONNX export failed`

**Solution**:
```bash
# Update ONNX
pip install --upgrade onnx onnxruntime

# Use lower opset version
python deployment/export_to_onnx.py --opset 12

# Simplify model (remove dynamic axes)
python deployment/export_to_onnx.py --no-dynamic-batch
```

### Issue: No Face Detected

**Solutions**:
1. Adjust Haar Cascade parameters:
```python
faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.05,  # Lower = more sensitive
    minNeighbors=3,    # Lower = more detections
    minSize=(80, 80)   # Smaller min size
)
```

2. Use DNN-based face detector:
```python
# Using OpenCV DNN
net = cv2.dnn.readNetFromCaffe('deploy.prototxt', 'res10_300x300_ssd_iter_140000.caffemodel')
```

### Issue: High False Positives

**Symptom**: Alert triggers when driver is actually alert

**Solutions**:
1. Increase threshold: `self.alert_threshold = 0.6`
2. Require more consecutive frames: `self.alert_frames_required = 5`
3. Retrain student with better data augmentation
4. Use ensemble of models

### Issue: Model Size Too Large

**Target**: <10MB for edge deployment

**Solutions**:
1. **Quantization (INT8)**:
```python
import torch

model = torch.quantization.quantize_dynamic(
    model,
    {torch.nn.Linear, torch.nn.Conv2d},
    dtype=torch.qint8
)
torch.save(model.state_dict(), 'model_int8.pt')
```

2. **Pruning**:
```python
import torch.nn.utils.prune as prune

# Prune 40% of weights
prune.global_unstructured(
    [(model.backbone, 'weight') for layer in model.modules()],
    pruning_method=prune.L1Unstructured,
    amount=0.4
)
```

3. **Use TinyMobile** (46K params, <1MB)

---

## Performance Checklist

Before deployment, verify:

- [ ] Model F1-Score ≥ 90%
- [ ] Inference latency ≤ 40ms (≥25 FPS)
- [ ] Model size ≤ 10MB
- [ ] GPU utilization > 80% (if using GPU)
- [ ] False positive rate < 5%
- [ ] Alert cooldown prevents spam
- [ ] Face detection works in various lighting
- [ ] Works on target hardware (Pi, Jetson, etc.)

---

## Next Steps

1. **Test on Real Hardware**: Deploy to Jetson/Pi
2. **A/B Testing**: Compare model versions
3. **Monitor Performance**: Log predictions and metrics
4. **Continuous Improvement**: Retrain with production data

---

**Last Updated**: November 8, 2025
