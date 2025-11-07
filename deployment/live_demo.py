"""
Real-Time Drowsiness Detection Demo
===================================
Live webcam demo with visual and audio alerts.

Features:
- Real-time face detection
- Drowsiness classification
- Visual feedback (bounding box, status, confidence)
- Audio alerts (beep + voice warning)
- FPS counter

Usage:
    python deployment/live_demo.py --model path/to/model.pt --student mobilenet_v3_small
    python deployment/live_demo.py --onnx path/to/model.onnx
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import cv2
import numpy as np
import time
import argparse
from collections import deque
import winsound  # For Windows beep

from config import PATHS


class DrowsinessDetector:
    """Real-time drowsiness detection system."""
    
    def __init__(self, model_path: Path, student_arch: str = 'mobilenet_v3_small', 
                 device: str = 'cuda', use_onnx: bool = False):
        """
        Initialize detector.
        
        Args:
            model_path: Path to model checkpoint
            student_arch: Student model architecture
            device: Device to run on ('cuda' or 'cpu')
            use_onnx: Use ONNX Runtime instead of PyTorch
        """
        self.device = device if torch.cuda.is_available() and not use_onnx else 'cpu'
        self.use_onnx = use_onnx
        
        # Load model
        if use_onnx:
            self._load_onnx_model(model_path)
        else:
            self._load_pytorch_model(model_path, student_arch)
        
        # Face detector (Haar Cascade)
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        # Alert settings
        self.alert_threshold = 0.5  # Probability threshold for drowsy
        self.alert_frames_required = 3  # Consecutive drowsy frames needed
        self.drowsy_history = deque(maxlen=self.alert_frames_required)
        
        # FPS calculation
        self.fps_history = deque(maxlen=30)
        
        # Alert state
        self.alert_active = False
        self.last_alert_time = 0
        self.alert_cooldown = 3.0  # seconds
        
        print(f"✓ Detector initialized ({self.device})")
    
    def _load_pytorch_model(self, model_path: Path, student_arch: str):
        """Load PyTorch model."""
        from knowledge_distillation.student_models import get_student_model
        
        print(f"Loading PyTorch model: {model_path.name}")
        
        # Create model
        self.model = get_student_model(student_arch, num_classes=1, pretrained=False)
        
        # Load weights
        checkpoint = torch.load(model_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        
        self.model.eval()
        self.model = self.model.to(self.device)
        
        print(f"✓ PyTorch model loaded")
    
    def _load_onnx_model(self, model_path: Path):
        """Load ONNX model."""
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError("ONNX Runtime not installed. Run: pip install onnxruntime-gpu")
        
        print(f"Loading ONNX model: {model_path.name}")
        
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if torch.cuda.is_available() else ['CPUExecutionProvider']
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        
        print(f"✓ ONNX model loaded (providers: {self.session.get_providers()})")
    
    def preprocess_face(self, face_img: np.ndarray) -> np.ndarray:
        """
        Preprocess face image for model input.
        
        Args:
            face_img: Face crop (H, W, 3) BGR
        
        Returns:
            Preprocessed tensor (1, 3, 224, 224)
        """
        # Resize to 224x224
        face_resized = cv2.resize(face_img, (224, 224))
        
        # Convert BGR to RGB
        face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
        
        # Normalize
        face_norm = face_rgb.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        face_norm = (face_norm - mean) / std
        
        # Transpose to (C, H, W) and add batch dimension
        face_tensor = face_norm.transpose(2, 0, 1)
        face_batch = np.expand_dims(face_tensor, axis=0).astype(np.float32)
        
        return face_batch
    
    def predict(self, face_tensor: np.ndarray) -> float:
        """
        Run model inference.
        
        Args:
            face_tensor: Preprocessed face (1, 3, 224, 224)
        
        Returns:
            Drowsiness probability (0-1)
        """
        if self.use_onnx:
            # ONNX inference
            output = self.session.run(None, {self.input_name: face_tensor})[0]
            prob = 1.0 / (1.0 + np.exp(-output[0, 0]))  # Sigmoid
        else:
            # PyTorch inference
            with torch.no_grad():
                input_tensor = torch.from_numpy(face_tensor).to(self.device)
                logit = self.model(input_tensor)
                prob = torch.sigmoid(logit).item()
        
        return prob
    
    def detect_faces(self, frame: np.ndarray):
        """
        Detect faces in frame.
        
        Args:
            frame: Input frame (H, W, 3) BGR
        
        Returns:
            List of face bounding boxes [(x, y, w, h), ...]
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(100, 100)
        )
        return faces
    
    def trigger_alert(self):
        """Trigger audio alert."""
        current_time = time.time()
        
        # Check cooldown
        if current_time - self.last_alert_time < self.alert_cooldown:
            return
        
        self.last_alert_time = current_time
        self.alert_active = True
        
        # Beep (Windows only)
        try:
            winsound.Beep(1000, 500)  # 1000 Hz for 500ms
        except:
            pass  # Silent fail on non-Windows
        
        print("🚨 ALERT: Driver appears drowsy!")
    
    def process_frame(self, frame: np.ndarray):
        """
        Process single frame.
        
        Args:
            frame: Input frame (H, W, 3) BGR
        
        Returns:
            Annotated frame
        """
        start_time = time.time()
        
        # Detect faces
        faces = self.detect_faces(frame)
        
        drowsy_detected = False
        
        for (x, y, w, h) in faces:
            # Extract face
            face_crop = frame[y:y+h, x:x+w]
            
            # Preprocess
            face_tensor = self.preprocess_face(face_crop)
            
            # Predict
            drowsy_prob = self.predict(face_tensor)
            
            # Determine status
            is_drowsy = drowsy_prob > self.alert_threshold
            drowsy_detected = drowsy_detected or is_drowsy
            
            # Update history
            self.drowsy_history.append(is_drowsy)
            
            # Draw bounding box
            color = (0, 0, 255) if is_drowsy else (0, 255, 0)  # Red if drowsy, green if alert
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
            
            # Draw status
            status_text = "DROWSY" if is_drowsy else "ALERT"
            confidence_text = f"{drowsy_prob*100:.1f}%"
            
            # Background for text
            cv2.rectangle(frame, (x, y-40), (x+w, y), color, -1)
            cv2.putText(frame, status_text, (x+5, y-22), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, confidence_text, (x+5, y-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Check if alert should be triggered
        if len(self.drowsy_history) == self.alert_frames_required:
            if all(self.drowsy_history):  # All recent frames are drowsy
                self.trigger_alert()
            else:
                self.alert_active = False
        
        # Calculate FPS
        frame_time = time.time() - start_time
        self.fps_history.append(1.0 / frame_time if frame_time > 0 else 0)
        avg_fps = sum(self.fps_history) / len(self.fps_history)
        
        # Draw FPS
        cv2.putText(frame, f"FPS: {avg_fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Draw threshold info
        cv2.putText(frame, f"Threshold: {self.alert_threshold:.2f}", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw alert status
        if self.alert_active:
            alert_text = "🚨 DROWSINESS ALERT 🚨"
            text_size = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
            text_x = (frame.shape[1] - text_size[0]) // 2
            
            cv2.rectangle(frame, (text_x-10, 50), (text_x + text_size[0] + 10, 90), (0, 0, 255), -1)
            cv2.putText(frame, alert_text, (text_x, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        
        return frame


def main():
    parser = argparse.ArgumentParser(description='Live Drowsiness Detection Demo')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to PyTorch model (.pt)')
    parser.add_argument('--student', type=str, default='mobilenet_v3_small',
                       choices=['mobilenet_v3_small', 'efficientnet_lite0', 'tiny_mobile'],
                       help='Student model architecture')
    parser.add_argument('--onnx', type=str, default=None,
                       help='Path to ONNX model (.onnx)')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'],
                       help='Device to run on')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera device ID')
    parser.add_argument('--video', type=str, default=None,
                       help='Path to video file (instead of camera)')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Drowsiness probability threshold (0-1). Higher = more strict. Try 0.6-0.8')
    args = parser.parse_args()
    
    # Determine model path and type
    if args.onnx:
        model_path = Path(args.onnx)
        use_onnx = True
    elif args.model:
        model_path = Path(args.model)
        use_onnx = False
    else:
        # Try to find best distilled model
        distill_dir = PATHS.OUTPUTS / 'distillation'
        model_dirs = sorted(distill_dir.glob('mobilenet_v3_small_*'), reverse=True)
        
        if model_dirs:
            model_path = model_dirs[0] / 'best_student_model.pt'
            use_onnx = False
            print(f"📂 Using latest model: {model_path}")
        else:
            print("❌ No model found. Specify --model or --onnx")
            return
    
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        return
    
    # Initialize detector
    print("\n" + "="*80)
    print("REAL-TIME DROWSINESS DETECTION")
    print("="*80)
    
    device = args.device if torch.cuda.is_available() else 'cpu'
    detector = DrowsinessDetector(model_path, args.student, device, use_onnx)
    
    # Set custom threshold if provided
    detector.alert_threshold = args.threshold
    print(f"✓ Alert threshold: {args.threshold} (drowsy if prob > {args.threshold})")
    
    # Open video source
    if args.video:
        cap = cv2.VideoCapture(args.video)
        source_name = f"Video: {args.video}"
    else:
        cap = cv2.VideoCapture(args.camera)
        source_name = f"Camera {args.camera}"
    
    if not cap.isOpened():
        print(f"❌ Cannot open {source_name}")
        return
    
    print(f"✓ Opened: {source_name}")
    print("\n" + "-"*80)
    print("CONTROLS:")
    print("  Press 'q' to quit")
    print("  Press 's' to save screenshot")
    print("-"*80 + "\n")
    
    screenshot_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("⚠️  End of video or camera error")
                break
            
            # Process frame
            annotated_frame = detector.process_frame(frame)
            
            # Display
            cv2.imshow('Drowsiness Detection', annotated_frame)
            
            # Handle keyboard
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\n👋 Exiting...")
                break
            elif key == ord('s'):
                # Save screenshot
                screenshot_path = PATHS.OUTPUTS / 'screenshots' / f'screenshot_{screenshot_count:03d}.png'
                screenshot_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(screenshot_path), annotated_frame)
                print(f"📸 Screenshot saved: {screenshot_path}")
                screenshot_count += 1
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("\n✓ Demo closed")


if __name__ == "__main__":
    main()
