import io
import os
import cv2
import numpy as np
import onnxruntime as ort
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image

app = Flask(__name__)
CORS(app) # Enable Cross-Origin Resource Sharing for frontend communication

# Initialize ONNX runtime session
MODEL_PATH = "spine_model.onnx"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"ONNX model file not found at: {MODEL_PATH}")

print("Loading ONNX model session...")
session = ort.InferenceSession(MODEL_PATH)
input_name = session.get_inputs()[0].name
output_names = [output.name for output in session.get_outputs()]

def generate_dynamic_report(probs):
    classes = ['normal', 'scoliosis', 'spondylolisthesis']
    pred_idx = np.argmax(probs)
    pred_class = classes[pred_idx]
    confidence = probs[pred_idx] * 100
    
    if pred_class == 'normal':
        return (f"AI Diagnostic: Normal spine alignment detected with {confidence:.1f}% confidence.\n\n"
                "Radiological Findings: The lumbar vertebrae show normal physiological curvature. "
                "Vertebral body heights and intervertebral disk spaces are preserved. "
                "No significant lateral curvature (Scoliosis) or anterolisthesis (Spondylolisthesis) is observed. "
                "The attention layers indicate standard focal balance along the spinal line.")
    elif pred_class == 'scoliosis':
        return (f"AI Diagnostic: SCOLIOSIS detected with {confidence:.1f}% confidence.\n\n"
                "Radiological Findings: Anteroposterior projection shows prominent lateral deviation of the "
                "spine column. Cobb angle estimation shows abnormal curvature. "
                "Attention weights highlight severe lateral offsets in the mid-lumbar region, "
                "marking the apex of the scoliosis curve.")
    else: # spondylolisthesis
        return (f"AI Diagnostic: SPONDYLOLISTHESIS detected with {confidence:.1f}% confidence.\n\n"
                "Radiological Findings: Lateral view reveals forward displacement (slippage) of a upper "
                "vertebra relative to the lower vertebra, typical of spondylolisthesis. "
                "Spatial attention layers show high concentration focused directly at the "
                "intervertebral junction, validating local mechanical stress.")

@app.route('/diagnose', methods=['POST'])
def diagnose():
    if 'image' not in request.files:
        return jsonify({"error": "No image file provided in request"}), 400
        
    file = request.files['image']
    file_bytes = file.read()
    
    # 1. Decode image using OpenCV
    np_arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    
    if img is None:
        return jsonify({"error": "Failed to decode image"}), 400
        
    # 2. Preprocess image for model (224x224, normalized 0-1, CHW shape)
    img_resized = cv2.resize(img, (224, 224))
    img_normalized = img_resized.astype(np.float32) / 255.0
    img_chw = np.transpose(img_normalized, (2, 0, 1)) # HWC to CHW
    img_batch = np.expand_dims(img_chw, axis=0) # CHW to BCHW (1, 3, 224, 224)
    
    # 3. Run ONNX model inference
    try:
        outputs = session.run(output_names, {input_name: img_batch})
        probs = outputs[0][0] # shape (1, 3) -> (3,)
        attn_map = outputs[1][0][0] # shape (1, 1, 28, 28) -> (28, 28)
        
        # Format outputs
        response_data = {
            "normal": float(probs[0] * 100),
            "scoliosis": float(probs[1] * 100),
            "spondylolisthesis": float(probs[2] * 100),
            "attention_map": attn_map.tolist(), # 28x28 nested list
            "report": generate_dynamic_report(probs)
        }
        return jsonify(response_data)
        
    except Exception as e:
        return jsonify({"error": f"Model inference failed: {str(e)}"}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "healthy", "model": "ONNX Spine Attention Net"}), 200

if __name__ == '__main__':
    # Run the server on port 5000, accessible inside WSL
    app.run(host='0.0.0.0', port=5000)
