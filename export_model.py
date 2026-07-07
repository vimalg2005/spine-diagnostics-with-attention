import torch
import torch.nn as nn
import torch.nn.functional as F
from train_model import SpineAttentionNet

def export():
    print("Initializing model...")
    model = SpineAttentionNet()
    
    print("Loading weights from spine_model.pth...")
    model.load_state_dict(torch.load("spine_model.pth"))
    model.eval()
    
    print("Exporting model to ONNX format...")
    dummy_input = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model,
        dummy_input,
        "spine_model.onnx",
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['probabilities', 'attention_map'],
        dynamic_axes={'input': {0: 'batch_size'}, 'probabilities': {0: 'batch_size'}, 'attention_map': {0: 'batch_size'}}
    )
    print("Model successfully exported to spine_model.onnx")

if __name__ == '__main__':
    export()
