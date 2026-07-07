import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

# 1. Define Model Architecture with Spatial Attention
class SpineAttentionNet(nn.Module):
    def __init__(self):
        super(SpineAttentionNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        
        # Spatial Attention Module (compressing channels to 1 to find spatial importance)
        self.attn_conv = nn.Conv2d(64, 1, kernel_size=3, padding=1)
        
        self.fc = nn.Linear(64, 3) # 3 classes: Normal (0), Scoliosis (1), Spondylolisthesis (2)

    def forward(self, x):
        # x is (B, 3, 224, 224)
        x = F.relu(F.max_pool2d(self.conv1(x), 2)) # -> 112x112
        x = F.relu(F.max_pool2d(self.conv2(x), 2)) # -> 56x56
        x = F.relu(F.max_pool2d(self.conv3(x), 2)) # -> 28x28
        
        # Calculate spatial attention map (Sigmoid boundary 0 to 1)
        attn_map = torch.sigmoid(self.attn_conv(x)) # -> (B, 1, 28, 28)
        
        # Apply attention weighting
        x_attn = x * attn_map # -> (B, 64, 28, 28)
        
        # Global Average Pooling
        gap = F.adaptive_avg_pool2d(x_attn, (1, 1)).view(-1, 64)
        
        # Logits to Softmax
        logits = self.fc(gap)
        probs = F.softmax(logits, dim=1)
        
        return probs, attn_map

# 2. Custom Dataset with heavy on-the-fly augmentations to train on 3 base images
class SpineAugmentedDataset(Dataset):
    def __init__(self, samples_dir, dataset_size=150):
        self.dataset_size = dataset_size
        self.classes = {
            'normal': 0,
            'scoliosis': 1,
            'spondylolisthesis': 2
        }
        
        # Load the 3 base images
        self.base_images = {}
        for class_name, label in self.classes.items():
            img_path = os.path.join(samples_dir, f"{class_name}.png")
            if os.path.exists(img_path):
                img = Image.open(img_path).convert('RGB')
                self.base_images[label] = np.array(img)
            else:
                raise FileNotFoundError(f"Missing base image: {img_path}")

    def __len__(self):
        return self.dataset_size

    def __getitem__(self, idx):
        # Evenly distribute classes
        label = idx % 3
        base_img = self.base_images[label]
        
        # Apply random augmentations using OpenCV
        h, w, c = base_img.shape
        
        # Random Rotation
        angle = np.random.uniform(-15, 15)
        M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
        img = cv2.warpAffine(base_img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        
        # Random Translation
        tx = np.random.uniform(-10, 10)
        ty = np.random.uniform(-10, 10)
        T = np.float32([[1, 0, tx], [0, 1, ty]])
        img = cv2.warpAffine(img, T, (w, h), borderMode=cv2.BORDER_REPLICATE)
        
        # Random Flip (Scoliosis shouldn't be horizontally flipped arbitrarily to maintain left/right clinical relevance, but we can do small noise)
        if np.random.rand() > 0.5:
            # Random brightness adjustment
            factor = np.random.uniform(0.8, 1.2)
            img = np.clip(img * factor, 0, 255).astype(np.uint8)
            
        # Resize to model inputs size 224x224
        img = cv2.resize(img, (224, 224))
        
        # Convert to Tensor (Normalize to 0-1)
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        
        return img_tensor, label

def train():
    samples_dir = "samples"
    print("Preparing dataset...")
    dataset = SpineAugmentedDataset(samples_dir, dataset_size=150)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    print("Initializing model...")
    model = SpineAttentionNet()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    print("Starting training (10 epochs on CPU)...")
    model.train()
    for epoch in range(10):
        total_loss = 0
        correct = 0
        for images, labels in dataloader:
            optimizer.zero_grad()
            probs, attn_map = model(images)
            loss = criterion(probs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * images.size(0)
            preds = torch.argmax(probs, dim=1)
            correct += (preds == labels).sum().item()
            
        epoch_loss = total_loss / len(dataset)
        epoch_acc = correct / len(dataset)
        print(f"Epoch {epoch+1}/10 - Loss: {epoch_loss:.4f} - Accuracy: {epoch_acc:.4f}")
        
    # Save the model state dict locally
    torch.save(model.state_dict(), "spine_model.pth")
    print("Model saved to spine_model.pth")
    
    # Export to ONNX
    print("Exporting model to ONNX format...")
    model.eval()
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
    train()
