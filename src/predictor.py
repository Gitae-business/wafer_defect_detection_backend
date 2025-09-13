import cv2
import torch
import numpy as np

from src.model import CNN

def _resize_map(origin_map, rows=300, cols=202):
    if origin_map.shape == (rows, cols):
        return origin_map
    return cv2.resize(origin_map, (cols, rows), interpolation=cv2.INTER_LINEAR)

class WaferPredictor:
    def __init__(self, model_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        checkpoint = torch.load(model_path, map_location=self.device)
        
        self.label_encoder = checkpoint['label_encoder']
        num_classes = len(self.label_encoder.classes_)
        
        self.model = CNN(num_classes=num_classes)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        print(f"Predictor initialized on device: {self.device}")

    def predict(self, wafer_map_image):
        if not isinstance(wafer_map_image, np.ndarray):
            wafer_map_image = np.array(wafer_map_image)

        resized_image = _resize_map(wafer_map_image)

        input_tensor = torch.FloatTensor(resized_image).unsqueeze(0).unsqueeze(0)
        input_tensor = input_tensor.to(self.device)

        with torch.no_grad():
            outputs = self.model(input_tensor)
            _, predicted_idx_tensor = torch.max(outputs, 1)
        
        predicted_idx = predicted_idx_tensor.cpu().item()
        predicted_label = self.label_encoder.inverse_transform([predicted_idx])
        
        return predicted_label[0]
