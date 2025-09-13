import os
import sys
import boto3
import torch
import numpy as np
import uvicorn
from io import BytesIO
from typing import List
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.model import CNN
from src.predictor import _resize_map

load_dotenv()
app = FastAPI()

failure_types = ['Center', 'Donut', 'Edge-Loc', 'Edge-Ring', 'Loc', 'Near-full', 'Random', 'Scratch', 'none']

class WaferMap(BaseModel):
    waferMap: List[List[float]]

def load_model_from_s3_in_memory(bucket_name, file_key):
    s3 = boto3.client('s3')
    buffer = BytesIO()
    
    try:
        s3.download_fileobj(bucket_name, file_key, buffer)
        buffer.seek(0)

        loaded_data = torch.load(
            buffer, 
            map_location=torch.device('cpu'),
            weights_only=False
        )
        return loaded_data
        
    except Exception as e:
        # print(f"S3에서 모델을 불러오는 데 오류가 발생했습니다: {e}")
        return None

S3_BUCKET_NAME = os.environ.get('S3_MODEL_BUCKET', 'bucket-name')
S3_MODEL_KEY = os.environ.get('S3_MODEL_KEY', 'models/model.pth')

model = CNN(num_classes=len(failure_types))
loaded_data = load_model_from_s3_in_memory(S3_BUCKET_NAME, S3_MODEL_KEY)

if loaded_data and 'model_state_dict' in loaded_data:
    model.load_state_dict(loaded_data['model_state_dict'])
    model.eval()
else:
    raise RuntimeError("모델을 로드하지 못했습니다. 애플리케이션을 종료합니다.")

@app.post("/predict")
async def predict(request_data: WaferMap):
    try:
        wafer_map = np.array(request_data.waferMap)
        
        resized_image = _resize_map(wafer_map)
        image_tensor = torch.FloatTensor(resized_image).unsqueeze(0).unsqueeze(0)
        
        with torch.no_grad():
            outputs = model(image_tensor)
            _, predicted = torch.max(outputs, 1)
        
        predicted_class = failure_types[predicted.item()]
        
        return {"predicted_class": predicted_class}

    except Exception as e:
        return {"error": str(e)}, 500

if __name__ == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=8000)
