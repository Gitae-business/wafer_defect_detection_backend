import gc
import cv2
import numpy as np
import pandas as pd
from sklearn.utils import resample
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import TensorDataset, DataLoader

def _get_value(inp):
    if isinstance(inp, np.ndarray):
        return _get_value(inp[0]) if len(inp) > 0 else 'none'
    return inp

def resize_map(origin_map, rows=300, cols=202):
    if origin_map.shape == (rows, cols):
        return origin_map
    return cv2.resize(origin_map, (cols, rows), interpolation=cv2.INTER_LINEAR)

def _load_raw_data(data_path):
    return pd.read_pickle(data_path)

def _clean_dataframe(df):
    df = df.drop(columns='waferIndex')
    
    df['trianTestLabel'] = df['trianTestLabel'].apply(_get_value)
    df['failureType'] = df['failureType'].apply(_get_value)
    
    df_cleaned = df[df['trianTestLabel'].isin(['Training', 'Test'])].copy()
    
    return df_cleaned

def _encode_labels(df):
    label_encoder = LabelEncoder()
    df['failureType_encoded'] = label_encoder.fit_transform(df['failureType'])
    return df, label_encoder

def _resize_maps_in_batches(df):
    batch_size = 1000
    num_batches = len(df) // batch_size + 1
    resized_maps = []
    
    for i in range(num_batches):
        batch = df['waferMap'][i * batch_size: (i + 1) * batch_size]
        resized_batch = batch.apply(lambda x: resize_map(np.array(x)))
        resized_maps.extend(resized_batch)
        gc.collect()
        
    df['resizedMap'] = resized_maps
    return df

def _balance_classes(df, n_samples_per_class=2000):
    balanced_dfs = []
    
    for class_name in df['failureType_encoded'].unique():
        class_df = df[df['failureType_encoded'] == class_name]
        if len(class_df) > n_samples_per_class:
            class_df = class_df.sample(n=n_samples_per_class, random_state=42)
        else:
            class_df = resample(class_df, n_samples=n_samples_per_class, random_state=42, replace=True)
        balanced_dfs.append(class_df)
        
    return pd.concat(balanced_dfs).sample(frac=1, random_state=42).reset_index(drop=True)

def _extract_features_and_labels(df):
    X = np.stack(df['resizedMap'].values)
    y = df['failureType_encoded'].values
    return X, y

def load_and_preprocess_data(data_path):
    df_raw = _load_raw_data(data_path)
    df_clean = _clean_dataframe(df_raw)
    
    df_encoded, label_encoder = _encode_labels(df_clean)
    df_resized = _resize_maps_in_batches(df_encoded)
    df_balanced = _balance_classes(df_resized)
    
    X, y = _extract_features_and_labels(df_balanced)
    
    return X, y, label_encoder

def get_data_loaders(X, y, batch_size=32):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train_tensor = torch.FloatTensor(X_train).unsqueeze(1)
    X_test_tensor = torch.FloatTensor(X_test).unsqueeze(1)
    
    y_train_tensor = torch.LongTensor(y_train)
    y_test_tensor = torch.LongTensor(y_test)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader