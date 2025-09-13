import os
import sys
import pandas as pd
from sklearn.metrics import f1_score

import torch
import torch.nn as nn
import torch.optim as optim

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config import *
from src.data_loader import load_and_preprocess_data, get_data_loaders
from src.model import CNN
from src.earlystopping import EarlyStopping
from src.visualization import save_training_plot, save_roc_curve_plot

def train_epoch(model, train_loader, criterion, optimizer, device, epoch, num_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for i, (inputs, labels) in enumerate(train_loader):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        print(f'\rEpoch {epoch}/{num_epochs} [Batch {i+1}/{len(train_loader)}] | Loss: {loss.item():.4f} | Acc: {100. * correct / total:.2f}%', end='')

    return running_loss / len(train_loader), 100. * correct / total

def validate(model, val_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = 100. * correct / total
    loss = running_loss / len(val_loader)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    return loss, acc, f1

if __name__ == "__main__":
    set_seed(SEED)

    X, y, label_encoder = load_and_preprocess_data(DATA_PATH)
    train_loader, val_loader = get_data_loaders(X, y, batch_size=BATCH_SIZE)
    
    del X, y

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    num_classes = len(label_encoder.classes_)
    print('Num of classes :', num_classes)
    model = CNN(num_classes=num_classes).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    early_stopper = EarlyStopping(patience=EARLY_STOP_PATIENCE, verbose=True, path=MODEL_SAVE_PATH)

    history = []
    print("\nStarting training...")
    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, epoch, NUM_EPOCHS)
        
        print(f'\r{' ' * 120}\r', end='')

        val_loss, val_acc, val_f1 = validate(model, val_loader, criterion, device)
        
        print(f'Epoch {epoch}/{NUM_EPOCHS} | Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%, F1: {val_f1:.4f}')
        
        history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'val_f1': val_f1
        })

        early_stopper(val_f1, model)
        if early_stopper.early_stop:
            print("Early stopping triggered")
            break

    print("\nTraining completed!")

    model.load_state_dict(torch.load(MODEL_SAVE_PATH))

    final_val_loss, final_val_acc, final_val_f1 = validate(model, val_loader, criterion, device)
    print(f"Best Model Validation -> Loss: {final_val_loss:.4f}, Acc: {final_val_acc:.2f}%, F1: {final_val_f1:.4f}")

    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)

    torch.save({
        'model_state_dict': model.state_dict(),
        'label_encoder': label_encoder
    }, MODEL_SAVE_PATH)

    print(f"Best model and label encoder saved to {MODEL_SAVE_PATH}")

    history_df = pd.DataFrame(history)
    save_training_plot(history_df, LOG_SAVE_PATH)
    save_roc_curve_plot(model, val_loader, device, label_encoder, ROC_SAVE_PATH)