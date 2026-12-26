"""
train_sketch_classifier.py
Trains a CNN model to classify sketches into categories using the QuickDraw dataset.
This demonstrates ML training on real-world data for object recognition.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import cv2
from airdraw.recognition.sketch_classifier import SketchCNN

CHECKPOINT_PATH = Path('models/checkpoints/sketch_classifier_best.pth')
RANDOM_SEED = 1729

class SketchDataset(Dataset):
    """Dataset for loading QuickDraw sketch data."""
    
    def __init__(self, data_dir, split='train', train_ratio=0.8):
        self.data_dir = Path(data_dir)
        self.split = split
        self.samples = []
        self.labels = []
        self.label_map = {}
        
        # Load all categories
        category_files = sorted(list(self.data_dir.glob("*.npy")))
        
        for idx, npy_file in enumerate(category_files):
            category = npy_file.stem
            self.label_map[category] = idx
            
            data = np.load(npy_file)
            
            # Split into train/val
            num_samples = len(data)
            split_idx = int(num_samples * train_ratio)
            
            if split == 'train':
                data = data[:split_idx]
            else:
                data = data[split_idx:]
            
            for sample in data:
                self.samples.append(sample)
                self.labels.append(idx)
        
        self.samples = np.asarray(self.samples)
        self.labels = np.array(self.labels)
        
        print(f"{split.capitalize()} set: {len(self.samples)} samples, {len(self.label_map)} categories")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        # Reshape from (784,) to (1, 28, 28)
        image = self.samples[idx].reshape(28, 28).astype(np.float32) / 255.0
        if self.split == 'train':
            # Small affine changes add drawing-position and stroke-size
            # variation without changing the object or flipping its meaning.
            angle = float(np.random.uniform(-10.0, 10.0))
            scale = float(np.random.uniform(0.9, 1.1))
            tx, ty = np.random.uniform(-2.0, 2.0, size=2)
            matrix = cv2.getRotationMatrix2D((13.5, 13.5), angle, scale)
            matrix[0, 2] += tx
            matrix[1, 2] += ty
            image = cv2.warpAffine(
                image, matrix, (28, 28), flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
            )
        image = torch.from_numpy(image).unsqueeze(0)  # Add channel dimension
        
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return image, label

def train_model(model, train_loader, val_loader, label_map,
                num_epochs=80, device='cpu', resume=True):
    """Train the sketch classification model with improved training."""
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)
    
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    
    best_val_acc = 0.0
    start_epoch = 0
    stale_epochs = 0
    early_stopping_patience = 12
    if resume and CHECKPOINT_PATH.exists():
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
        checkpoint_state = checkpoint.get('model_state_dict', checkpoint)
        saved_classes = checkpoint_state.get('fc4.bias')
        saved_label_map = checkpoint.get('label_map')
        label_map_matches = not saved_label_map or saved_label_map == label_map
        if (saved_classes is not None and saved_classes.shape[0] == len(label_map)
                and label_map_matches):
            model.load_state_dict(checkpoint_state)
            best_val_acc = float(checkpoint.get('val_acc', 0.0))
            start_epoch = int(checkpoint.get('epoch', -1)) + 1
            saved_optimizer = checkpoint.get('optimizer_state_dict')
            optimizer_compatible = bool(saved_optimizer)
            if optimizer_compatible:
                saved_groups = saved_optimizer.get('param_groups', [])
                saved_states = saved_optimizer.get('state', {})
                current_params = list(model.parameters())
                saved_param_ids = [pid for group in saved_groups for pid in group.get('params', [])]
                optimizer_compatible = len(saved_param_ids) == len(current_params)
                if optimizer_compatible:
                    for param, param_id in zip(current_params, saved_param_ids):
                        state = saved_states.get(param_id, {})
                        moment = state.get('exp_avg')
                        if moment is not None and moment.shape != param.shape:
                            optimizer_compatible = False
                            break
            if optimizer_compatible:
                optimizer.load_state_dict(saved_optimizer)
                if checkpoint.get('scheduler_state_dict'):
                    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            else:
                print("Saved optimizer state is incompatible with this model layout; keeping model weights and restarting Adam state.")
            print(f"Resuming from epoch {start_epoch + 1}; saved best validation accuracy: {best_val_acc:.2f}%")
        else:
            print("Existing checkpoint labels do not match dataset; starting fresh.")
    
    print(f"\nTraining on {device}...")
    print("=" * 50)
    
    for epoch in range(start_epoch, num_epochs):
        # Training
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        train_loss = running_loss / len(train_loader)
        train_acc = 100 * correct / total
        
        # Validation
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        val_loss = val_loss / len(val_loader)
        val_acc = 100 * correct / total
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Step the scheduler before saving so its state resumes consistently.
        scheduler.step(val_acc)
        
        # Save best model with checkpointing
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            stale_epochs = 0
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_acc': val_acc,
                'label_map': label_map,
                'num_classes': len(label_map),
            }
            temp_path = CHECKPOINT_PATH.with_suffix('.pth.tmp')
            torch.save(checkpoint, temp_path)
            temp_path.replace(CHECKPOINT_PATH)
            print(f"  → Saved best model (val_acc: {val_acc:.2f}%)")
        else:
            stale_epochs += 1
            if stale_epochs >= early_stopping_patience:
                print(f"Stopping early after {stale_epochs} epochs without validation improvement.")
                break

    if start_epoch >= num_epochs:
        print(f"Checkpoint already reached configured epoch limit ({num_epochs}); no training needed.")

    # Keep inference and the final checkpoint on the best validation weights.
    if CHECKPOINT_PATH.exists():
        best_checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(best_checkpoint['model_state_dict'])
    
    return train_losses, val_losses, train_accs, val_accs

def evaluate_model(model, test_loader, label_map, device='cpu'):
    """Evaluate model and generate metrics."""
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Classification report
    print("\n" + "=" * 50)
    print("CLASSIFICATION REPORT")
    print("=" * 50)
    
    target_names = list(label_map.keys())
    print(classification_report(all_labels, all_preds, target_names=target_names))
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('evaluation_results/confusion_matrix.png')
    plt.close()
    
    print("✓ Confusion matrix saved to evaluation_results/confusion_matrix.png")
    
    return cm

def plot_training_curves(train_losses, val_losses, train_accs, val_accs):
    """Plot training curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss curves
    ax1.plot(train_losses, label='Train Loss')
    ax1.plot(val_losses, label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    
    # Accuracy curves
    ax2.plot(train_accs, label='Train Accuracy')
    ax2.plot(val_accs, label='Val Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('evaluation_results/training_curves.png')
    plt.close()
    
    print("✓ Training curves saved to evaluation_results/training_curves.png")

def main():
    # Create directories
    Path('models/checkpoints').mkdir(exist_ok=True)
    Path('evaluation_results').mkdir(exist_ok=True)
    
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)

    # Load datasets
    print("Loading datasets...")
    train_dataset = SketchDataset('data/quickdraw', split='train')
    val_dataset = SketchDataset('data/quickdraw', split='val')
    
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, generator=generator)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # Create model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SketchCNN(num_classes=len(train_dataset.label_map)).to(device)
    
    print(f"\nModel architecture:")
    print(model)
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train model
    train_losses, val_losses, train_accs, val_accs = train_model(
        model, train_loader, val_loader, train_dataset.label_map,
        num_epochs=80, device=device
    )
    
    # Save final model with checkpointing
    best_checkpoint = torch.load(CHECKPOINT_PATH, map_location='cpu') if CHECKPOINT_PATH.exists() else {}
    torch.save({
        'model_state_dict': model.state_dict(),
        'label_map': train_dataset.label_map,
        'num_classes': len(train_dataset.label_map),
        'val_acc': best_checkpoint.get('val_acc'),
    }, 'models/checkpoints/sketch_classifier_final.pth')
    
    print("\n✓ Model saved to models/checkpoints/sketch_classifier_final.pth")
    print("✓ Label map included in model checkpoint")
    
    # Evaluate model
    evaluate_model(model, val_loader, train_dataset.label_map, device)
    
    # Plot training curves
    plot_training_curves(train_losses, val_losses, train_accs, val_accs)
    
    print("\n" + "=" * 50)
    print("TRAINING COMPLETE")
    print("=" * 50)
    if val_accs:
        print(f"Final validation accuracy this run: {val_accs[-1]:.2f}%")
    if best_checkpoint.get('val_acc') is not None:
        print(f"Best saved validation accuracy: {best_checkpoint['val_acc']:.2f}%")
    print("\nNext: Integrate model into main application")

if __name__ == "__main__":
    main()
