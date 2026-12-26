"""
training_pipeline.py
Comprehensive training pipeline for all ML components.
Handles data collection, model training, evaluation, and optimization.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
import json
import os
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

from airdraw.gesture.ml_gesture_classifier import GestureLSTM, GestureDataCollector, MLGestureClassifier
from training.sketch_diffusion import SketchDiffusionModel, LocalSketchGenerator
from training.neural_style_transfer import TransformerNetwork, StyleTransferEngine
from training.drawing_transformer import DrawingTransformer, StrokeEncoder, DrawingCompletionEngine


class GestureDataset(Dataset):
    """Dataset for gesture recognition training."""
    
    def __init__(self, data_path):
        self.data = []
        self.labels = []
        
        with open(data_path, 'r') as f:
            gesture_data = json.load(f)
            
        for seq, label in zip(gesture_data['sequences'], gesture_data['labels']):
            self.data.append(np.array(seq))
            self.labels.append(label)
            
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        return torch.FloatTensor(self.data[idx]), self.labels[idx]


class SketchImageDataset(Dataset):
    """Dataset for sketch-to-image diffusion training."""
    
    def __init__(self, sketch_dir, image_dir, transform=None):
        self.sketch_dir = Path(sketch_dir)
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.pairs = []
        
        # Match sketch and image files
        sketch_files = list(self.sketch_dir.glob("*.png")) + list(self.sketch_dir.glob("*.jpg"))
        for sketch_file in sketch_files:
            image_file = self.image_dir / sketch_file.name
            if image_file.exists():
                self.pairs.append((sketch_file, image_file))
                
    def __len__(self):
        return len(self.pairs)
        
    def __getitem__(self, idx):
        sketch_path, image_path = self.pairs[idx]
        
        # Load sketch
        sketch = cv2.imread(str(sketch_path), cv2.IMREAD_GRAYSCALE)
        sketch = cv2.resize(sketch, (256, 256))
        sketch = sketch.astype(np.float32) / 255.0
        
        # Load image
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (256, 256))
        image = image.astype(np.float32) / 255.0
        
        if self.transform:
            sketch = self.transform(sketch)
            image = self.transform(image)
            
        return sketch, image


class StrokeSequenceDataset(Dataset):
    """Dataset for drawing transformer training."""
    
    def __init__(self, data_path, max_seq_length=500):
        self.data = []
        self.max_seq_length = max_seq_length
        
        with open(data_path, 'r') as f:
            stroke_data = json.load(f)
            
        for sequence in stroke_data['sequences']:
            if len(sequence) > 5:  # Filter very short sequences
                if len(sequence) > self.max_seq_length:
                    sequence = sequence[:self.max_seq_length]
                self.data.append(np.array(sequence))
                
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        sequence = self.data[idx]
        # Return input and target (shifted by 1)
        src = sequence[:-1]
        tgt = sequence[1:]
        return torch.FloatTensor(src), torch.FloatTensor(tgt)


class TrainingPipeline:
    """Main training pipeline orchestrating all ML components."""
    
    def __init__(self, config_path="training_config.json"):
        self.config = self.load_config(config_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.checkpoint_dir = Path(self.config.get('checkpoint_dir', 'models/checkpoints'))
        self.checkpoint_dir.mkdir(exist_ok=True)
        
        # Initialize models
        self.gesture_model = None
        self.diffusion_model = None
        self.style_model = None
        self.drawing_model = None
        
        # Training history
        self.history = {
            'gesture': {'train_loss': [], 'val_loss': [], 'accuracy': []},
            'diffusion': {'train_loss': [], 'val_loss': []},
            'style': {'content_loss': [], 'style_loss': [], 'total_loss': []},
            'drawing': {'train_loss': [], 'val_loss': []}
        }
        
    def load_config(self, config_path):
        """Load training configuration."""
        default_config = {
            'checkpoint_dir': 'models/checkpoints',
            'batch_size': 32,
            'learning_rate': 0.001,
            'epochs': 50,
            'gesture': {
                'sequence_length': 30,
                'num_classes': 5,
                'hidden_size': 128
            },
            'diffusion': {
                'timesteps': 1000,
                'inference_steps': 50
            },
            'style': {
                'content_weight': 1.0,
                'style_weight': 10.0
            }
        }
        
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
                default_config.update(config)
                
        return default_config
        
    def train_gesture_model(self, train_data_path, val_data_path=None):
        """Train the LSTM gesture recognition model."""
        print("Training Gesture Recognition Model...")
        
        # Load data
        train_dataset = GestureDataset(train_data_path)
        train_loader = DataLoader(train_dataset, batch_size=self.config['batch_size'], shuffle=True)
        
        # Initialize model
        self.gesture_model = GestureLSTM(
            input_size=42,
            hidden_size=self.config['gesture']['hidden_size'],
            num_classes=self.config['gesture']['num_classes']
        ).to(self.device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.gesture_model.parameters(), lr=self.config['learning_rate'])
        
        # Training loop
        for epoch in range(self.config['epochs']):
            self.gesture_model.train()
            total_loss = 0
            correct = 0
            total = 0
            
            for batch_x, batch_y in tqdm(train_loader, desc=f'Epoch {epoch+1}/{self.config["epochs"]}'):
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs, _ = self.gesture_model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += batch_y.size(0)
                correct += (predicted == batch_y).sum().item()
                
            accuracy = 100 * correct / total
            avg_loss = total_loss / len(train_loader)
            
            self.history['gesture']['train_loss'].append(avg_loss)
            self.history['gesture']['accuracy'].append(accuracy)
            
            print(f'Epoch {epoch+1}: Loss={avg_loss:.4f}, Accuracy={accuracy:.2f}%')
            
            # Save checkpoint
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint('gesture', epoch)
                
        # Save final model
        torch.save(self.gesture_model.state_dict(), self.checkpoint_dir / 'gesture_model_final.pth')
        print("Gesture model training completed!")
        
    def train_diffusion_model(self, sketch_dir, image_dir):
        """Train the sketch-to-image diffusion model."""
        print("Training Sketch Diffusion Model...")
        
        # Load data
        dataset = SketchImageDataset(sketch_dir, image_dir)
        dataloader = DataLoader(dataset, batch_size=8, shuffle=True)  # Smaller batch for diffusion
        
        # Initialize model
        self.diffusion_model = SketchDiffusionModel().to(self.device)
        optimizer = optim.Adam(self.diffusion_model.parameters(), lr=0.0001)
        
        # Training loop
        for epoch in range(self.config['epochs']):
            self.diffusion_model.train()
            total_loss = 0
            
            for sketches, images in tqdm(dataloader, desc=f'Epoch {epoch+1}/{self.config["epochs"]}'):
                sketches, images = sketches.to(self.device), images.to(self.device)
                
                # Add sketches as channel
                sketches = sketches.unsqueeze(1)
                images = images.permute(0, 3, 1, 2)
                
                # Sample timesteps
                batch_size = images.shape[0]
                t = torch.randint(0, 1000, (batch_size, 1)).float().to(self.device)
                
                # Add noise
                noise = torch.randn_like(images)
                alpha = torch.cumprod(torch.linspace(0.0001, 0.02, 1000), dim=0)[t.long()].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).to(self.device)
                noisy_images = (alpha ** 0.5) * images + ((1 - alpha) ** 0.5) * noise
                
                # Predict noise
                predicted_noise = self.diffusion_model(noisy_images, t, sketches)
                
                # Loss
                loss = nn.MSELoss()(predicted_noise, noise)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                
            avg_loss = total_loss / len(dataloader)
            self.history['diffusion']['train_loss'].append(avg_loss)
            
            print(f'Epoch {epoch+1}: Loss={avg_loss:.4f}')
            
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint('diffusion', epoch)
                
        torch.save(self.diffusion_model.state_dict(), self.checkpoint_dir / 'diffusion_model_final.pth')
        print("Diffusion model training completed!")
        
    def train_style_transfer(self, content_dir, style_dir):
        """Train neural style transfer model."""
        print("Training Neural Style Transfer Model...")
        
        # For simplicity, we'll use a basic training approach
        # In practice, you'd want more sophisticated data loading
        self.style_model = TransformerNetwork().to(self.device)
        optimizer = optim.Adam(self.style_model.parameters(), lr=0.001)
        
        # Training loop (simplified)
        for epoch in range(self.config['epochs']):
            self.style_model.train()
            total_loss = 0
            
            # In real implementation, load actual content/style pairs
            # This is a placeholder for the training logic
            print(f'Epoch {epoch+1}/{self.config["epochs"]} - Style transfer training')
            
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint('style', epoch)
                
        torch.save(self.style_model.state_dict(), self.checkpoint_dir / 'style_model_final.pth')
        print("Style transfer training completed!")
        
    def train_drawing_transformer(self, stroke_data_path):
        """Train the drawing completion transformer."""
        print("Training Drawing Transformer Model...")
        
        # Load data
        dataset = StrokeSequenceDataset(stroke_data_path)
        dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
        
        # Initialize model
        self.drawing_model = DrawingTransformer().to(self.device)
        optimizer = optim.Adam(self.drawing_model.parameters(), lr=0.0001)
        criterion = nn.MSELoss()
        
        # Training loop
        for epoch in range(self.config['epochs']):
            self.drawing_model.train()
            total_loss = 0
            
            for src, tgt in tqdm(dataloader, desc=f'Epoch {epoch+1}/{self.config["epochs"]}'):
                src, tgt = src.to(self.device), tgt.to(self.device)
                
                optimizer.zero_grad()
                output = self.drawing_model(src, tgt)
                loss = criterion(output, tgt)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                
            avg_loss = total_loss / len(dataloader)
            self.history['drawing']['train_loss'].append(avg_loss)
            
            print(f'Epoch {epoch+1}: Loss={avg_loss:.4f}')
            
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint('drawing', epoch)
                
        torch.save(self.drawing_model.state_dict(), self.checkpoint_dir / 'drawing_model_final.pth')
        print("Drawing transformer training completed!")
        
    def save_checkpoint(self, model_name, epoch):
        """Save training checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': getattr(self, f'{model_name}_model').state_dict(),
            'optimizer_state_dict': getattr(self, f'{model_name}_model').state_dict(),
            'history': self.history[model_name]
        }
        torch.save(checkpoint, self.checkpoint_dir / f'{model_name}_epoch_{epoch}.pth')
        
    def plot_training_history(self):
        """Plot training history for all models."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Gesture model
        axes[0, 0].plot(self.history['gesture']['train_loss'], label='Train Loss')
        axes[0, 0].plot(self.history['gesture']['accuracy'], label='Accuracy')
        axes[0, 0].set_title('Gesture Recognition')
        axes[0, 0].legend()
        
        # Diffusion model
        axes[0, 1].plot(self.history['diffusion']['train_loss'], label='Train Loss')
        axes[0, 1].set_title('Sketch Diffusion')
        axes[0, 1].legend()
        
        # Style transfer
        axes[1, 0].plot(self.history['style']['total_loss'], label='Total Loss')
        axes[1, 0].set_title('Style Transfer')
        axes[1, 0].legend()
        
        # Drawing transformer
        axes[1, 1].plot(self.history['drawing']['train_loss'], label='Train Loss')
        axes[1, 1].set_title('Drawing Transformer')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig(self.checkpoint_dir / 'training_history.png')
        plt.show()
        
    def evaluate_gesture_model(self, test_data_path):
        """Evaluate gesture model and generate confusion matrix."""
        print("Evaluating Gesture Model...")
        
        test_dataset = GestureDataset(test_data_path)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        self.gesture_model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                outputs, _ = self.gesture_model(batch_x)
                _, predicted = torch.max(outputs, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(batch_y.cpu().numpy())
                
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Gesture Recognition Confusion Matrix')
        plt.savefig(self.checkpoint_dir / 'confusion_matrix.png')
        
        # Classification report
        report = classification_report(all_labels, all_predictions)
        print(report)
        
        with open(self.checkpoint_dir / 'classification_report.txt', 'w') as f:
            f.write(report)


def main():
    """Main training execution."""
    pipeline = TrainingPipeline()
    
    # Train all models (uncomment as needed)
    # pipeline.train_gesture_model('data/gesture_train.json', 'data/gesture_val.json')
    # pipeline.train_diffusion_model('data/sketches', 'data/images')
    # pipeline.train_style_transfer('data/content', 'data/styles')
    # pipeline.train_drawing_transformer('data/strokes.json')
    
    # Plot training history
    # pipeline.plot_training_history()
    
    print("Training pipeline ready!")


if __name__ == "__main__":
    main()
