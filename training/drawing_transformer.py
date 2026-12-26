"""
drawing_transformer.py
Transformer-based drawing completion and prediction model.
Predicts next strokes and suggests completions using attention mechanisms.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import deque
import math


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer input sequences."""
    
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class DrawingTransformer(nn.Module):
    """
    Transformer model for stroke sequence prediction and completion.
    Uses encoder-decoder architecture with attention mechanisms.
    """
    
    def __init__(self, input_dim=4, d_model=256, nhead=8, num_layers=6, 
                 dim_feedforward=1024, dropout=0.1, max_seq_len=1000):
        super(DrawingTransformer, self).__init__()
        
        self.input_dim = input_dim  # x, y, pen_state, pressure
        self.d_model = d_model
        
        # Input embedding
        self.input_embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_seq_len)
        
        # Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # Decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers)
        
        # Output layers
        self.output_projection = nn.Linear(d_model, input_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        """
        src: source sequence (partial drawing)
        tgt: target sequence (for teacher forcing during training)
        """
        # Embed and add positional encoding
        src_embedded = self.pos_encoder(self.input_embedding(src))
        tgt_embedded = self.pos_encoder(self.input_embedding(tgt))
        
        # Encode
        memory = self.transformer_encoder(src_embedded, src_mask)
        
        # Decode
        output = self.transformer_decoder(tgt_embedded, memory, tgt_mask, src_mask)
        output = self.dropout(output)
        
        # Project to output space
        output = self.output_projection(output)
        
        return output
        
    def generate(self, src, max_length=100, temperature=1.0):
        """
        Generate drawing completion from partial input.
        """
        self.eval()
        device = next(self.parameters()).device
        
        src_embedded = self.pos_encoder(self.input_embedding(src))
        memory = self.transformer_encoder(src_embedded)
        
        # Start with last point from source
        tgt = src[:, -1:, :].clone()
        generated = []
        
        with torch.no_grad():
            for _ in range(max_length):
                tgt_embedded = self.pos_encoder(self.input_embedding(tgt))
                output = self.transformer_decoder(tgt_embedded, memory)
                output = self.output_projection(output)
                
                # Sample next point
                next_point = output[:, -1:, :]
                if temperature > 0:
                    next_point = next_point / temperature
                generated.append(next_point)
                
                # Append to target for next iteration
                tgt = torch.cat([tgt, next_point], dim=1)
                
        return torch.cat(generated, dim=1)


class StrokeEncoder:
    """Encodes drawing strokes into transformer-compatible format."""
    
    def __init__(self, canvas_size=512):
        self.canvas_size = canvas_size
        
    def encode_stroke(self, stroke_points):
        """
        Convert stroke points to transformer input format.
        Returns array of [x, y, pen_state, pressure] for each point.
        """
        if not stroke_points:
            return np.array([])
            
        encoded = []
        for i, (x, y) in enumerate(stroke_points):
            # Normalize coordinates
            norm_x = x / self.canvas_size
            norm_y = y / self.canvas_size
            
            # Pen state (1 for drawing, 0 for lift)
            pen_state = 1.0
            
            # Pressure (simulated from stroke speed)
            pressure = 1.0
            if i > 0:
                prev_x, prev_y = stroke_points[i-1]
                distance = math.sqrt((x - prev_x)**2 + (y - prev_y)**2)
                pressure = min(1.0, distance / 50.0)  # Faster = lighter
                
            encoded.append([norm_x, norm_y, pen_state, pressure])
            
        return np.array(encoded)
        
    def encode_canvas(self, strokes):
        """Encode entire canvas with multiple strokes."""
        all_points = []
        for stroke in strokes:
            stroke_encoded = self.encode_stroke(stroke)
            if len(stroke_encoded) > 0:
                # Add pen lift between strokes
                if all_points:
                    last_point = all_points[-1].copy()
                    last_point[2] = 0.0  # Pen lift
                    all_points.append(last_point)
                all_points.extend(stroke_encoded.tolist())
                
        return np.array(all_points)
        
    def decode_to_points(self, encoded_sequence):
        """Convert encoded sequence back to point coordinates."""
        points = []
        for point in encoded_sequence:
            if point[2] == 1.0:  # Pen down
                x = int(point[0] * self.canvas_size)
                y = int(point[1] * self.canvas_size)
                points.append((x, y))
        return points


class DrawingCompletionEngine:
    """Main engine for AI-powered drawing completion and suggestions."""
    
    def __init__(self, model_path=None, device='cuda', max_seq_length=500):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.max_seq_length = max_seq_length
        self.encoder = StrokeEncoder()
        self.model = None
        
        if model_path:
            self.load_model(model_path)
        else:
            self.model = DrawingTransformer().to(self.device)
            
    def load_model(self, model_path):
        """Load trained transformer model."""
        self.model = DrawingTransformer().to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        
    def save_model(self, model_path):
        """Save trained model."""
        if self.model:
            torch.save(self.model.state_dict(), model_path)
            
    def predict_completion(self, current_strokes, num_predictions=20):
        """
        Predict likely completions for the current drawing.
        Returns predicted stroke points.
        """
        if self.model is None:
            return []
            
        # Encode current drawing
        encoded = self.encoder.encode_canvas(current_strokes)
        if len(encoded) == 0:
            return []
            
        # Truncate if too long
        if len(encoded) > self.max_seq_length:
            encoded = encoded[-self.max_seq_length:]
            
        # Prepare input tensor
        src = torch.FloatTensor(encoded).unsqueeze(0).to(self.device)
        
        # Generate completion
        with torch.no_grad():
            completion = self.model.generate(src, max_length=num_predictions)
            
        # Decode to points
        completion_np = completion.squeeze(0).cpu().numpy()
        predicted_points = self.encoder.decode_to_points(completion_np)
        
        return predicted_points
        
    def get_suggestions(self, current_stroke, context_strokes, num_suggestions=3):
        """
        Get multiple drawing suggestions based on current context.
        """
        if self.model is None:
            return []
            
        # Combine current stroke with context
        all_strokes = context_strokes + [current_stroke]
        encoded = self.encoder.encode_canvas(all_strokes)
        
        if len(encoded) == 0:
            return []
            
        src = torch.FloatTensor(encoded).unsqueeze(0).to(self.device)
        
        suggestions = []
        for _ in range(num_suggestions):
            with torch.no_grad():
                completion = self.model.generate(src, max_length=15)
            completion_np = completion.squeeze(0).cpu().numpy()
            points = self.encoder.decode_to_points(completion_np)
            suggestions.append(points)
            
        return suggestions
        
    def train_step(self, stroke_sequences, optimizer, criterion):
        """
        Single training step on stroke sequences.
        stroke_sequences: list of complete stroke sequences
        """
        self.model.train()
        
        batch_losses = []
        
        for sequence in stroke_sequences:
            if len(sequence) < 10:  # Skip very short sequences
                continue
                
            # Prepare input and target
            seq_len = min(len(sequence), self.max_seq_length)
            src = sequence[:seq_len-1]
            tgt = sequence[1:seq_len]
            
            src_tensor = torch.FloatTensor(src).unsqueeze(0).to(self.device)
            tgt_tensor = torch.FloatTensor(tgt).unsqueeze(0).to(self.device)
            
            # Forward pass
            output = self.model(src_tensor, tgt_tensor)
            
            # Compute loss
            loss = criterion(output, tgt_tensor)
            
            # Optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            batch_losses.append(loss.item())
            
        return np.mean(batch_losses) if batch_losses else 0.0


class AdaptiveLearningSystem:
    """
    Adaptive learning system that personalizes to user drawing style.
    Implements online learning and user preference adaptation.
    """
    
    def __init__(self, base_model, learning_rate=0.0001):
        self.base_model = base_model
        self.user_adaptations = {}
        self.learning_rate = learning_rate
        self.user_data_buffer = {}
        
    def register_user(self, user_id):
        """Register a new user for personalized learning."""
        if user_id not in self.user_adaptations:
            # Create a copy of the base model for this user
            self.user_adaptations[user_id] = DrawingTransformer()
            self.user_adaptations[user_id].load_state_dict(self.base_model.state_dict())
            self.user_data_buffer[user_id] = deque(maxlen=100)
            
    def add_user_data(self, user_id, stroke_sequence):
        """Add drawing data from a specific user."""
        if user_id in self.user_data_buffer:
            self.user_data_buffer[user_id].append(stroke_sequence)
            
    def adapt_to_user(self, user_id, epochs=5):
        """Fine-tune the model for a specific user's style."""
        if user_id not in self.user_adaptations:
            return
            
        user_model = self.user_adaptations[user_id]
        user_data = list(self.user_data_buffer[user_id])
        
        if len(user_data) < 5:
            return
            
        optimizer = torch.optim.Adam(user_model.parameters(), lr=self.learning_rate)
        criterion = nn.MSELoss()
        
        user_model.train()
        for epoch in range(epochs):
            total_loss = 0
            for sequence in user_data:
                if len(sequence) < 5:
                    continue
                    
                seq_len = min(len(sequence), 500)
                src = sequence[:seq_len-1]
                tgt = sequence[1:seq_len]
                
                src_tensor = torch.FloatTensor(src).unsqueeze(0)
                tgt_tensor = torch.FloatTensor(tgt).unsqueeze(0)
                
                output = user_model(src_tensor, tgt_tensor)
                loss = criterion(output, tgt_tensor)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                
            print(f"User {user_id} adaptation epoch {epoch}: {total_loss/len(user_data):.4f}")
            
        user_model.eval()
        
    def get_user_model(self, user_id):
        """Get the personalized model for a specific user."""
        return self.user_adaptations.get(user_id, self.base_model)
