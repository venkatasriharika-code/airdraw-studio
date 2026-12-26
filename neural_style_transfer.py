"""
neural_style_transfer.py
Real-time neural style transfer for artistic drawing effects.
Uses a lightweight transformer network for fast style application.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from torchvision import transforms


class TransformerNetwork(nn.Module):
    """
    Lightweight transformer network for real-time style transfer.
    Based on Johnson et al. "Perceptual Losses for Real-Time Style Transfer"
    """
    
    def __init__(self):
        super(TransformerNetwork, self).__init__()
        
        # Initial convolution layers
        self.conv1 = ConvLayer(3, 32, kernel_size=9, stride=1)
        self.in1 = nn.InstanceNorm2d(32, affine=True)
        self.conv2 = ConvLayer(32, 64, kernel_size=3, stride=2)
        self.in2 = nn.InstanceNorm2d(64, affine=True)
        self.conv3 = ConvLayer(64, 128, kernel_size=3, stride=2)
        self.in3 = nn.InstanceNorm2d(128, affine=True)
        
        # Residual blocks
        self.res1 = ResidualBlock(128)
        self.res2 = ResidualBlock(128)
        self.res3 = ResidualBlock(128)
        self.res4 = ResidualBlock(128)
        self.res5 = ResidualBlock(128)
        
        # Upsampling layers
        self.deconv1 = UpsampleConvLayer(128, 64, kernel_size=3, stride=1, upsample=2)
        self.in4 = nn.InstanceNorm2d(64, affine=True)
        self.deconv2 = UpsampleConvLayer(64, 32, kernel_size=3, stride=1, upsample=2)
        self.in5 = nn.InstanceNorm2d(32, affine=True)
        self.deconv3 = ConvLayer(32, 3, kernel_size=9, stride=1)
        
        # Non-linearity
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # Encoder
        out = self.relu(self.in1(self.conv1(x)))
        out = self.relu(self.in2(self.conv2(out)))
        out = self.relu(self.in3(self.conv3(out)))
        
        # Residual blocks
        out = self.res1(out)
        out = self.res2(out)
        out = self.res3(out)
        out = self.res4(out)
        out = self.res5(out)
        
        # Decoder
        out = self.relu(self.in4(self.deconv1(out)))
        out = self.relu(self.in5(self.deconv2(out)))
        out = self.deconv3(out)
        
        return out


class ConvLayer(nn.Module):
    """Basic convolutional layer with reflection padding."""
    
    def __init__(self, in_channels, out_channels, kernel_size, stride):
        super(ConvLayer, self).__init__()
        reflection_padding = kernel_size // 2
        self.reflection_pad = nn.ReflectionPad2d(reflection_padding)
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride)
        
    def forward(self, x):
        out = self.reflection_pad(x)
        out = self.conv2d(out)
        return out


class ResidualBlock(nn.Module):
    """Residual block with instance normalization."""
    
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = ConvLayer(channels, channels, kernel_size=3, stride=1)
        self.in1 = nn.InstanceNorm2d(channels, affine=True)
        self.conv2 = ConvLayer(channels, channels, kernel_size=3, stride=1)
        self.in2 = nn.InstanceNorm2d(channels, affine=True)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        residual = x
        out = self.relu(self.in1(self.conv1(x)))
        out = self.in2(self.conv2(out))
        out += residual
        return out


class UpsampleConvLayer(nn.Module):
    """Upsampling convolutional layer."""
    
    def __init__(self, in_channels, out_channels, kernel_size, stride, upsample=None):
        super(UpsampleConvLayer, self).__init__()
        self.upsample = upsample
        reflection_padding = kernel_size // 2
        self.reflection_pad = nn.ReflectionPad2d(reflection_padding)
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride)
        
    def forward(self, x):
        if self.upsample:
            x = F.interpolate(x, mode='nearest', scale_factor=self.upsample)
        out = self.reflection_pad(x)
        out = self.conv2d(out)
        return out


class VGGFeatureExtractor(nn.Module):
    """Pre-trained VGG19 for perceptual loss computation."""
    
    def __init__(self, requires_grad=False):
        super(VGGFeatureExtractor, self).__init__()
        vgg_pretrained_features = models.vgg19(pretrained=True).features
        self.slice1 = nn.Sequential()
        self.slice2 = nn.Sequential()
        self.slice3 = nn.Sequential()
        self.slice4 = nn.Sequential()
        
        for x in range(2):
            self.slice1.add_module(str(x), vgg_pretrained_features[x])
        for x in range(2, 7):
            self.slice2.add_module(str(x), vgg_pretrained_features[x])
        for x in range(7, 12):
            self.slice3.add_module(str(x), vgg_pretrained_features[x])
        for x in range(12, 21):
            self.slice4.add_module(str(x), vgg_pretrained_features[x])
            
        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False
                
    def forward(self, x):
        h = self.slice1(x)
        h_relu1_2 = h
        h = self.slice2(h)
        h_relu2_2 = h
        h = self.slice3(h)
        h_relu3_3 = h
        h = self.slice4(h)
        h_relu4_3 = h
        return [h_relu1_2, h_relu2_2, h_relu3_3, h_relu4_3]


class StyleTransferEngine:
    """Main engine for real-time neural style transfer."""
    
    def __init__(self, style_model_path=None, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.transformer = None
        self.preprocess = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.deprocess = transforms.Compose([
            transforms.Normalize(mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225], 
                               std=[1/0.229, 1/0.224, 1/0.225])
        ])
        
        if style_model_path:
            self.load_model(style_model_path)
        else:
            self.transformer = TransformerNetwork().to(self.device)
            
    def load_model(self, model_path):
        """Load trained style transfer model."""
        self.transformer = TransformerNetwork().to(self.device)
        self.transformer.load_state_dict(torch.load(model_path, map_location=self.device))
        self.transformer.eval()
        
    def save_model(self, model_path):
        """Save trained model."""
        if self.transformer:
            torch.save(self.transformer.state_dict(), model_path)
            
    def apply_style(self, image_bgr):
        """Apply neural style transfer to an image."""
        if self.transformer is None:
            return image_bgr
            
        # Preprocess
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_rgb = cv2.resize(image_rgb, (512, 512))
        image_tensor = self.preprocess(image_rgb).unsqueeze(0).to(self.device)
        
        # Apply style
        with torch.no_grad():
            styled_tensor = self.transformer(image_tensor)
            
        # Deprocess
        styled = styled_tensor.squeeze(0).cpu()
        styled = self.deprocess(styled)
        styled = (styled * 255).clamp(0, 255).byte().numpy()
        styled = cv2.cvtColor(styled, cv2.COLOR_RGB2BGR)
        
        return styled
        
    def train_step(self, content_batch, style_batch, optimizer, feature_extractor, 
                   content_weight=1.0, style_weight=10.0):
        """Single training step for style transfer."""
        self.transformer.train()
        
        # Move to device
        content = content_batch.to(self.device)
        style = style_batch.to(self.device)
        
        # Generate stylized content
        generated = self.transformer(content)
        
        # Extract features
        content_features = feature_extractor(content)
        style_features = feature_extractor(style)
        generated_features = feature_extractor(generated)
        
        # Content loss
        content_loss = 0
        for gf, cf in zip(generated_features, content_features):
            content_loss += F.mse_loss(gf, cf)
        content_loss *= content_weight
        
        # Style loss (Gram matrix)
        style_loss = 0
        for gf, sf in zip(generated_features, style_features):
            gram_generated = self.gram_matrix(gf)
            gram_style = self.gram_matrix(sf)
            style_loss += F.mse_loss(gram_generated, gram_style)
        style_loss *= style_weight
        
        # Total loss
        total_loss = content_loss + style_loss
        
        # Optimize
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        return total_loss.item(), content_loss.item(), style_loss.item()
        
    def gram_matrix(self, tensor):
        """Compute Gram matrix for style loss."""
        b, c, h, w = tensor.size()
        features = tensor.view(b * c, h * w)
        gram = torch.mm(features, features.t())
        return gram.div(b * c * h * w)


# Import torchvision models for VGG
try:
    from torchvision import models
except ImportError:
    print("Warning: torchvision not available. VGG feature extractor will not work.")
