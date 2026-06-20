import torch
import torch.nn as nn
import numpy as np
import cv2

class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class UNetRoadExtractor(nn.Module):
    """
    A standard UNet architecture adapted for binary road segmentation.
    """
    def __init__(self, n_channels=3, n_classes=1):
        super(UNetRoadExtractor, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.up1 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.up_conv1 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.up_conv2 = DoubleConv(128, 64)
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        
        x = self.up1(x3)
        # Pad if necessary
        diffY = x2.size()[2] - x.size()[2]
        diffX = x2.size()[3] - x.size()[3]
        x = nn.functional.pad(x, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x], dim=1)
        x = self.up_conv1(x)

        x = self.up2(x)
        diffY = x1.size()[2] - x.size()[2]
        diffX = x1.size()[3] - x.size()[3]
        x = nn.functional.pad(x, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x1, x], dim=1)
        x = self.up_conv2(x)
        
        logits = self.outc(x)
        return torch.sigmoid(logits)


class RoadExtractorPipeline:
    def __init__(self, model_path=None, use_mock=True):
        self.use_mock = use_mock
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        if not self.use_mock:
            self.model = UNetRoadExtractor(n_channels=3, n_classes=1)
            if model_path:
                try:
                    self.model.load_state_dict(torch.load(model_path, map_location=self.device))
                except Exception as e:
                    print(f"Failed to load model from {model_path}: {e}")
            self.model.to(self.device)
            self.model.eval()
            print(f"Loaded PyTorch UNet model on {self.device}")
        else:
            print("Using MOCK Road Extractor (Image Processing fallback)")

    def extract_roads(self, image: np.ndarray) -> np.ndarray:
        """
        Extracts roads from an RGB image.
        Returns a binary numpy array (0 or 255) of the same (H, W) dimensions.
        """
        if self.use_mock:
            # Fallback mock: just use simple color thresholding or edge detection
            # to simulate road extraction for testing the pipeline end-to-end.
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            # Blur and detect edges as a proxy for roads
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blurred, 50, 150)
            
            # Dilate edges to create continuous "road" segments
            kernel = np.ones((5,5), np.uint8)
            dilated = cv2.dilate(edges, kernel, iterations=2)
            
            # Return binary mask
            _, mask = cv2.threshold(dilated, 127, 255, cv2.THRESH_BINARY)
            return mask
            
        else:
            # Prepare image for PyTorch
            # Convert HWC to CHW
            img_chw = image.transpose((2, 0, 1))
            # Normalize to 0-1
            img_tensor = torch.from_numpy(img_chw).float() / 255.0
            # Add batch dimension
            img_tensor = img_tensor.unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                output = self.model(img_tensor)
                
            # Convert back to numpy mask
            pred = output.squeeze().cpu().numpy()
            mask = (pred > 0.5).astype(np.uint8) * 255
            return mask
