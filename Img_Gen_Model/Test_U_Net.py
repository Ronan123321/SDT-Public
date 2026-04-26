import torch
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import torch.nn.functional as F
import torch.nn as nn

class ConditionalUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, cond_channels=1):
        super(ConditionalUNet, self).__init__()
        
        self.encoder1 = self._block(in_channels + cond_channels, 64)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder2 = self._block(64, 128)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder3 = self._block(128, 256)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.up1 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.decoder1 = self._block(256, 128)  # 256 because of concatenation
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.decoder2 = self._block(128, 64)  # 128 because of concatenation
        self.decoder3 = nn.Conv2d(64, out_channels, kernel_size=1)
        
        self.mask_decoder = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, kernel_size=1) 
        )
        
    def _block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x, cond):
        x = torch.cat([x, cond], dim=1)
        
        e1 = self.encoder1(x)  
        p1 = self.pool1(e1)    
        e2 = self.encoder2(p1)  
        p2 = self.pool2(e2)    
        e3 = self.encoder3(p2)  
        p3 = self.pool3(e3)     
        mask = self.mask_decoder(p3)
        
        d1 = self.up1(p3)      
        
        if d1.size()[2:] != e2.size()[2:]:
            d1 = F.interpolate(d1, size=e2.size()[2:], mode='bilinear', align_corners=True)
        
        d1 = torch.cat([d1, e2], dim=1)  
        d1 = self.decoder1(d1)  
        
        d2 = self.up2(d1)      
        
        if d2.size()[2:] != e1.size()[2:]:
            d2 = F.interpolate(d2, size=e1.size()[2:], mode='bilinear', align_corners=True)
        
        d2 = torch.cat([d2, e1], dim=1)
        d2 = self.decoder2(d2) 
        
        output_image = F.interpolate(d2, size=(256, 256), mode='bilinear', align_corners=True)
        output_image = self.decoder3(output_image) 
        
        return output_image, mask

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = ConditionalUNet(in_channels=3, out_channels=3, cond_channels=1)
model.load_state_dict(torch.load("Img_Gen_Model/unet_trained.pth", map_location=device))
model = model.to(device)
model.eval()  

def test_single_image(image_path, mask_path, target_path=None):
    """
    Loads a test image, its corresponding mask, runs the model, and visualizes the results.
    Optionally, a target image can be provided for comparison.
    """
    image = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")
    
    image_tensor = transform(image).unsqueeze(0).to(device)  
    mask_tensor = transform(mask).unsqueeze(0).to(device)    
    
    with torch.no_grad():
        generated_image, predicted_mask = model(image_tensor, mask_tensor)
    
    generated_image_np = generated_image.squeeze(0).cpu().permute(1, 2, 0).clamp(0, 1).numpy()
    predicted_mask_np = predicted_mask.squeeze(0).cpu().permute(1, 2, 0).clamp(0, 1).numpy()
    
    fig, ax = plt.subplots(1, 4, figsize=(20, 5))
    
   
    ax[0].imshow(image)
    ax[0].set_title("Input Image")
    ax[0].axis("off")
    ax[1].imshow(mask, cmap="gray")
    ax[1].set_title("Input Mask")
    ax[1].axis("off")
    ax[2].imshow(generated_image_np)
    ax[2].set_title("Generated Image")
    ax[2].axis("off")
    ax[3].imshow(predicted_mask_np, cmap="gray")
    ax[3].set_title("Predicted Mask")
    ax[3].axis("off")
    
    plt.show()
    
    if target_path is not None:
        target = Image.open(target_path).convert("RGB")
        fig, ax = plt.subplots(1, 2, figsize=(10, 5))
        ax[0].imshow(target)
        ax[0].set_title("Target Image")
        ax[0].axis("off")
        ax[1].imshow(generated_image_np)
        ax[1].set_title("Generated Image")
        ax[1].axis("off")
        
        plt.show()

test_single_image(
    image_path="Diffusion_Testing\images\image_1742103032.png",
    mask_path="Diffusion_Testing\masks\image_1742103032.png",
    target_path="Diffusion_Testing\images\image_1742103032.png" 
)