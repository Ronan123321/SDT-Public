from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torch.nn.functional as F
from torch.optim import Adam
from PIL import Image
import torch.nn as nn
import torch
import os

class PathwayDataset(Dataset):
    def __init__(self, image_dir, mask_dir, target_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.target_dir = target_dir
        self.transform = transform
        self.image_files = os.listdir(image_dir)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image_path = os.path.join(self.image_dir, self.image_files[idx])
        image = Image.open(image_path).convert("RGB")
        
        mask_path = os.path.join(self.mask_dir, self.image_files[idx])
        mask = Image.open(mask_path).convert("L")  # Grayscale mask
        
        target_path = os.path.join(self.target_dir, self.image_files[idx])
        target = Image.open(target_path).convert("RGB")
        
        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)
            target = self.transform(target)
        
        return image, mask, target

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])

dataset = PathwayDataset(
    image_dir="Diffusion_Testing\Images",
    mask_dir="Diffusion_Testing\Masks",
    target_dir="Diffusion_Testing\Images",
    transform=transform
)

dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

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
        
        # encoder
        e1 = self.encoder1(x) 
        p1 = self.pool1(e1)   
        
        e2 = self.encoder2(p1)  
        p2 = self.pool2(e2)    
        
        e3 = self.encoder3(p2)  
        p3 = self.pool3(e3)    
        
        # mask prediction 
        mask = self.mask_decoder(p3)
        
        # decoder
        d1 = self.up1(p3)       
        
        # make sure d1 and e2 have same dimensions
        if d1.size()[2:] != e2.size()[2:]:
            d1 = F.interpolate(d1, size=e2.size()[2:], mode='bilinear', align_corners=True)
        
        d1 = torch.cat([d1, e2], dim=1)  # concatenate with e2
        d1 = self.decoder1(d1)  
        
        d2 = self.up2(d1)       
        
        # ensure d2 and e1 have same dimensions
        if d2.size()[2:] != e1.size()[2:]:
            d2 = F.interpolate(d2, size=e1.size()[2:], mode='bilinear', align_corners=True)
        
        d2 = torch.cat([d2, e1], dim=1)  #concatenate with e1
        d2 = self.decoder2(d2)  
        
        # finally resize back to original dimensions
        output_image = F.interpolate(d2, size=(256, 256), mode='bilinear', align_corners=True)
        output_image = self.decoder3(output_image)  # output size: (batch, out_channels, H, W)
        
        return output_image, mask

def training_loop(num_epochs = 50):

    for epoch in range(num_epochs):
        for i, (images, masks, targets) in enumerate(dataloader):
            # gpu pref
            images = images.to(device)
            masks = masks.to(device)
            targets = targets.to(device)
            
            # zero the gradients
            optimizer.zero_grad()
            
            generated_images, predicted_masks = model(images, masks)
            
            predicted_masks_upsampled = F.interpolate(
                predicted_masks, size=masks.shape[2:], mode="bilinear", align_corners=False
            )
            
            rec_loss = reconstruction_loss(generated_images, targets)
            msk_loss = mask_loss(predicted_masks_upsampled, masks)
            total_loss = rec_loss + msk_loss  
            
            total_loss.backward()
            optimizer.step()
            
            if i % 10 == 0:
                print(
                    f"Epoch [{epoch+1}/{num_epochs}], "
                    f"Batch [{i+1}/{len(dataloader)}], "
                    f"Reconstruction Loss: {rec_loss.item():.4f}, "
                    f"Mask Loss: {msk_loss.item():.4f}, "
                    f"Total Loss: {total_loss.item():.4f}"
                )
        
        # save incase of crash
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), f"unet_epoch_{epoch+1}.pth")


model = ConditionalUNet()
input_image = torch.randn(1, 3, 256, 256)
condition_mask = torch.randn(1, 1, 256, 256)
output_image, output_mask = model(input_image, condition_mask)
print(output_image.shape, output_mask.shape)  #(1, 3, 256, 256) and (1, 1, 32, 32)

reconstruction_loss = nn.L1Loss()

mask_loss = nn.BCEWithLogitsLoss()

model = ConditionalUNet(in_channels=3, out_channels=3, cond_channels=1)

if os.path.exists("Img_Gen_Model/unet_trained.pth"):
   print("Model found. Loading Now...")
   model.load_state_dict(torch.load("Img_Gen_Model/unet_trained.pth"))
else:
   print("No exisiting model found. A new one will be saved upon training completion")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

optimizer = Adam(model.parameters(), lr=0.0002, betas=(0.5, 0.999))

training_loop(5)

torch.save(model.state_dict(), "Img_Gen_Model/unet_trained.pth")