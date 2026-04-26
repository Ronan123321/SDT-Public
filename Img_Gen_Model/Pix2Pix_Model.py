import torch
import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Generator, self).__init__()
        
        self.model = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )
    
    def forward(self, x):
        return self.model(x)

class Discriminator(nn.Module):
    def __init__(self, in_channels):
        super(Discriminator, self).__init__()
        
        self.model = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 1, kernel_size=4, stride=1, padding=1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.model(x)


generator = Generator(in_channels=3, out_channels=3)
discriminator = Discriminator(in_channels=6)  # input image + generated image


input_image = torch.randn(1, 3, 256, 256)  
condition_mask = torch.randn(1, 3, 256, 256)  

# make image
generated_image = generator(condition_mask)
print(generated_image.shape)  # expected (1, 3, 256, 256)

# discriminator output
discriminator_input = torch.cat([condition_mask, generated_image], dim=1)
discriminator_output = discriminator(discriminator_input)
print(discriminator_output.shape)  # expected (1, 1, 30, 30)

# los:
criterion_GAN = nn.BCELoss()
criterion_L1 = nn.L1Loss()


optimizer_G = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

# traing loop
for epoch in range(num_epochs):
    for real_images, condition_masks in dataloader:
        # generate fake images
        fake_images = generator(condition_masks)
        
        
        optimizer_D.zero_grad()
        real_labels = torch.ones(real_images.size(0), 1, 30, 30)  
        fake_labels = torch.zeros(real_images.size(0), 1, 30, 30)
        
        # real loss
        real_loss = criterion_GAN(discriminator(torch.cat([condition_masks, real_images], dim=1)), real_labels)
        
        # fake loss
        fake_loss = criterion_GAN(discriminator(torch.cat([condition_masks, fake_images.detach()], dim=1)), fake_labels)
        
        d_loss = (real_loss + fake_loss) / 2
        d_loss.backward()
        optimizer_D.step()
        
        # train Generator
        optimizer_G.zero_grad()
        g_loss_GAN = criterion_GAN(discriminator(torch.cat([condition_masks, fake_images], dim=1)), real_labels)
        g_loss_L1 = criterion_L1(fake_images, real_images)
        g_loss = g_loss_GAN + 100 * g_loss_L1  # weight for L1 loss
        g_loss.backward()
        optimizer_G.step()
    
    print(f"Epoch [{epoch}/{num_epochs}] Loss D: {d_loss.item()}, Loss G: {g_loss.item()}")