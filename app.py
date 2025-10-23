import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image

# Cache the model to prevent reinitialization
@st.cache_resource
def get_diffusion_app():
    return DiffusionApp()

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = np.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.time_mlp = nn.Linear(time_dim, out_channels)
        
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x, t):
        h = self.conv1(x)
        h = self.norm1(h)
        # Add time embedding
        time_emb = self.time_mlp(t)[:, :, None, None]
        h = h + time_emb
        h = nn.SiLU()(h)
        h = self.conv2(h)
        h = self.norm2(h)
        h = nn.SiLU()(h)
        return h + self.shortcut(x)

class BasicUNet(nn.Module):
    def __init__(self, time_dim=128):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_dim),
            nn.Linear(time_dim, time_dim * 2),
            nn.SiLU(),
            nn.Linear(time_dim * 2, time_dim)
        )

        # Initial conv
        self.init_conv = nn.Conv2d(3, 64, 3, padding=1)

        # Downsampling
        self.down1 = ResidualBlock(64, 128, time_dim)
        self.down2 = ResidualBlock(128, 256, time_dim)
        self.down3 = ResidualBlock(256, 256, time_dim)
        
        self.pool = nn.MaxPool2d(2)
        
        # Middle
        self.middle = ResidualBlock(256, 512, time_dim)
        
        # Upsampling
        self.up1 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.upblock1 = ResidualBlock(512, 256, time_dim)
        
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.upblock2 = ResidualBlock(256, 128, time_dim)
        
        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.upblock3 = ResidualBlock(128, 64, time_dim)
        
        # Final conv
        self.final_conv = nn.Conv2d(64, 3, 1)

    def forward(self, x, t):
        # Time embedding
        t = self.time_mlp(t)
        
        # Initial conv
        x = self.init_conv(x)
        
        # Downsample
        skip1 = x
        x = self.down1(x, t)
        x = self.pool(x)
        
        skip2 = x
        x = self.down2(x, t)
        x = self.pool(x)
        
        skip3 = x
        x = self.down3(x, t)
        x = self.pool(x)
        
        # Middle
        x = self.middle(x, t)
        
        # Upsample
        x = self.up1(x)
        x = torch.cat([x, skip3], dim=1)
        x = self.upblock1(x, t)
        
        x = self.up2(x)
        x = torch.cat([x, skip2], dim=1)
        x = self.upblock2(x, t)
        
        x = self.up3(x)
        x = torch.cat([x, skip1], dim=1)
        x = self.upblock3(x, t)
        
        return self.final_conv(x)

# Noise Scheduler with cosine schedule
class NoiseScheduler:
    def __init__(self, timesteps=1000):
        self.timesteps = timesteps
        
        # Cosine schedule
        betas = []
        for i in range(timesteps):
            t1 = i / timesteps
            t2 = (i + 1) / timesteps
            beta = min(1 - self.alpha_bar(t2) / self.alpha_bar(t1), 0.999)
            betas.append(beta)
        
        self.betas = torch.tensor(betas)
        self.alphas = 1.0 - self.betas
        self.alpha_cumprod = torch.cumprod(self.alphas, dim=0)
    
    def alpha_bar(self, t):
        return np.cos((t + 0.008) / 1.008 * np.pi / 2) ** 2
    
    def add_noise(self, x0, t):
        noise = torch.randn_like(x0)
        alpha_t = self.alpha_cumprod[t].reshape(-1, 1, 1, 1)
        return torch.sqrt(alpha_t) * x0 + torch.sqrt(1 - alpha_t) * noise, noise

class DiffusionApp:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.scheduler = NoiseScheduler()
        self.model = BasicUNet().to(self.device)
        # Convert model parameters to float32
        self.model = self.model.float()
        self.optimizer = optim.AdamW(self.model.parameters(), lr=1e-4)
        self.loss_fn = nn.MSELoss()
        # Convert scheduler tensors to float32
        self.scheduler.betas = self.scheduler.betas.float()
        self.scheduler.alphas = self.scheduler.alphas.float()
        self.scheduler.alpha_cumprod = self.scheduler.alpha_cumprod.float()

    def train_step(self, x0, t):
        # Ensure input tensors are correct types
        x0 = x0.float()
        t = t.long()  # Use long for indexing
        x_noisy, noise = self.scheduler.add_noise(x0, t)
        x_noisy, noise = x_noisy.to(self.device), noise.to(self.device)
        # Convert t to float for the model
        t_float = t.float()
        pred_noise = self.model(x_noisy, t_float.to(self.device))
        loss = self.loss_fn(pred_noise, noise)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()
    
    def sample(self, num_steps=100, temp=1.0):
        self.model.eval()
        x = torch.randn((1, 3, 32, 32), device=self.device, dtype=torch.float32) * temp
        
        for i in range(num_steps - 1, -1, -1):
            # Create both long and float versions of timestep
            t_long = torch.tensor([i], device=self.device, dtype=torch.long)
            t_float = torch.tensor([i], device=self.device, dtype=torch.float32)
            
            with torch.no_grad():
                noise_pred = self.model(x, t_float)
                alpha = self.scheduler.alphas[i]
                alpha_bar = self.scheduler.alpha_cumprod[i]
                beta = self.scheduler.betas[i]
                
                if i > 0:
                    noise = torch.randn_like(x, dtype=torch.float32) * temp
                else:
                    noise = 0
                
                x = 1 / torch.sqrt(alpha) * (x - ((1 - alpha) / torch.sqrt(1 - alpha_bar)) * noise_pred) + torch.sqrt(beta) * noise
        
        self.model.train()
        return x.squeeze().cpu().permute(1, 2, 0).numpy()

# UI with Streamlit
st.title('Diffusion Model Image Generation')
st.write('Upload an image to see it go through diffusion and reconstruction.')
uploaded_file = st.file_uploader('Choose an image...', type=['jpg', 'jpeg', 'png'])

if uploaded_file:
    # Read the image using PIL
    pil_image = Image.open(uploaded_file)
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # Normalize to [-1, 1]
    ])
    image = transform(pil_image).float()  # Ensure float32
    st.image(pil_image, caption='Original Image')

    app = get_diffusion_app()
    num_epochs = 20  # Increased epochs
    timesteps = 100
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    loss_chart = st.line_chart()
    preview_image = st.empty()
    
    total_steps = num_epochs * timesteps
    step_count = 0
    best_loss = float('inf')
    
    for epoch in range(num_epochs):
        epoch_losses = []
        for t in range(timesteps):
            # Convert timestep to tensor with long dtype
            t_tensor = torch.tensor([t], dtype=torch.long)
            loss = app.train_step(image.unsqueeze(0), t_tensor)
            epoch_losses.append(loss)
            step_count += 1
            
            # Update progress
            progress = step_count / total_steps
            progress_bar.progress(progress)
            status_text.text(f"Epoch {epoch+1}/{num_epochs}, Step {t+1}/{timesteps}, Loss: {loss:.4f}")
            loss_chart.add_rows([[loss]])
        
        avg_loss = sum(epoch_losses) / len(epoch_losses)
        st.write(f"Epoch {epoch+1} complete. Average loss: {avg_loss:.4f}")
        
        # Show preview of current progress every 5 epochs
        if (epoch + 1) % 5 == 0:
            with torch.no_grad():
                preview = app.sample(num_steps=50, temp=0.8)
                preview = (preview + 1) / 2  # Denormalize
                preview = np.clip(preview, 0, 1)
                preview_image.image(preview, caption=f'Preview after epoch {epoch+1}')
        
        # Save best model state
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = {
                'model': app.model.state_dict(),
                'optimizer': app.optimizer.state_dict(),
                'epoch': epoch,
                'loss': best_loss
            }

    st.write("Training complete. Generating final images using reverse diffusion...")
    
    # Show progressive generation with different temperature values
    st.write("Generating with different temperature values:")
    temps = [0.5, 0.8, 1.0, 1.2]
    cols = st.columns(len(temps))
    
    for i, temp in enumerate(temps):
        gen_image = app.sample(num_steps=100, temp=temp)
        # Denormalize and ensure [0, 1] range
        gen_image = (gen_image + 1) / 2
        gen_image = np.clip(gen_image, 0, 1)
        cols[i].image(gen_image, caption=f'Temperature: {temp}')
