# Diffusion Model from Scratch — PyTorch + Streamlit Implementation

This repository contains a minimal yet complete implementation of a **Diffusion Model** (Denoising Diffusion Probabilistic Model, DDPM) built entirely from scratch using **PyTorch**. It includes a lightweight **U-Net architecture**, a **cosine noise schedule**, and an interactive **Streamlit web interface** to visualize diffusion and image reconstruction.

---

## Repository Structure

```
sawaipratap/diffusion-from-scratch/
│
├── app.py             # Full diffusion model and Streamlit app
├── README.md          # Project documentation
└── requirements.txt   # Python dependencies
```

---

## Overview

Diffusion models are a class of generative models that learn to reverse a gradual noising process. Starting from pure noise, they iteratively denoise to reconstruct coherent images. This repository demonstrates the complete diffusion process including:

- Forward (noising) process  
- Reverse (denoising) process  
- Cosine noise schedule  
- Residual U-Net backbone  
- Training and sampling visualization via Streamlit  

---

## Features

- End-to-end diffusion process simulation  
- U-Net-based denoising network  
- Sinusoidal positional time embeddings  
- Cosine-based beta schedule (improves stability)  
- Streamlit app for interactive visualization  
- Supports CUDA acceleration  
- Progressive image preview during training  
- Configurable temperature for sampling diversity  

---

## Model Architecture

### 1. **SinusoidalPositionEmbeddings**
Implements time-step embeddings as proposed in *Denoising Diffusion Probabilistic Models (Ho et al., 2020)*. These embeddings encode timestep information in a smooth, periodic fashion.

### 2. **ResidualBlock**
Performs convolutional operations with residual connections and time embeddings added to the activations. Includes Group Normalization and SiLU activation for stable training.

### 3. **BasicUNet**
A compact U-Net architecture built for 32×32 RGB images. It includes downsampling, middle, and upsampling blocks. Each block uses `ResidualBlock` and skip connections to preserve spatial information.

### 4. **NoiseScheduler**
Implements the forward noising process and computes noise coefficients (`betas`, `alphas`, and cumulative products) using a **cosine schedule**.  
The function `add_noise()` applies noise to clean images for training.

### 5. **DiffusionApp**
The central class encapsulating the model, optimizer, scheduler, and training logic.  
It provides:
- `train_step()` → trains the model for a single diffusion timestep  
- `sample()` → performs reverse diffusion to generate new images  

### 6. **Streamlit Interface**
A full front-end for image upload, training visualization, loss curves, and real-time generation previews at different temperatures.

---

## How It Works

1. **Upload an image** through the Streamlit interface.  
2. The model **adds noise** progressively across multiple timesteps.  
3. It trains a U-Net to predict this noise from the noisy image.  
4. Once trained, the model **reverses the diffusion process** to generate new images from random noise.  
5. The generated samples can be viewed with different temperature parameters to control diversity.

---

## Run Instructions

### Step 1: Install Dependencies
Create a Python environment and install the required libraries:

```bash
pip install -r requirements.txt
```

### Step 2: Run the Streamlit App
```bash
streamlit run app.py
```

Then open the URL shown in your terminal (usually `http://localhost:8501`) to interact with the model.

---

## Training Parameters

| Parameter | Description | Default |
|------------|-------------|----------|
| `timesteps` | Number of diffusion steps | 1000 |
| `num_epochs` | Training epochs | 20 |
| `image_size` | Input image resolution | 32×32 |
| `learning_rate` | Learning rate (AdamW) | 1e-4 |
| `beta_schedule` | Cosine noise schedule | Yes |
| `temperature` | Sampling diversity factor | 0.5 – 1.2 |

---

## Example Workflow

1. **Upload an Image**  
   Supported formats: `.jpg`, `.jpeg`, `.png`

2. **Training Phase**  
   The model trains over multiple epochs, progressively adding and denoising the image.  
   - A live loss chart is displayed.  
   - The app periodically previews generated images during training.

3. **Sampling Phase**  
   After training, images are generated using different temperature values.  
   Higher temperatures yield more diverse but noisier results.

---

## Code Highlights

### Training Step
```python
def train_step(self, x0, t):
    x0 = x0.float()
    t = t.long()
    x_noisy, noise = self.scheduler.add_noise(x0, t)
    pred_noise = self.model(x_noisy, t.float())
    loss = self.loss_fn(pred_noise, noise)
    self.optimizer.zero_grad()
    loss.backward()
    self.optimizer.step()
    return loss.item()
```

### Sampling (Reverse Diffusion)
```python
def sample(self, num_steps=100, temp=1.0):
    x = torch.randn((1, 3, 32, 32), device=self.device) * temp
    for i in range(num_steps - 1, -1, -1):
        noise_pred = self.model(x, torch.tensor([i], device=self.device, dtype=torch.float32))
        # reverse diffusion update
    return x.squeeze().cpu().permute(1, 2, 0).numpy()
```

---

## Implementation Notes

- Uses **cosine noise schedule** for smoother transitions.  
- Time embeddings are integrated into each residual block.  
- U-Net designed for simplicity and clarity, not efficiency.  
- Supports training and inference on both CPU and GPU.  
- Streamlit interface dynamically updates loss and preview images.

---

## References

1. Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models.*  
   [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)
2. Nichol, A., & Dhariwal, P. (2021). *Improved Denoising Diffusion Probabilistic Models.*  
   [arXiv:2102.09672](https://arxiv.org/abs/2102.09672)
3. PyTorch Documentation – [torch.nn](https://pytorch.org/docs/stable/nn.html)
4. Streamlit Documentation – [streamlit.io](https://streamlit.io)

---

## Author

**Sawai Pratap Khatri**  
Engineering Undergrad | AI/ML Developer | Cybersecurity Specialist  
Focus: Diffusion models, generative modeling, and deep learning architecture design.

---

## License

This project is distributed under the MIT License.  
You are free to use and modify the code for research or educational purposes.

