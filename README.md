# Diffusion Model from Scratch

A PyTorch implementation of a diffusion model with a Streamlit web interface. This project demonstrates the core concepts of diffusion models through a simple yet effective implementation.

## Overview

This project implements a denoising diffusion probabilistic model (DDPM) that can:
- Train on single images
- Generate new images through the reverse diffusion process
- Visualize the denoising process in real-time
- Allow control over the generation process through temperature settings

## Features

- **U-Net Architecture**:
  - Residual blocks with skip connections
  - Group normalization for better training stability
  - Proper downsampling and upsampling paths
  - Deep network with channels up to 512
  - Sinusoidal position embeddings for timesteps

- **Noise Scheduler**:
  - Cosine schedule for better noise distribution
  - Controlled sampling process with temperature parameter
  - Progressive denoising visualization

- **Training Process**:
  - Real-time loss visualization
  - Progress tracking with preview generations
  - Model state saving for best performing checkpoints
  - Multiple epoch training with averaged loss reporting

- **Web Interface**:
  - Easy-to-use Streamlit interface
  - Image upload capability
  - Live training progress visualization
  - Multiple sampling options with different temperatures

## Requirements

```
torch
torchvision
streamlit
pillow
numpy
matplotlib
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/diffusion-from-scratch.git
cd diffusion-from-scratch
```

2. Create and activate a virtual environment:
```bash
python -m venv diffusion-env
source diffusion-env/bin/activate  # On Windows: diffusion-env\Scripts\activate
```

3. Install dependencies:
```bash
pip install torch torchvision streamlit pillow numpy matplotlib
```

## Usage

1. Start the Streamlit app:
```bash
streamlit run app.py
```

2. Upload an image through the web interface
3. Watch the training progress and loss visualization
4. See the progressive generation of images with different temperature settings

## Implementation Details

### Model Architecture

The U-Net model consists of:
- Initial convolution layer
- 3 downsampling blocks with residual connections
- Middle block for feature processing
- 3 upsampling blocks with skip connections
- Final convolution layer for image generation

### Time Embeddings

We use sinusoidal position embeddings for the timesteps:
- Converts scalar timesteps to high-dimensional embeddings
- Allows the model to understand the denoising process at different steps
- Implemented through positional encoding similar to the Transformer architecture

### Training Process

The training loop:
1. Adds noise to the input image according to the scheduler
2. Predicts the noise using the U-Net
3. Calculates MSE loss between predicted and actual noise
4. Updates model parameters using AdamW optimizer
5. Shows progress and generates preview images

### Sampling Process

The reverse diffusion process:
1. Starts from random noise
2. Progressively denoises the image
3. Uses temperature parameter to control randomness
4. Shows intermediate steps of the denoising process

## Development Journey

This project went through several iterations of improvements:
1. Initial basic implementation with simple U-Net
2. Addition of proper time embeddings
3. Implementation of residual blocks
4. Improvement of the noise scheduler
5. Addition of temperature control
6. Enhancement of the training visualization

## Future Improvements

Possible enhancements:
- Implementation of attention layers
- Support for batch training
- More sophisticated architectures
- Additional conditioning options
- Better sampling strategies
- Model checkpointing and loading

## Acknowledgments

This implementation is inspired by:
- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- [Understanding Diffusion Models](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) 

Thanks for Claude and GPT for helping me with the implementation. Big one.