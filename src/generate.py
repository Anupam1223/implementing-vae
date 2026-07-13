import torch
import yaml
import os
import matplotlib.pyplot as plt
from model import VAE
from data_loader import test_loader

def get_project_root():
    """Gets the absolute path to the project root, regardless of where the script is run."""
    # __file__ gets the path of predict.py. We go up one level to 'src', then up again to the root.
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(script_dir)

def load_config():
    config_path = os.path.join(get_project_root(), "config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def plot_reconstructions(model, device, num_images=5):
    """Takes real images, encodes them, decodes them, and plots them side-by-side."""
    # Get a single batch of test data
    data, _ = next(iter(test_loader))
    data = data.to(device)
    
    # Flatten the data for the Linear layers
    data_flattened = data.view(-1, 784)
    
    # Run inference (no gradients needed)
    with torch.no_grad():
        reconstructed_logits, _, _ = model(data_flattened)
        # Convert logits back to probabilities [0, 1] for visualizing pixels
        reconstructed_probs = torch.sigmoid(reconstructed_logits)
    
    # Reshape back to 28x28 images
    original_images = data.view(-1, 28, 28).cpu().numpy()
    reconstructed_images = reconstructed_probs.view(-1, 28, 28).cpu().numpy()
    
    # Plotting
    fig, axes = plt.subplots(2, num_images, figsize=(15, 6))
    for i in range(num_images):
        # Top row: Original
        axes[0, i].imshow(original_images[i], cmap='gray')
        axes[0, i].set_title("Original")
        axes[0, i].axis('off')
        
        # Bottom row: Reconstructed by VAE
        axes[1, i].imshow(reconstructed_images[i], cmap='gray')
        axes[1, i].set_title("Reconstructed")
        axes[1, i].axis('off')
        
    plt.tight_layout()
    plt.show()

def generate_from_prior(model, latent_dim, device, num_samples=10):
    """Samples from the latent space prior N(0, I) and generates new images."""
    print(f"Generating {num_samples} new images from the latent space...")
    
    with torch.no_grad():
        # Sample latent vectors from the standard normal distribution N(0, I)
        z_samples = torch.randn(num_samples, latent_dim).to(device)

        # Decode the noise to generate images
        generated_logits = model.decoder(z_samples)
        generated_images = torch.sigmoid(generated_logits)

    # Reshape for plotting
    generated_images = generated_images.view(-1, 28, 28).cpu().numpy()

    # Plotting
    fig, axes = plt.subplots(1, num_samples, figsize=(15, 3))
    for i in range(num_samples):
        axes[i].imshow(generated_images[i], cmap='gray')
        axes[i].axis('off')
        
    plt.suptitle("Generated Samples from Prior", fontsize=16)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    config = load_config()
    
    input_dim = config["model"]["input_dim"]
    hidden_dim = config["model"]["hidden_dim"]
    latent_dim = config["model"]["latent_dim"]
    device = config["training"]["device"]
    checkpoint_path = config["training"]["checkpoint_path"]
    
    # Make the checkpoint path absolute so it doesn't break if run from inside the src/ folder
    absolute_checkpoint_path = os.path.join(get_project_root(), checkpoint_path)
    
    # 1. Initialize the exact same model architecture
    print("Initializing model architecture...")
    model = VAE(input_dim, hidden_dim, latent_dim).to(device)
    
    # 2. Load the saved weights into the model
    print(f"Loading weights from {absolute_checkpoint_path}...")
    model.load_state_dict(torch.load(absolute_checkpoint_path, map_location=device, weights_only=True))
    
    # 3. Set the model to evaluation mode 
    # (Crucial: This disables things like Dropout or BatchNorm during inference)
    model.eval()
    print("Model loaded and ready for inference! Generating visualizations...")
    
    # 4. Run the prediction/visualization
    plot_reconstructions(model, device)
    
    # 5. Generate brand new samples from random noise!
    generate_from_prior(model, latent_dim, device)