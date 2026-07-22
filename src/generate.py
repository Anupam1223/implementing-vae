import torch
import yaml
import os
import matplotlib.pyplot as plt
from model import VAE
from data_loader import test_loader
import torch.nn.functional as F

def get_project_root():
    """Gets the absolute path to the project root, regardless of where the script is run."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(script_dir)

def load_config():
    config_path = os.path.join(get_project_root(), "config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def plot_reconstructions(model, device, conditional_dim, num_images=5):
    """Takes real images and their labels, encodes them, decodes them, and plots them."""
    # 1. Grab both data AND labels now
    data, labels = next(iter(test_loader))
    data = data.to(device)
    labels = labels.to(device)
    
    # Flatten the data for the Linear layers
    data_flattened = data.view(-1, 784)
    
    # 2. Create the conditional embedding
    c_embedd = F.one_hot(labels, num_classes=conditional_dim).float()
    
    # Run inference (no gradients needed)
    with torch.no_grad():
        # 3. Pass both data and condition into the model
        reconstructed_logits, _, _ = model(data_flattened, c_embedd)
        reconstructed_probs = torch.sigmoid(reconstructed_logits)
    
    # Reshape back to 28x28 images
    original_images = data.view(-1, 28, 28).cpu().numpy()
    reconstructed_images = reconstructed_probs.view(-1, 28, 28).cpu().numpy()
    labels = labels.cpu().numpy()
    
    # Plotting
    fig, axes = plt.subplots(2, num_images, figsize=(15, 6))
    for i in range(num_images):
        # Top row: Original
        axes[0, i].imshow(original_images[i], cmap='gray')
        axes[0, i].set_title(f"Original: {labels[i]}")
        axes[0, i].axis('off')
        
        # Bottom row: Reconstructed by CVAE
        axes[1, i].imshow(reconstructed_images[i], cmap='gray')
        axes[1, i].set_title(f"Reconstructed: {labels[i]}")
        axes[1, i].axis('off')
        
    plt.tight_layout()
    plt.show()

def generate_from_prior(model, latent_dim, conditional_dim, device, num_samples=10):
    """Samples from the latent space and generates SPECIFIC targeted images."""
    print(f"Generating {num_samples} new conditional images from the latent space...")
    
    with torch.no_grad():
        # 1. Sample latent vectors from the standard normal distribution
        z_samples = torch.randn(num_samples, latent_dim).to(device)

        # 2. CREATE CONDITIONS: Let's explicitly generate digits 0 through 9!
        # If num_samples is 10, this creates a tensor: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        target_labels = torch.arange(num_samples).to(device) % conditional_dim
        
        # One-hot encode our target labels
        c_embedd = F.one_hot(target_labels, num_classes=conditional_dim).float()

        # 3. Decode the noise WITH the condition
        generated_logits = model.decoder(z_samples, c_embedd)
        generated_images = torch.sigmoid(generated_logits)

    # Reshape for plotting
    generated_images = generated_images.view(-1, 28, 28).cpu().numpy()
    target_labels = target_labels.cpu().numpy()

    # Plotting
    fig, axes = plt.subplots(1, num_samples, figsize=(15, 3))
    for i in range(num_samples):
        axes[i].imshow(generated_images[i], cmap='gray')
        # Title shows which digit we ASKED the model to generate
        axes[i].set_title(f"Target: {target_labels[i]}") 
        axes[i].axis('off')
        
    plt.suptitle("Generated Samples conditioned on Specific Labels", fontsize=16)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    config = load_config()
    
    input_dim = config["model"]["input_dim"]
    hidden_dim = config["model"]["hidden_dim"]
    latent_dim = config["model"]["latent_dim"]
    conditional_dim = config["model"]["conditional_dim"] # Grab this from config
    device = config["training"]["device"]
    checkpoint_path = config["training"]["checkpoint_path"]
    
    absolute_checkpoint_path = os.path.join(get_project_root(), checkpoint_path)
    
    # 1. Initialize the CVAE (Added conditional_dim here!)
    print("Initializing CVAE model architecture...")
    model = VAE(input_dim, hidden_dim, latent_dim, conditional_dim).to(device)
    
    # 2. Load the saved weights into the model
    print(f"Loading weights from {absolute_checkpoint_path}...")
    model.load_state_dict(torch.load(absolute_checkpoint_path, map_location=device, weights_only=True))
    
    # 3. Set the model to evaluation mode 
    model.eval()
    print("Model loaded and ready for inference! Generating visualizations...")
    
    # 4. Run the prediction/visualization (Pass conditional_dim)
    plot_reconstructions(model, device, conditional_dim)
    
    # 5. Generate brand new samples conditionally! (Pass conditional_dim)
    generate_from_prior(model, latent_dim, conditional_dim, device)