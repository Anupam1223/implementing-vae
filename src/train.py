import yaml
from model import VAE
from model import loss_function
import torch.optim as optim
import wandb
from data_loader import train_loader
import torch
import os

def get_project_root():
    """Gets the absolute path to the project root, regardless of where the script is run."""
    # __file__ gets the path of predict.py. We go up one level to 'src', then up again to the root.
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(script_dir)

def load_config():
    config_path = os.path.join(get_project_root(), "config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

wandb.init(
    project="implementing-vae",
    config=load_config()
)

run_config = wandb.config

latent_dim = run_config["model"]["latent_dim"]
batch_size = run_config["training"]["batch_size"]
learning_rate = run_config["training"]["learning_rate"]
input_dim = run_config["model"]["input_dim"]
hidden_dim = run_config["model"]["hidden_dim"]
epochs = run_config["training"]["epochs"]
device = run_config["training"]["device"]
conditional_dim = run_config["model"]["conditional_dim"]  # Number of classes for conditional VAE

train_losses = []
recon_losses = []
kld_losses = []

model = VAE(input_dim=input_dim, hidden_dim=hidden_dim, latent_dim=latent_dim, conditional_dim=conditional_dim).to(device)
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

for epoch in range(epochs):
    epoch_loss = 0
    epoch_recon_loss = 0
    epoch_kld_loss = 0

    for batch_idx, (data, labels) in enumerate(train_loader):
        # 1. Prepare Inputs
        data = data.view(-1, input_dim).to(device)
        
        # 2. Prepare Condition (c_embedd)
        # Convert scalar labels (e.g., '5') into one-hot vectors (e.g., [0,0,0,0,0,1,0,0,0,0])
        c_embedd = torch.nn.functional.one_hot(labels, num_classes=conditional_dim).float().to(device)
        
        # 3. Forward Pass with Condition
        x_reconstructed_logits, mu, log_var = model(data, c_embedd)
        
        # Loss calculation remains exactly the same!
        loss = loss_function(x_reconstructed_logits, data, mu, log_var)

        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Accumulate losses for logging
        epoch_loss += loss.item()

        # We calculate these just for nice W&B logging
        recon_loss = model.reconstruction_loss(x_reconstructed_logits, data)
        kld_loss = model.kl_divergence(mu, log_var)
        epoch_recon_loss += recon_loss.item()
        epoch_kld_loss += kld_loss.item()

    # Log epoch losses to W&B
    avg_loss = epoch_loss / len(train_loader.dataset)
    avg_recon = epoch_recon_loss / len(train_loader.dataset)
    avg_kld = epoch_kld_loss / len(train_loader.dataset)
    
    print(f"Epoch [{epoch+1}/{epochs}] | Loss: {avg_loss:.4f} | Recon: {avg_recon:.4f} | KLD: {avg_kld:.4f}")
    
    wandb.log({
        "epoch": epoch,
        "loss": avg_loss,
        "reconstruction_loss": avg_recon,
        "kl_divergence": avg_kld
    })

# --- NEW: SAVE THE MODEL ---
if run_config["training"].get("save_model", False):
    checkpoint_dir = run_config["training"]["checkpoint_dir"]
    os.makedirs(checkpoint_dir, exist_ok=True) # Creates the 'models' folder if it doesn't exist
    
    save_path = run_config["training"]["checkpoint_path"]
    
    # We save the 'state_dict' which is a dictionary containing all the learned weights
    torch.save(model.state_dict(), save_path)
    print(f"\n✅ Model weights saved successfully to {save_path}")
# Finalize the W&B run
wandb.finish()