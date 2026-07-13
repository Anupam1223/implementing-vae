import torch
import torch.nn as nn

class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super(Encoder, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        h = self.relu(self.fc1(x))
        mu = self.fc_mu(h)
        log_var = self.fc_logvar(h)
        return mu, log_var
    
def reparameterize(mu, log_var):
    std = torch.exp(0.5*log_var)
    eps = torch.randn_like(std)
    return mu + eps*std


class Decoder(nn.Module):
    def __init__(self, latent_dim, hidden_dim, output_dim):
        super(Decoder, self).__init__()
        self.fc1 = nn.Linear(latent_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()

    def forward(self, z):
        h = self.relu(self.fc1(z))
        x_reconstructed_logits = self.fc2(h)
        return x_reconstructed_logits

class VAE(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super(VAE, self).__init__()
        self.encoder = Encoder(input_dim, hidden_dim, latent_dim)
        self.decoder = Decoder(latent_dim, hidden_dim, input_dim)

    def forward(self, x):
        mu, log_var = self.encoder(x)
        z = reparameterize(mu, log_var)
        x_reconstructed_logits = self.decoder(z)
        return x_reconstructed_logits, mu, log_var
    
    # Added these methods so train.py can call them directly!
    def reconstruction_loss(self, x_reconstructed_logits, x):
        return nn.functional.binary_cross_entropy_with_logits(x_reconstructed_logits, x, reduction='sum')
    
    def kl_divergence(self, mu, log_var):
        return -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())


def loss_function(x_reconstructed_logits, x, mu, log_var):
    # Reconstruction loss (using BCEWithLogitsLoss for numerical stability)
    # It expects logits as input and raw pixels as target.
    # reduction='sum' to sum over all pixels and batch elements
   recon_loss = nn.functional.binary_cross_entropy_with_logits(x_reconstructed_logits, x, reduction='sum')
    # KL divergence
    # 0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    # We sum over latent dimensions, then average over batch
   kld = -0.5 * torch.sum(1+log_var - mu.pow(2)-log_var.exp())

   return recon_loss + kld # This is the negative ELBO to be minimized.