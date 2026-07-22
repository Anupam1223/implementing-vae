import torch
import torch.nn as nn

class CVAEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, conditional_dim):
        super(CVAEncoder, self).__init__()
        self.fc_x = nn.Linear(input_dim, hidden_dim)
        self.fc_c = nn.Linear(conditional_dim, hidden_dim)
        
        # This layer takes the concatenated size (256) and scales it back down to hidden_dim (128)
        self.fc_combined = nn.Linear(hidden_dim * 2, hidden_dim)
        
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.relu = nn.ReLU()

    def forward(self, x, c_embedd):
        h_x = self.relu(self.fc_x(x.view(x.size(0), -1)))
        h_c = self.relu(self.fc_c(c_embedd))
        
        # 1. Concatenate them (size becomes 256)
        combined = torch.cat((h_x, h_c), dim=1)
        
        # 2. FIX: Pass them through the combined layer to squeeze back to 128!
        h_combined = self.relu(self.fc_combined(combined))
        
        # 3. Now these will work perfectly because they expect 128
        mu = self.fc_mu(h_combined)
        log_var = self.fc_logvar(h_combined)
        
        return mu, log_var
    
def reparameterize(mu, log_var):
    std = torch.exp(0.5*log_var)
    eps = torch.randn_like(std)
    return mu + eps*std


class CVAEDecoder(nn.Module):
    def __init__(self, latent_dim, hidden_dim, output_dim, conditional_dim):
        super(CVAEDecoder, self).__init__()
        self.fc_z = nn.Linear(latent_dim, hidden_dim)
        self.fc_c = nn.Linear(conditional_dim, hidden_dim)
        self.fc_combined = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()

    def forward(self, z, c_embedd):
        h_z = self.relu(self.fc_z(z))
        h_c = self.relu(self.fc_c(c_embedd))
        
        combined = torch.cat((h_z, h_c), dim=1)
        h_combined = self.relu(self.fc_combined(combined))
        
        x_reconstructed_logits = self.fc2(h_combined)
        return x_reconstructed_logits

class VAE(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, conditional_dim):
        super(VAE, self).__init__()
        self.encoder = CVAEncoder(input_dim, hidden_dim, latent_dim, conditional_dim)
        self.decoder = CVAEDecoder(latent_dim, hidden_dim, input_dim, conditional_dim)

    def forward(self, x, c_embedd):
        mu, log_var = self.encoder(x, c_embedd)
        z = reparameterize(mu, log_var)
        x_reconstructed_logits = self.decoder(z, c_embedd)
        return x_reconstructed_logits, mu, log_var
    
    def reconstruction_loss(self, x_reconstructed_logits, x):
        return nn.functional.binary_cross_entropy_with_logits(x_reconstructed_logits, x, reduction='sum')
    
    def kl_divergence(self, mu, log_var):
        return -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())


def loss_function(x_reconstructed_logits, x, mu, log_var):
   recon_loss = nn.functional.binary_cross_entropy_with_logits(x_reconstructed_logits, x, reduction='sum')
   kld = -0.5 * torch.sum(1+log_var - mu.pow(2)-log_var.exp())
   return recon_loss + kld