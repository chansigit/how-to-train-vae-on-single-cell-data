"""Shared model definitions for VAE/CVAE on single-cell RNA-seq data."""

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CLAMP_LOGVAR = True
LOGVAR_MIN = -30.0
LOGVAR_MAX = 20.0


# ---------------------------------------------------------------------------
# Model architecture
# ---------------------------------------------------------------------------
class Encoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)

    def forward(self, x):
        h = torch.relu(self.bn1(self.fc1(x)))
        h = torch.relu(self.bn2(self.fc2(h)))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        if CLAMP_LOGVAR:
            logvar = logvar.clamp(LOGVAR_MIN, LOGVAR_MAX)
        return mu, logvar


class Decoder(nn.Module):
    def __init__(self, latent_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(latent_dim, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.fc2 = nn.Linear(128, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.fc3 = nn.Linear(256, output_dim)

    def forward(self, z):
        h = torch.relu(self.bn1(self.fc1(z)))
        h = torch.relu(self.bn2(self.fc2(h)))
        return self.fc3(h)


class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.encoder = Encoder(input_dim, latent_dim)
        self.decoder = Decoder(latent_dim, input_dim)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar


class CVAE_Cont(nn.Module):
    """CVAE with continuous condition vectors (e.g. QC stats per batch)."""
    def __init__(self, input_dim, latent_dim, cond_dim):
        super().__init__()
        self.cond_dim = cond_dim
        self.encoder = Encoder(input_dim + cond_dim, latent_dim)
        self.decoder = Decoder(latent_dim + cond_dim, input_dim)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, cond_vec):
        enc_input = torch.cat([x, cond_vec], dim=1)
        mu, logvar = self.encoder(enc_input)
        z = self.reparameterize(mu, logvar)
        dec_input = torch.cat([z, cond_vec], dim=1)
        recon = self.decoder(dec_input)
        return recon, mu, logvar


class CVAE(nn.Module):
    def __init__(self, input_dim, latent_dim, n_conditions):
        super().__init__()
        self.n_conditions = n_conditions
        self.encoder = Encoder(input_dim + n_conditions, latent_dim)
        self.decoder = Decoder(latent_dim + n_conditions, input_dim)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, cond_idx):
        cond_onehot = F.one_hot(cond_idx, self.n_conditions).float()
        enc_input = torch.cat([x, cond_onehot], dim=1)
        mu, logvar = self.encoder(enc_input)
        z = self.reparameterize(mu, logvar)
        dec_input = torch.cat([z, cond_onehot], dim=1)
        recon = self.decoder(dec_input)
        return recon, mu, logvar


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
def vae_loss(recon, x, mu, logvar, beta):
    n_genes = x.size(1)
    mse = nn.functional.mse_loss(recon, x, reduction="mean")
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / (x.size(0) * n_genes)
    return mse + beta * kl, mse, kl


# ---------------------------------------------------------------------------
# NB decoder and CVAE_NB
# ---------------------------------------------------------------------------
class DecoderNB(nn.Module):
    """NB decoder: (z + cond_onehot + log_library) -> (mu, theta)."""

    def __init__(self, latent_dim, output_dim, cond_dim):
        super().__init__()
        self.fc1 = nn.Linear(latent_dim + cond_dim + 1, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.fc2 = nn.Linear(128, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.head_scale = nn.Linear(256, output_dim)
        self.head_r = nn.Linear(256, output_dim)

    def forward(self, z, cond_onehot, log_library):
        inp = torch.cat([z, cond_onehot, log_library.unsqueeze(1)], dim=1)
        h = torch.relu(self.bn1(self.fc1(inp)))
        h = torch.relu(self.bn2(self.fc2(h)))
        px_scale = F.softmax(self.head_scale(h), dim=-1)
        theta = F.softplus(self.head_r(h))
        mu = torch.exp(log_library).unsqueeze(1) * px_scale
        return mu, theta


class CVAE_NB(nn.Module):
    """CVAE with NB decoder. Integer condition indices, same interface as CVAE."""

    def __init__(self, input_dim, latent_dim, n_conditions):
        super().__init__()
        self.n_conditions = n_conditions
        self.encoder = Encoder(input_dim + n_conditions, latent_dim)
        self.decoder = DecoderNB(latent_dim, input_dim, n_conditions)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x_log, cond_idx, log_library):
        cond_onehot = F.one_hot(cond_idx, self.n_conditions).float()
        enc_input = torch.cat([x_log, cond_onehot], dim=1)
        mu_z, logvar_z = self.encoder(enc_input)
        z = self.reparameterize(mu_z, logvar_z)
        mu_x, theta = self.decoder(z, cond_onehot, log_library)
        return mu_x, theta, mu_z, logvar_z


def nb_loss(x_counts, mu, theta, mu_z, logvar_z, beta):
    """NB ELBO. Returns (total, recon, kl)."""
    eps = 1e-8
    log_lik = (
        torch.lgamma(x_counts + theta)
        - torch.lgamma(theta)
        - torch.lgamma(x_counts + 1)
        + x_counts * torch.log(mu / (mu + theta) + eps)
        + theta * torch.log(theta / (mu + theta) + eps)
    )
    recon = -log_lik.mean()
    kl = -0.5 * torch.sum(
        1 + logvar_z - mu_z.pow(2) - logvar_z.exp()
    ) / (x_counts.size(0) * x_counts.size(1))
    return recon + beta * kl, recon, kl
