import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import plotly.graph_objects as go
from datetime import datetime
import re

class SpeciesRNADataset(Dataset):
    def __init__(self, fasta_file, max_seq_length=100):
        self.nucleotide_map = {'A': 0, 'U': 1, 'C': 2, 'G': 3, '-': 4}
        self.max_seq_length = max_seq_length
        self.sequences = []
        self.species = []
        
        # Read sequences and species from the FASTA file
        with open(fasta_file, 'r') as f:
            current_seq = ''
            for line in f:
                line = line.strip()
                if line.startswith('>'):
                    if current_seq:
                        self.sequences.append(current_seq)
                        current_seq = ''
                    # Extract species name - first word after the sequence identifier
                    # Remove the '>' and split by spaces
                    parts = line[1:].split()
                    if len(parts) >= 2:
                        # Look for the first word that appears after the sequence identifier
                        # The sequence identifier is typically the first part with numbers/slashes
                        for i, part in enumerate(parts):
                            # Skip parts that look like sequence identifiers (contain numbers, slashes, dots)
                            if not re.search(r'[0-9/\.]', part):
                                self.species.append(part)
                                break
                        else:
                            # If no suitable word found, use 'unknown'
                            self.species.append('unknown')
                    else:
                        self.species.append('unknown')
                else:
                    current_seq += line.upper().replace('T', 'U')
            if current_seq:  # Add the last sequence
                self.sequences.append(current_seq)

    def one_hot_encode(self, sequence):
        encoded = np.zeros((self.max_seq_length, len(self.nucleotide_map)), dtype=np.float32)
        for i, char in enumerate(sequence[:self.max_seq_length]):
            if char in self.nucleotide_map:
                encoded[i, self.nucleotide_map[char]] = 1
        return encoded

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        encoded = self.one_hot_encode(seq)
        return torch.from_numpy(encoded)

    def get_species(self, idx):
        return self.species[idx]

class RNA_VAE_3D(nn.Module):
    def __init__(self, input_size, hidden1_size, hidden2_size, latent_dim, vocab_size, max_seq_length):
        super(RNA_VAE_3D, self).__init__()
        self.input_size = input_size
        self.hidden1_size = hidden1_size
        self.hidden2_size = hidden2_size
        self.latent_dim = latent_dim
        self.vocab_size = vocab_size
        self.max_seq_length = max_seq_length

        # Encoder
        self.encoder_mu = nn.Linear(input_size, latent_dim)
        self.encoder_logvar = nn.Linear(input_size, latent_dim)

        # Decoder
        self.decoder_h1 = nn.Linear(latent_dim, hidden1_size)
        self.decoder_h2 = nn.Linear(hidden1_size, hidden2_size)
        self.decoder_output = nn.Linear(hidden2_size, max_seq_length * vocab_size)

    def encode(self, x):
        x_flat = x.view(x.size(0), -1)
        mu = self.encoder_mu(x_flat)
        logvar = self.encoder_logvar(x_flat)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z):
        h1 = F.relu(self.decoder_h1(z))
        h2 = torch.sigmoid(self.decoder_h2(h1))
        logits_flat = self.decoder_output(h2)
        logits = logits_flat.view(-1, self.max_seq_length, self.vocab_size)
        return logits

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        logits = self.decode(z)
        return logits, mu, logvar

def vae_loss(recon_logits, x, mu, logvar):
    # Reconstruction loss
    recon_loss = F.cross_entropy(
        recon_logits.view(-1, recon_logits.size(-1)),
        x.argmax(dim=-1).view(-1),
        reduction='sum'
    )
    # KL divergence
    kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kl_div

def train_vae(model, dataloader, optimizer, num_epochs, device):
    model.train()
    for epoch in range(num_epochs):
        total_loss = 0
        for batch in dataloader:
            batch = batch.to(device)
            optimizer.zero_grad()
            recon_logits, mu, logvar = model(batch)
            loss = vae_loss(recon_logits, batch, mu, logvar)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {total_loss/len(dataloader.dataset):.4f}")

def get_latent_representations(model, dataset, dataloader, device):
    model.eval()
    latent_vectors = []
    species_labels = []
    batch_idx = 0
    
    with torch.no_grad():
        for batch in dataloader:
            batch = batch.to(device)
            mu, _ = model.encode(batch)
            latent_vectors.append(mu.cpu().numpy())
            
            # Get species for this batch
            start_idx = batch_idx * dataloader.batch_size
            end_idx = min(start_idx + len(batch), len(dataset))
            species_labels.extend([dataset.get_species(i) for i in range(start_idx, end_idx)])
            batch_idx += 1
    
    return np.concatenate(latent_vectors, axis=0), species_labels

def visualize_latent_space_3d_by_species(latent_reps, species_labels, output_file="latent_space_3d_species.html"):
    # Get unique species
    unique_species = sorted(list(set(species_labels)))
    
    # Create color map
    colors = [
        '#1f77b4',  # blue
        '#ff7f0e',  # orange
        '#2ca02c',  # green
        '#d62728',  # red
        '#9467bd',  # purple
        '#8c564b',  # brown
        '#e377c2',  # pink
        '#7f7f7f',  # gray
        '#bcbd22',  # yellow-green
        '#17becf'   # cyan
    ]

    # Create a trace for each species
    traces = []
    for i, species in enumerate(unique_species):
        mask = np.array(species_labels) == species
        species_points = latent_reps[mask]
        
        traces.append(go.Scatter3d(
            x=species_points[:, 0],
            y=species_points[:, 1],
            z=species_points[:, 2],
            mode='markers',
            marker=dict(
                size=5,
                opacity=0.7,
                color=colors[i % len(colors)]
            ),
            name=f'{species}'
        ))

    # Create the figure with all traces
    fig = go.Figure(data=traces)

    # Update layout
    fig.update_layout(
        scene=dict(
            xaxis_title="Latent Dimension 1",
            yaxis_title="Latent Dimension 2",
            zaxis_title="Latent Dimension 3"
        ),
        width=1200,
        height=800,
        title="RNA Latent Space by Species",
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.85
        )
    )

    # Save the interactive plot
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if '.' in output_file:
        base, ext = output_file.rsplit('.', 1)
        new_output_file = f"{base}_{timestamp}.{ext}"
    else:
        new_output_file = f"{output_file}_{timestamp}"
    
    fig.write_html(new_output_file)
    print(f"3D interactive visualization saved as {new_output_file}")

if __name__ == "__main__":
    # Hyperparameters
    max_seq_length = 118
    vocab_size = 5  # A, U, C, G, -
    input_size = max_seq_length * vocab_size
    hidden1_size = 256
    hidden2_size = 128
    latent_dim = 3
    batch_size = 32
    num_epochs = 50
    learning_rate = 1e-3
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load dataset with species information
    dataset = SpeciesRNADataset('RF03160.fa.txt', max_seq_length=max_seq_length)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)  # No shuffle to maintain correspondence
    
    # Initialize 3D model
    model = RNA_VAE_3D(
        input_size=input_size,
        hidden1_size=hidden1_size,
        hidden2_size=hidden2_size,
        latent_dim=latent_dim,
        vocab_size=vocab_size,
        max_seq_length=max_seq_length
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    # Train
    train_vae(model, dataloader, optimizer, num_epochs, device)
    
    # Get latent representations and species information
    latent_reps, species_labels = get_latent_representations(model, dataset, dataloader, device)
    print(f"Latent representations shape: {latent_reps.shape}")
    print(f"Found species: {sorted(list(set(species_labels)))}")
    
    # Create 3D visualization colored by species
    visualize_latent_space_3d_by_species(latent_reps, species_labels, output_file="latent_space_3d_species.html")
