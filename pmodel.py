import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from Bio import SeqIO
import matplotlib.pyplot as plt
from datetime import datetime
import gzip
import re

# Dataset class with species information
class RNADataset(Dataset):
    def __init__(self, afa_file, species_file=None, max_seq_length=100):
        self.nucleotide_map = {'A': 0, 'U': 1, 'C': 2, 'G': 3, '-': 4}
        self.max_seq_length = max_seq_length
        self.vocab_size = len(self.nucleotide_map)  # 5
        self.sequences = []
        self.record_ids = []  # Store sequence IDs for mapping to species
        self.species_info = {}  # Will be populated if species_file is provided
        
        # Load sequences and their IDs
        for record in SeqIO.parse(afa_file, "fasta"):
            seq = str(record.seq).upper().replace('T', 'U')
            self.sequences.append(seq)
            self.record_ids.append(record.id)
        
        # Load species information if provided
        if species_file:
            self.load_species_info(species_file) 
    def load_species_info(self, species_file):
        # Check if file is gzipped
        open_func = gzip.open if species_file.endswith('.gz') else open
        mode = 'rt' if species_file.endswith('.gz') else 'r'
        
        with open_func(species_file, mode) as f:
            current_id = None
            for line in f:
                line = line.strip()
                if line.startswith('>'):
                    # Parse the header line to get the sequence ID and species
                    current_id = line[1:].split()[0]  # Get ID without '>' and additional info
                    
                    # Extract species info (assumes format like ">ID ... [Species]")
                    species_match = re.search(r'\[(.*?)\]', line)
                    if species_match:
                        species = species_match.group(1)
                    else:
                        # If no species in brackets, try to extract organism name
                        org_match = re.search(r'organism=(.*?)(\s|$)', line)
                        if org_match:
                            species = org_match.group(1)
                        else:
                            # If we can't extract a species, use a default label
                            species = "Unknown"
                    
                    self.species_info[current_id] = species
    
    def get_species(self, idx):
        record_id = self.record_ids[idx]
        # Try exact match first
        if record_id in self.species_info:
            return self.species_info[record_id]
        
        # Try partial match
        for known_id in self.species_info:
            if known_id in record_id or record_id in known_id:
                return self.species_info[known_id]
        
        return "Unknown"
    
    def one_hot_encode(self, sequence):
        encoded = np.zeros((self.max_seq_length, self.vocab_size), dtype=np.float32)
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

# New VAE architecture
class RNA_VAE(nn.Module):
    def __init__(self, input_size, hidden1_size, hidden2_size, latent_dim, vocab_size, max_seq_length):
        super(RNA_VAE, self).__init__()
        self.input_size = input_size  # max_seq_length * vocab_size (e.g., 100 * 5 = 500)
        self.hidden1_size = hidden1_size  # First hidden layer size
        self.hidden2_size = hidden2_size  # Second hidden layer size
        self.latent_dim = latent_dim  # 2
        self.vocab_size = vocab_size  # 5 (A, U, C, G, -)
        self.max_seq_length = max_seq_length  # 100

        # Encoder
        self.encoder_mu = nn.Linear(input_size, latent_dim)  # W_mu * x + b_mu
        self.encoder_logvar = nn.Linear(input_size, latent_dim)  # W_sigma * x + b_sigma

        # Decoder
        self.decoder_h1 = nn.Linear(latent_dim, hidden1_size)  # First hidden layer
        self.decoder_h2 = nn.Linear(hidden1_size, hidden2_size)  # Second hidden layer
        
        # Output layer weights (structured)
        # Simplified: No C or S_i yet; we'll use a single Linear layer per position conceptually
        self.decoder_output = nn.Linear(hidden2_size, max_seq_length * vocab_size)

    def encode(self, x):
        # Flatten input: (batch_size, max_seq_length, vocab_size) -> (batch_size, max_seq_length * vocab_size)
        x_flat = x.view(x.size(0), -1)  # e.g., (32, 500)
        mu = self.encoder_mu(x_flat)  # (batch_size, latent_dim)
        logvar = self.encoder_logvar(x_flat)  # (batch_size, latent_dim)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)  # softplus could be used here: F.softplus(logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z):
        # First hidden layer: ReLU
        h1 = F.relu(self.decoder_h1(z))  # (batch_size, hidden1_size)
        # Second hidden layer: Sigmoid
        h2 = torch.sigmoid(self.decoder_h2(h1))  # (batch_size, hidden2_size)
        # Output layer: Logits for each position
        logits_flat = self.decoder_output(h2)  # (batch_size, max_seq_length * vocab_size)
        logits = logits_flat.view(-1, self.max_seq_length, self.vocab_size)  # (batch_size, max_seq_length, 5)
        return logits

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        logits = self.decode(z)
        return logits, mu, logvar

# Loss function (ELBO)
def vae_loss(recon_logits, x, mu, logvar):
    # Reconstruction loss: Cross-entropy over softmax probabilities
    recon_loss = F.cross_entropy(
        recon_logits.view(-1, recon_logits.size(-1)),  # (batch_size * max_seq_length, vocab_size)
        x.argmax(dim=-1).view(-1),  # (batch_size * max_seq_length)
        reduction='sum'
    )
    # KL divergence
    kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kl_div

# Training function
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

# Latent representations with species info
def get_latent_representations(model, dataset, dataloader, device):
    model.eval()
    latent_vectors = []
    species_labels = []
    indices = []
    batch_idx = 0
    
    with torch.no_grad():
        for batch in dataloader:
            batch = batch.to(device)
            mu, _ = model.encode(batch)
            latent_vectors.append(mu.cpu().numpy())
            
            # Get indices for this batch
            idx_start = batch_idx * dataloader.batch_size
            idx_end = min(idx_start + batch.size(0), len(dataset))
            indices.extend(list(range(idx_start, idx_end)))
            batch_idx += 1
    
    # Get species for each sequence
    for idx in indices:
        species_labels.append(dataset.get_species(idx))
    
    return np.concatenate(latent_vectors, axis=0), species_labels

# Original visualization with unique filename
def visualize_latent_space(latent_reps, output_file="latent_space_2d.png"):
    plt.figure(figsize=(10, 8))
    plt.scatter(latent_reps[:, 0], latent_reps[:, 1], alpha=0.5, s=50)
    plt.title("RNA Latent Space Visualization")
    plt.xlabel("Latent Dimension 1")
    plt.ylabel("Latent Dimension 2")
    plt.grid(True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if '.' in output_file:
        base, ext = output_file.rsplit('.', 1)
        new_output_file = f"{base}_{timestamp}.{ext}"
    else:
        new_output_file = f"{output_file}_{timestamp}"
    plt.savefig(new_output_file)
    plt.show()
    print(f"2D latent space visualization saved as {new_output_file}")

# Visualization with species coloring
def visualize_latent_space_with_species(latent_reps, species_labels, output_file="latent_space_2d_species.png"):
    plt.figure(figsize=(12, 10))
    
    # Get unique species
    unique_species = list(set(species_labels))
    
    # Create a color map
    cmap = plt.cm.get_cmap('tab20', len(unique_species))
    
    # Create a legend mapping
    species_to_color = {}
    for i, species in enumerate(unique_species):
        species_to_color[species] = cmap(i)
    
    # Plot each point with its species color
    for i, (x, y) in enumerate(latent_reps):
        species = species_labels[i]
        plt.scatter(x, y, color=species_to_color[species], alpha=0.7, s=50)
    
    # Create legend
    legend_elements = [plt.Line2D([0], [0], marker='o', color='w', 
                                 markerfacecolor=species_to_color[species], 
                                 markersize=10, label=species) 
                      for species in unique_species]
    
    plt.title("RNA Latent Space Visualization by Species")
    plt.xlabel("Latent Dimension 1")
    plt.ylabel("Latent Dimension 2")
    plt.grid(True)
    plt.legend(handles=legend_elements, loc='best', bbox_to_anchor=(1.05, 1), 
               fontsize='small', title="Species")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if '.' in output_file:
        base, ext = output_file.rsplit('.', 1)
        new_output_file = f"{base}_{timestamp}.{ext}"
    else:
        new_output_file = f"{output_file}_{timestamp}"
    
    plt.tight_layout()
    plt.savefig(new_output_file)
    plt.show()
    print(f"2D latent space visualization with species coloring saved as {new_output_file}")

# Main execution
if __name__ == "__main__":
    # Hyperparameters
    max_seq_length = 118
    vocab_size = 5  # A, U, C, G, -
    input_size = max_seq_length * vocab_size
    hidden1_size = 256
    hidden2_size = 128
    latent_dim = 2
    batch_size = 32
    num_epochs = 50
    learning_rate = 1e-3
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load dataset with species information
    dataset = RNADataset('RF03160.afa', species_file='RF03160.fa.gz', max_seq_length=max_seq_length)
    max_len = max(len(seq) for seq in dataset.sequences)
    print(f"Longest sequence: {max_len}")
    if max_len > max_seq_length:
        print(f"Warning: Some sequences will be truncated. Consider setting max_seq_length to {max_len}")
    
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize model
    model = RNA_VAE(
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
    
    # Visualize with species information
    latent_reps, species_labels = get_latent_representations(model, dataset, dataloader, device)
    print(f"Latent representations shape: {latent_reps.shape}")
    print(f"Number of unique species: {len(set(species_labels))}")
    visualize_latent_space_with_species(latent_reps, species_labels, output_file="latent_space_2d_species.png")
    
    # Also output the original visualization for comparison
    visualize_latent_space(latent_reps, output_file="latent_space_2d.png")