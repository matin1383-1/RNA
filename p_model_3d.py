import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import plotly.graph_objects as go
from datetime import datetime
from sklearn.cluster import KMeans
from pmodel import RNADataset, vae_loss

class RNA_VAE_3D(nn.Module):
    def __init__(self, input_size, hidden1_size, hidden2_size, latent_dim, vocab_size, max_seq_length):
        super(RNA_VAE_3D, self).__init__()
        self.input_size = input_size
        self.hidden1_size = hidden1_size
        self.hidden2_size = hidden2_size
        self.latent_dim = latent_dim  # Now 3 for 3D visualization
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

def get_latent_representations(model, dataloader, device):
    model.eval()
    latent_vectors = []
    
    with torch.no_grad():
        for batch in dataloader:
            batch = batch.to(device)
            mu, _ = model.encode(batch)
            latent_vectors.append(mu.cpu().numpy())
    
    return np.concatenate(latent_vectors, axis=0)

def visualize_latent_space_3d(latent_reps, n_clusters=5, output_file="latent_space_3d.html"):
    # Apply K-means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(latent_reps)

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

    # Create a trace for each cluster
    traces = []
    for i in range(n_clusters):
        cluster_points = latent_reps[clusters == i]
        traces.append(go.Scatter3d(
            x=cluster_points[:, 0],
            y=cluster_points[:, 1],
            z=cluster_points[:, 2],
            mode='markers',
            marker=dict(
                size=5,
                opacity=0.7,
                color=colors[i % len(colors)]
            ),
            name=f'Cluster {i+1}'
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
    latent_dim = 3  # Changed to 3 for 3D visualization
    batch_size = 32
    num_epochs = 50
    learning_rate = 1e-3
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load dataset
    dataset = RNADataset('RF03160.afa', max_seq_length=max_seq_length)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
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
    
    # Get latent representations and visualize in 3D
    latent_reps = get_latent_representations(model, dataloader, device)
    print(f"Latent representations shape: {latent_reps.shape}")
    
    # Create 3D visualization with clustering
    visualize_latent_space_3d(latent_reps, n_clusters=5, output_file="latent_space_3d_clustered.html")
