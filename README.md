# RNA Research Project

This repository contains our research on RNA sequence analysis using Variational Autoencoders (VAEs) for dimensionality reduction and species classification.

## Overview

The project implements a 3D Variational Autoencoder (VAE) model to analyze RNA sequences from the RF03160 dataset. The model learns latent representations of RNA sequences and visualizes them in 3D space, colored by species classification.

## Features

- **RNA Sequence Processing**: Handles FASTA format RNA sequences with automatic species extraction
- **3D VAE Model**: Implements a variational autoencoder with 3D latent space
- **Species Classification**: Automatically extracts species information from sequence headers
- **Interactive Visualization**: Creates 3D interactive plots using Plotly
- **Flexible Species Extraction**: Extracts the first meaningful species name after sequence identifiers

## Files

- `p_model_3d_species.py`: Main script implementing the 3D VAE model with species classification
- `RF03160.fa.txt`: Input FASTA file containing RNA sequences
- `pmodel.py`: Basic RNA model implementation
- `p_model_3d.py`: 3D VAE model without species classification
- `species_histogram.py`: Species distribution analysis

## Species Extraction Logic

The system automatically extracts species names from FASTA headers using the following logic:

1. Removes the '>' character and splits the header by spaces
2. Skips parts that contain numbers, slashes, or dots (sequence identifiers)
3. Extracts the first meaningful word as the species name

**Example:**
```
>CM025153.1/11003164-11003263 CM025153.1 Gossypium gossypioides isolate 5 chromosome 13, whole genome shotgun sequence
```
Extracts: `Gossypium`

## Usage

### Prerequisites

Install required packages:
```bash
pip install torch numpy plotly
```

### Running the Model

```bash
python p_model_3d_species.py
```

### Parameters

- `max_seq_length`: Maximum sequence length (default: 118)
- `vocab_size`: Number of nucleotides + gap (default: 5 for A, U, C, G, -)
- `latent_dim`: Latent space dimensionality (default: 3)
- `batch_size`: Training batch size (default: 32)
- `num_epochs`: Number of training epochs (default: 50)
- `learning_rate`: Learning rate (default: 1e-3)

## Output

The script generates:
1. Training progress with loss values
2. List of discovered species
3. Interactive 3D HTML visualization (`latent_space_3d_species_YYYYMMDD_HHMMSS.html`)

## Model Architecture

- **Encoder**: Linear layers mapping input to latent space (mu and logvar)
- **Decoder**: Reconstructs sequences from latent representations
- **Loss Function**: Combination of reconstruction loss and KL divergence

## Visualization

The 3D visualization shows:
- Each point represents an RNA sequence in latent space
- Colors indicate different species
- Interactive features: zoom, rotate, hover for details
- Legend showing all discovered species

## Research Applications

This model can be used for:
- RNA sequence clustering and classification
- Species identification from RNA data
- Dimensionality reduction of biological sequences
- Comparative genomics studies

## License

This project is licensed under the terms specified in the LICENSE file. 
