"""
Stage 4: DGANet Architecture

Contains the PyTorch module implementation of the DGANet (Drug-Gene-ADR Network)
which uses a three-path architecture (Dual Linear Subnetworks and a Convolutional
Subnetwork) to extract dense and spatial interaction features, fused by a
fully connected classifier to predict side effect probabilities.
"""
