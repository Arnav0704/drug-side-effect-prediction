"""
cartesian_builder.py — Construct 2D Cartesian Interaction Maps for CNN Input.

Takes the 6-channel Novel Drug representation (V_drug) and specifically targeted
ADR semantic vectors (V_side), computing their Cartesian outer product to generate
a [Channels=6, Height=N_training_drugs, Width=D_embed] tensor structure for PyTorch.

This converts abstract 1D similarities into spatial "interaction heatmaps" where 
convolutional filters can detect non-linear structural correlations against ADR mechanisms.
"""

import logging
import pickle
import numpy as np
import torch
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from config import DATA_PROCESSED
from src.stage2_similarity_engine.drug_vector_builder import DrugVector

logger = logging.getLogger(__name__)

# Output file path
EMBED_DICT = DATA_PROCESSED / "adr_embeddings.pkl"

class CartesianImageBuilder:
    """Builds multi-channel 2D interaction tensors (images) for PyTorch CNNs."""
    
    def __init__(self, adr_embeddings_path: str = str(EMBED_DICT)):
        """Initialize the cartesian builder and preload ADR text embeddings."""
        try:
            with open(adr_embeddings_path, "rb") as f:
                self.adr_embeds = pickle.load(f)
            self.embed_dim = next(iter(self.adr_embeds.values())).shape[0]
            logger.info(f"Loaded {len(self.adr_embeds)} ADR embeddings (dim={self.embed_dim})")
        except FileNotFoundError:
            logger.error(f"ADR embeddings missing! Run `python main.py build-adr-embeddings` first.")
            self.adr_embeds = {}
            self.embed_dim = 384
            
    def get_adr_embedding(self, adr_name: str) -> torch.Tensor:
        """Fetch the pre-computed text semantic embedding for an ADR name."""
        if adr_name not in self.adr_embeds:
            raise KeyError(f"ADR '{adr_name}' missing from embeddings dictionary.")
        # shape: [384]
        return torch.tensor(self.adr_embeds[adr_name], dtype=torch.float32)

    def extract_drug_channels(self, dv: DrugVector) -> torch.Tensor:
        """
        Convert DrugVector into a stacked [6, N_training] tensor.
        
        Returns:
            Tensor of shape [6, N_training] containing stacked similarity channels:
            [SimCS, SimTP, SimEnz, SimPath, SimCGI, SimGE]
        """
        N = len(dv.training_cids)
        
        # Verify sizes matches the N training matrix
        assert len(dv.sim_cs) == N, "SimCS does not match training set size."
        
        # Build tensor [6, N]
        channel_tensor = torch.tensor([
            dv.sim_cs,
            dv.sim_tp,
            dv.sim_enz,
            dv.sim_path,
            dv.sim_cgi,
            dv.sim_ge
        ], dtype=torch.float32)
        
        return channel_tensor

    def build_cartesian_image(self, dv: DrugVector, adr_name: str) -> torch.Tensor:
        """
        Compute the V_drug ⊗ V_side cartesian outer product.
        
        Args:
            dv: Evaluated 6-vector for the target novel drug
            adr_name: Target SIDER adverse drug reaction name (e.g. "Hepatotoxicity")
            
        Returns:
            V_FCs Tensor of shape [Channels=6, Height=N_training, Width=384]
        """
        # [6, N_training]
        drug_tensor = self.extract_drug_channels(dv)
        N_train = drug_tensor.shape[1]
        
        # [384]
        adr_tensor = self.get_adr_embedding(adr_name)
        
        # Outer product across all channels simultaneously
        # Using PyTorch einsum: 
        # c = Channels (6)
        # n = Training Drugs Heights (940)
        # d = Text Embedding Width (384)
        # c,n ⊗ d -> c,n,d
        image_tensor = torch.einsum('cn,d->cnd', drug_tensor, adr_tensor)
        
        logger.debug(f"Generated Cartesian Image map: {image_tensor.shape} for ADR: {adr_name}")
        return image_tensor

def preview_tensor_generation(drug_smiles: str, target_adr: str, kb):
    """Generates an image for testing purposes using Pipeline components."""
    from src.stage2_similarity_engine.drug_vector_builder import DrugVectorBuilder
    
    logger.info(f"Computing Drug Vector for {drug_smiles}...")
    builder = DrugVectorBuilder(kb)
    novel_dv = builder.build_vector(smiles=drug_smiles)
    
    logger.info(f"Crossing '{target_adr}' semantic space...")
    cartesian = CartesianImageBuilder()
    img_tensor = cartesian.build_cartesian_image(novel_dv, target_adr)
    
    logger.info(f"Image Structure Shape: [C, H, W] = {list(img_tensor.shape)}")
    logger.info(f"Image Structure Type: {img_tensor.dtype}")
    logger.info(f"Target memory footprint per image layer: {img_tensor.element_size() * img_tensor.nelement()} bytes")
    return img_tensor
