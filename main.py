"""
main.py — CLI entry point for the Drug ADR Prediction Pipeline.

Orchestrates Stage 1 (Knowledge Base construction) and
Stage 2 (Similarity Engine) operations.

Usage:
    # Build the full knowledge base (Stage 1)
    python main.py build-kb --drug-source sider

    # Build the knowledge base step by step
    python main.py fetch-structures
    python main.py fetch-targets
    python main.py fetch-enzymes
    python main.py fetch-pathways
    python main.py fetch-side-effects
    python main.py fetch-chem-gene
    python main.py fetch-gene-expr
    python main.py merge-kb

    # Compute drug vector for a novel drug (Stage 2)
    python main.py predict --smiles "CC(=O)OC1=CC=CC=C1C(=O)O"
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_PROCESSED


def setup_logging(verbose: bool = False):
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def cmd_build_kb(args):
    """Build the full knowledge base from scratch."""
    from src.stage1_knowledge_base import e_fetch_side_effects as se_mod
    from src.stage1_knowledge_base import a_fetch_structures as struct_mod
    from src.stage1_knowledge_base import b_fetch_targets as target_mod
    from src.stage1_knowledge_base import c_fetch_enzymes as enzyme_mod
    from src.stage1_knowledge_base import d_fetch_pathways as pathway_mod
    from src.stage1_knowledge_base import f_fetch_chem_gene as cg_mod
    from src.stage1_knowledge_base import g_fetch_gene_expr as ge_mod
    from src.stage1_knowledge_base import h_build_knowledge_base as kb_mod

    logger = logging.getLogger("main")

    # Step 1: Get the drug list from SIDER (ground truth)
    logger.info("=" * 60)
    logger.info("STAGE 1: Building Unified Knowledge Base")
    logger.info("=" * 60)

    logger.info("\n[1/8] Fetching side effects from SIDER...")
    se_df = se_mod.run()
    drug_cids = se_mod.SideEffectFetcher().get_all_drug_cids()
    logger.info(f"Found {len(drug_cids)} drugs in SIDER")

    # Optionally limit for testing
    if args.max_drugs:
        drug_cids = drug_cids[:args.max_drugs]
        logger.info(f"Limited to {len(drug_cids)} drugs for testing")

    # Step 2: Fetch structures
    logger.info("\n[2/8] Fetching structures from PubChem...")
    struct_df = struct_mod.run(cids=drug_cids)

    # Step 3: Fetch targets from ChEMBL
    logger.info("\n[3/8] Fetching targets from ChEMBL...")
    target_df = target_mod.run(drug_cids)

    # Step 4: Fetch enzymes from KEGG
    logger.info("\n[4/8] Fetching enzymes from KEGG...")
    enzyme_df = enzyme_mod.run(drug_cids)

    # Step 5: Fetch pathways from Reactome
    logger.info("\n[5/8] Fetching pathways from Reactome...")
    # Build drug→targets mapping for pathway enrichment
    if not target_df.empty and "gene_symbol" in target_df.columns:
        # Use gene symbols for Reactome (not full target names)
        drug_targets = {}
        for cid in drug_cids:
            genes = target_df[
                (target_df["pubchem_cid"] == cid) &
                (target_df["gene_symbol"].notna())
            ]["gene_symbol"].tolist()
            if genes:
                drug_targets[cid] = genes
        if drug_targets:
            pathway_df = pathway_mod.run(drug_targets)
        else:
            logger.warning("Skipping pathways: no gene symbols resolved")
    else:
        logger.warning("Skipping pathways: no target data available")

    # Step 6: Fetch chem-gene interactions from CTD
    logger.info("\n[6/8] Fetching chem-gene interactions from CTD...")
    cg_df = cg_mod.run(drug_cids)

    # Step 7: Generate ChemBERTa embeddings
    logger.info("\n[7/8] Generating ChemBERTa embeddings...")
    drug_smiles = {}
    for _, row in struct_df.iterrows():
        if row.get("canonical_smiles"):
            drug_smiles[int(row["pubchem_cid"])] = row["canonical_smiles"]
    if drug_smiles:
        ge_result = ge_mod.run(drug_smiles)
    else:
        logger.warning("Skipping gene expression: no SMILES available")

    # Step 8: Merge into unified KB
    logger.info("\n[8/8] Merging into unified Knowledge Base...")
    kb = kb_mod.run()

    logger.info("\n" + "=" * 60)
    logger.info("STAGE 1 COMPLETE")
    logger.info("=" * 60)


def cmd_fetch_side_effects(args):
    """Fetch side effects from SIDER."""
    from src.stage1_knowledge_base import e_fetch_side_effects as mod
    mod.run()


def cmd_fetch_structures(args):
    """Fetch structures from PubChem."""
    from src.stage1_knowledge_base import a_fetch_structures as mod
    from src.stage1_knowledge_base import e_fetch_side_effects as se_mod

    cids = se_mod.SideEffectFetcher().get_all_drug_cids()
    if args.max_drugs:
        cids = cids[:args.max_drugs]
    mod.run(cids=cids)


def cmd_fetch_targets(args):
    """Fetch targets from ChEMBL."""
    from src.stage1_knowledge_base import b_fetch_targets as mod
    from src.stage1_knowledge_base import e_fetch_side_effects as se_mod

    cids = se_mod.SideEffectFetcher().get_all_drug_cids()
    if args.max_drugs:
        cids = cids[:args.max_drugs]
    mod.run(cids)


def cmd_fetch_enzymes(args):
    """Fetch enzymes from KEGG."""
    from src.stage1_knowledge_base import c_fetch_enzymes as mod
    from src.stage1_knowledge_base import e_fetch_side_effects as se_mod

    cids = se_mod.SideEffectFetcher().get_all_drug_cids()
    if args.max_drugs:
        cids = cids[:args.max_drugs]
    mod.run(cids)


def cmd_fetch_pathways(args):
    """Fetch pathway enrichment from Reactome."""
    from src.stage1_knowledge_base import d_fetch_pathways as mod
    import pandas as pd

    target_file = DATA_PROCESSED / "drug_targets.csv"
    if not target_file.exists():
        print("ERROR: Run 'fetch-targets' first to generate drug_targets.csv")
        sys.exit(1)

    target_df = pd.read_csv(target_file)
    drug_targets = {}
    # Use gene_symbol column if available, fall back to target_name
    gene_col = "gene_symbol" if "gene_symbol" in target_df.columns else "target_name"
    for cid in target_df["pubchem_cid"].unique():
        genes = target_df[
            (target_df["pubchem_cid"] == cid) &
            (target_df[gene_col].notna())
        ][gene_col].tolist()
        if genes:
            drug_targets[int(cid)] = genes

    mod.run(drug_targets)


def cmd_fetch_chem_gene(args):
    """Fetch chem-gene interactions from CTD."""
    from src.stage1_knowledge_base import f_fetch_chem_gene as mod
    from src.stage1_knowledge_base import e_fetch_side_effects as se_mod

    cids = se_mod.SideEffectFetcher().get_all_drug_cids()
    if args.max_drugs:
        cids = cids[:args.max_drugs]
    mod.run(cids)


def cmd_fetch_gene_expr(args):
    """Generate ChemBERTa embeddings."""
    from src.stage1_knowledge_base import g_fetch_gene_expr as mod
    import pandas as pd

    struct_file = DATA_PROCESSED / "drug_structures.csv"
    if not struct_file.exists():
        print("ERROR: Run 'fetch-structures' first to generate drug_structures.csv")
        sys.exit(1)

    struct_df = pd.read_csv(struct_file)
    drug_smiles = {}
    for _, row in struct_df.iterrows():
        if pd.notna(row.get("canonical_smiles")):
            drug_smiles[int(row["pubchem_cid"])] = row["canonical_smiles"]

    mod.run(drug_smiles)


def cmd_merge_kb(args):
    """Merge all data into unified KB."""
    from src.stage1_knowledge_base import h_build_knowledge_base as mod
    mod.run()


def cmd_predict(args):
    """Predict: compute drug vector for a novel drug."""
    from src.stage2_similarity_engine.novel_drug_pipeline import NovelDrugPipeline
    import json

    pipeline = NovelDrugPipeline()
    dv = pipeline.predict(args.smiles, args.cid)

    print("\n" + dv.summary())

    if args.output:
        with open(args.output, "w") as f:
            json.dump(dv.to_dict(), f, indent=2)
        print(f"\nSaved to {args.output}")

def cmd_build_adr_embeddings(args):
    """Build Text Semantic Embeddings for ADR names (Stage 3)."""
    logger = logging.getLogger("main")
    logger.info("============================================================")
    logger.info("STAGE 3: Generative Feature Crossing (BioBERT Embeddings)")
    logger.info("============================================================")
    from src.stage3_feature_crossing import adr_embedding
    adr_embeddings = adr_embedding.run()
    logger.info(f"Generated text embeddings for {len(adr_embeddings)} unique ADR concepts.")
    
def cmd_build_image(args):
    """Generate the 2D [6, N_training, 384] tensor for a Drug-ADR pair."""
    logger = logging.getLogger("main")
    if not args.smiles:
        logger.error("Missing --smiles argument")
        sys.exit(1)
    if not getattr(args, "adr", None):
        logger.error("Missing --adr argument")
        sys.exit(1)

    logger.info(f"Computing Cartesian Image for SMILES: {args.smiles} crossed against ADR: {args.adr}")

    from src.stage1_knowledge_base.h_build_knowledge_base import load_knowledge_base
    from src.stage3_feature_crossing.cartesian_builder import preview_tensor_generation
    
    kb = load_knowledge_base()
    img_tensor = preview_tensor_generation(args.smiles, args.adr, kb)
    
    if getattr(args, "output", None):
        import torch
        torch.save(img_tensor, args.output)
        logger.info(f"Saved Image PyTorch Tensor to {args.output}")

def cmd_predict(args):
    """Predict ADRs for a novel drug using trained DGANet (Stage 6)."""
    logger = logging.getLogger("main")
    if not args.smiles:
        logger.error("Missing --smiles argument")
        sys.exit(1)
        
    logger.info(f"Predicting ADRs for SMILES: {args.smiles}")
    
    from src.stage6_validation.inference import predict_novel_drug
    predict_novel_drug(drug_name=args.name, smiles=args.smiles, top_k=args.top_k, verify_pubmed=args.verify)

def main():
    parser = argparse.ArgumentParser(
        description="Drug ADR Prediction Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py build-kb --max-drugs 50
  python main.py predict --smiles "CC(=O)OC1=CC=CC=C1C(=O)O"
  python main.py fetch-side-effects
  python main.py merge-kb
        """,
    )
    parser.add_argument("--verbose", "-v", action="store_true")

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # build-kb
    p_build = subparsers.add_parser("build-kb", help="Build entire Knowledge Base")
    p_build.add_argument("--max-drugs", type=int, default=None,
                         help="Limit number of drugs (for testing)")
    p_build.set_defaults(func=cmd_build_kb)

    # Individual fetch commands
    for name, func in [
        ("fetch-side-effects", cmd_fetch_side_effects),
        ("fetch-structures", cmd_fetch_structures),
        ("fetch-targets", cmd_fetch_targets),
        ("fetch-enzymes", cmd_fetch_enzymes),
        ("fetch-pathways", cmd_fetch_pathways),
        ("fetch-chem-gene", cmd_fetch_chem_gene),
        ("fetch-gene-expr", cmd_fetch_gene_expr),
        ("merge-kb", cmd_merge_kb),
    ]:
        p = subparsers.add_parser(name)
        if name not in ("fetch-pathways", "fetch-gene-expr", "merge-kb"):
            p.add_argument("--max-drugs", type=int, default=None)
        p.set_defaults(func=func)

    # build-adr-embeddings
    p_embed = subparsers.add_parser("build-adr-embeddings", help="Build ADR continuous dense embeddings")
    p_embed.set_defaults(func=cmd_build_adr_embeddings)

    # build-image
    p_image = subparsers.add_parser("build-image", help="Build 2D Interaction Image for CNN")
    p_image.add_argument("--smiles", required=True, help="Novel Drug SMILES")
    p_image.add_argument("--adr", required=True, help="Exact SIDER ADR Name")
    p_image.add_argument("--output", help="Output .pt file path")
    p_image.set_defaults(func=cmd_build_image)

    # ─── Inference (Stage 6) ───
    p_infer = subparsers.add_parser("predict", help="Predict ADRs for Novel Drug using DGANet")
    p_infer.add_argument("--name", default="NovelCompound", help="Name of the novel drug")
    p_infer.add_argument("--smiles", required=True, help="Novel Drug SMILES string")
    p_infer.add_argument("--top_k", type=int, default=10, help="Number of Side Effects to retrieve")
    p_infer.add_argument("--verify", action="store_true", help="Cross-reference with PubMed Entrez")
    p_infer.set_defaults(func=cmd_predict)

    args = parser.parse_args()
    setup_logging(args.verbose)

    if not args.command:
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == "__main__":
    main()
