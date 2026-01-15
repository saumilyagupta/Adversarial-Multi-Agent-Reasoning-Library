"""
SFT Data Generation Pipeline - Main Entry Point

Generates Supervised Fine-Tuning data from TeleLogs dataset using:
1. Multi-agent generation with contradiction/elimination strategies
2. Majority voting and filtering (σ(τ_i) = c_i)
3. 3-task format aggregation
4. Export to HuggingFace Dataset and JSONL

Based on Fig. 3 of the TeleLogs paper.
"""

import os
import sys
import re
import argparse
from typing import Optional, List, Dict, Any

# Setup paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from .config import SFTConfig, LLM_PARAMS
from .multi_agent import MultiAgentGenerator
from .majority_voting import MajorityVoting
from .aggregator import TaskAggregator
from .exporter import SFTExporter


# =============================================================================
# DATASET LOADING
# =============================================================================

def load_telelogs_dataset(
    split: str = "train",
    limit: Optional[int] = None,
    from_disk: bool = True,
    disk_path: str = "telelogs_data",
) -> List[Dict[str, Any]]:
    """
    Load the TeleLogs dataset from Hugging Face or local disk.
    
    Args:
        split: Dataset split to load ("train" or "test")
        limit: Optional limit on number of samples to load
        from_disk: If True, load from local disk (faster). If False, download from HF.
        disk_path: Path to local dataset if from_disk=True
        
    Returns:
        List of dictionaries with 'query', 'ground_truth', and 'metadata'
    """
    try:
        from datasets import load_dataset, load_from_disk
    except ImportError:
        raise ImportError("Please install datasets: pip install datasets")
    
    print(f"Loading TeleLogs dataset (split: {split})...")
    
    if from_disk and os.path.exists(disk_path):
        print(f"  Loading from local disk: {disk_path}")
        dataset = load_from_disk(disk_path)[split]
    else:
        print(f"  Downloading from Hugging Face: netop/TeleLogs")
        dataset = load_dataset("netop/TeleLogs", split=split)
    
    samples = []
    for i, item in enumerate(dataset):
        if limit and i >= limit:
            break
        
        # TeleLogs uses 'question' and 'answer' fields
        query = item.get("question", str(item))
        
        # Extract ground truth root cause(s) - format: "C1" or "C1, C3"
        ground_truth_raw = item.get("answer", "")
        ground_truth = extract_root_causes(ground_truth_raw)
        
        samples.append({
            "id": f"telelogs_{split}_{i}",
            "query": query,
            "ground_truth": ground_truth,
            "ground_truth_raw": ground_truth_raw,
            "metadata": {
                "source": "TeleLogs",
                "split": split,
                "index": i,
            }
        })
    
    print(f"Loaded {len(samples)} samples from TeleLogs {split} split")
    return samples


def extract_root_causes(text: str) -> List[str]:
    """
    Extract root cause labels (C1-C8) from text.
    
    Args:
        text: Raw text containing root cause(s)
        
    Returns:
        List of root cause labels like ["C1", "C3"]
    """
    if not text:
        return []
    
    # Find all C1-C8 patterns
    pattern = r'\b[Cc]([1-8])\b'
    matches = re.findall(pattern, str(text))
    
    # Normalize to uppercase format
    causes = [f"C{m}" for m in matches]
    
    # Remove duplicates while preserving order
    seen = set()
    unique_causes = []
    for c in causes:
        if c not in seen:
            seen.add(c)
            unique_causes.append(c)
    
    return unique_causes


# =============================================================================
# SFT GENERATION PIPELINE
# =============================================================================

def generate_sft_data(
    config: SFTConfig,
) -> List[Dict[str, Any]]:
    """
    Generate SFT data using the full pipeline.
    
    Args:
        config: SFTConfig with all parameters
        
    Returns:
        List of SFT example dictionaries
    """
    print("\n" + "="*70)
    print("SFT Data Generation Pipeline")
    print("="*70)
    print(f"Dataset: {config.dataset_path} (split: {config.split})")
    print(f"Output: {config.output_dir}")
    print(f"Limit: {config.limit or 'All samples'}")
    print("="*70 + "\n")
    
    # Step 1: Load dataset
    samples = load_telelogs_dataset(
        split=config.split,
        limit=config.limit,
        disk_path=config.dataset_path,
    )
    
    if not samples:
        print("No samples loaded. Exiting.")
        return []
    
    # Step 2: Initialize components
    print("\n[Pipeline] Initializing components...")
    generator = MultiAgentGenerator(
        llm_params=config.llm_params,
        verbose=config.verbose,
    )
    voting = MajorityVoting(
        min_correct_trajectories=config.min_correct_trajectories,
        verbose=config.verbose,
    )
    aggregator = TaskAggregator(verbose=config.verbose)
    
    # Step 3: Generate trajectories
    print(f"\n[Pipeline] Generating trajectories from {len(samples)} samples...")
    multi_agent_results = []
    queries = []
    
    for i, sample in enumerate(samples):
        if config.verbose:
            print(f"\n[{i+1}/{len(samples)}] Processing: {sample['id']}")
            print(f"  Ground Truth: {sample['ground_truth']}")
        
        try:
            result = generator.generate(
                query=sample["query"],
                ground_truth=sample["ground_truth"],
            )
            # Store query in metadata for aggregator
            result.metadata["query"] = sample["query"]
            multi_agent_results.append(result)
            queries.append(sample["query"])
            
        except Exception as e:
            print(f"  Error generating trajectories: {e}")
            continue
    
    if not multi_agent_results:
        print("No trajectories generated. Exiting.")
        return []
    
    # Step 4: Majority voting and filtering
    print(f"\n[Pipeline] Voting and filtering {len(multi_agent_results)} results...")
    voting_results = voting.process_batch(multi_agent_results)
    
    if not voting_results:
        print("No samples passed filtering. Exiting.")
        voting.print_stats()
        return []
    
    # Step 5: Aggregate into SFT format
    print(f"\n[Pipeline] Aggregating {len(voting_results)} filtered results...")
    sft_examples = aggregator.aggregate_batch(voting_results, queries=queries)
    
    if not sft_examples:
        print("No SFT examples created. Exiting.")
        return []
    
    # Step 6: Export
    print(f"\n[Pipeline] Exporting {len(sft_examples)} SFT examples...")
    created_files = SFTExporter.export_both_formats(
        examples=sft_examples,
        output_dir=config.output_dir,
        export_hf=config.export_hf,
        export_jsonl=config.export_jsonl,
    )
    
    # Print statistics
    print("\n" + "="*70)
    print("Pipeline Statistics")
    print("="*70)
    voting.print_stats()
    print(f"\nSFT Examples Created: {len(sft_examples)}")
    print(f"Output Directory: {config.output_dir}")
    print("\nCreated Files:")
    for fmt, files in created_files.items():
        if files:
            print(f"  {fmt.upper()}:")
            for filepath in files:
                print(f"    - {filepath}")
    print("="*70)
    
    # Return as dicts for programmatic access
    return [ex.to_dict() for ex in sft_examples]


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def main():
    """Main function with CLI."""
    parser = argparse.ArgumentParser(
        description="Generate SFT data from TeleLogs dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate from train split (all samples)
  python sft_generator/generate_sft.py --split train --output sft_data/
  
  # Generate from test split (first 10 samples)
  python sft_generator/generate_sft.py --split test --limit 10 --output sft_data/
  
  # Verbose mode
  python sft_generator/generate_sft.py --split train --output sft_data/ --verbose
        """
    )
    
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "test"],
        help="Dataset split to use (default: train)",
    )
    
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of samples to process (default: all)",
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="sft_data",
        help="Output directory for SFT data (default: sft_data)",
    )
    
    parser.add_argument(
        "--dataset-path",
        type=str,
        default="telelogs_data",
        help="Path to TeleLogs dataset (default: telelogs_data)",
    )
    
    parser.add_argument(
        "--min-correct",
        type=int,
        default=1,
        help="Minimum correct trajectories required to keep sample (default: 1)",
    )
    
    parser.add_argument(
        "--no-hf",
        action="store_true",
        help="Skip HuggingFace dataset export",
    )
    
    parser.add_argument(
        "--no-jsonl",
        action="store_true",
        help="Skip JSONL export",
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed progress",
    )
    
    args = parser.parse_args()
    
    # Create config
    config = SFTConfig(
        dataset_path=args.dataset_path,
        split=args.split,
        limit=args.limit,
        output_dir=args.output,
        export_hf=not args.no_hf,
        export_jsonl=not args.no_jsonl,
        min_correct_trajectories=args.min_correct,
        verbose=args.verbose,
    )
    
    # Generate SFT data
    try:
        examples = generate_sft_data(config)
        
        if examples:
            print(f"\n✓ Successfully generated {len(examples)} SFT examples!")
            print(f"  Output: {config.output_dir}")
        else:
            print("\n✗ No SFT examples generated.")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

