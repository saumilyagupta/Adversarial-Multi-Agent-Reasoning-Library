"""
SFT Data Exporter - HuggingFace Dataset and JSONL formats.

Exports SFT examples to:
1. HuggingFace Dataset format (Arrow/Parquet) - for training
2. JSONL format - for inspection and debugging
"""

import os
import json
from pathlib import Path
from typing import List, Dict, Any, Optional

from .aggregator import SFTExample


class SFTExporter:
    """
    Exports SFT examples to HuggingFace Dataset and JSONL formats.
    """
    
    @staticmethod
    def export_jsonl(
        examples: List[SFTExample],
        output_path: str,
        format_type: str = "standard",
    ) -> str:
        """
        Export examples to JSONL format.
        
        Args:
            examples: List of SFTExample objects
            output_path: Output file path
            format_type: "standard" or "training" format
            
        Returns:
            Path to created file
        """
        path_obj = Path(output_path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path_obj, 'w', encoding='utf-8') as f:
            for example in examples:
                if format_type == "training":
                    data = example.to_training_format()
                else:
                    data = example.to_dict()
                
                f.write(json.dumps(data, ensure_ascii=False) + '\n')
        
        return str(path_obj)
    
    @staticmethod
    def export_json(
        examples: List[SFTExample],
        output_path: str,
        format_type: str = "standard",
        indent: int = 2,
    ) -> str:
        """
        Export examples to JSON format.
        
        Args:
            examples: List of SFTExample objects
            output_path: Output file path
            format_type: "standard" or "training" format
            indent: JSON indentation
            
        Returns:
            Path to created file
        """
        path_obj = Path(output_path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        
        data_list = []
        for example in examples:
            if format_type == "training":
                data = example.to_training_format()
            else:
                data = example.to_dict()
            data_list.append(data)
        
        with open(path_obj, 'w', encoding='utf-8') as f:
            json.dump(data_list, f, indent=indent, ensure_ascii=False)
        
        return str(path_obj)
    
    @staticmethod
    def export_huggingface(
        examples: List[SFTExample],
        output_dir: str,
        format_type: str = "standard",
    ) -> str:
        """
        Export examples to HuggingFace Dataset format.
        
        Args:
            examples: List of SFTExample objects
            output_dir: Output directory for dataset
            format_type: "standard" or "training" format
            
        Returns:
            Path to created dataset directory
        """
        try:
            from datasets import Dataset, DatasetDict
        except ImportError:
            raise ImportError(
                "HuggingFace datasets library required. "
                "Install with: pip install datasets"
            )
        
        # Convert examples to dicts
        data_list = []
        for example in examples:
            if format_type == "training":
                data = example.to_training_format()
            else:
                data = example.to_dict()
            
            # Flatten for HuggingFace (instruction + output structure)
            hf_data = {
                "instruction": data["instruction"],
                "output": json.dumps(data["output"]) if isinstance(data["output"], dict) else data["output"],
                "ground_truth": json.dumps(data["ground_truth"]) if isinstance(data["ground_truth"], list) else data["ground_truth"],
            }
            
            # Add metadata if present
            if "metadata" in data:
                hf_data["metadata"] = json.dumps(data["metadata"])
            
            data_list.append(hf_data)
        
        # Create dataset
        dataset = Dataset.from_list(data_list)
        
        # Save to disk
        path_obj = Path(output_dir)
        path_obj.mkdir(parents=True, exist_ok=True)
        
        dataset.save_to_disk(str(path_obj))
        
        return str(path_obj)
    
    @staticmethod
    def export_all(
        examples: List[SFTExample],
        output_dir: str,
        export_hf: bool = True,
        export_jsonl: bool = True,
        format_type: str = "standard",
    ) -> Dict[str, List[str]]:
        """
        Export examples in all requested formats.
        
        Args:
            examples: List of SFTExample objects
            output_dir: Output directory
            export_hf: Export HuggingFace dataset
            export_jsonl: Export JSONL file
            format_type: "standard" or "training" format
            
        Returns:
            Dictionary mapping format to list of created files
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        created_files = {
            "huggingface": [],
            "jsonl": [],
            "json": [],
        }
        
        # Export HuggingFace dataset
        if export_hf:
            try:
                hf_path = SFTExporter.export_huggingface(
                    examples,
                    str(output_path / "hf_dataset"),
                    format_type=format_type,
                )
                created_files["huggingface"].append(hf_path)
                print(f"Exported {len(examples)} examples to HuggingFace dataset: {hf_path}")
            except Exception as e:
                print(f"Error exporting HuggingFace dataset: {e}")
        
        # Export JSONL
        if export_jsonl:
            jsonl_path = SFTExporter.export_jsonl(
                examples,
                str(output_path / f"sft_data.{format_type}.jsonl"),
                format_type=format_type,
            )
            created_files["jsonl"].append(jsonl_path)
            print(f"Exported {len(examples)} examples to JSONL: {jsonl_path}")
        
        # Also export JSON for inspection
        json_path = SFTExporter.export_json(
            examples,
            str(output_path / f"sft_data.{format_type}.json"),
            format_type=format_type,
        )
        created_files["json"].append(json_path)
        print(f"Exported {len(examples)} examples to JSON: {json_path}")
        
        return created_files
    
    @staticmethod
    def export_both_formats(
        examples: List[SFTExample],
        output_dir: str,
        export_hf: bool = True,
        export_jsonl: bool = True,
    ) -> Dict[str, List[str]]:
        """
        Export examples in both standard and training formats.
        
        Args:
            examples: List of SFTExample objects
            output_dir: Output directory
            export_hf: Export HuggingFace dataset
            export_jsonl: Export JSONL files
            
        Returns:
            Dictionary mapping format to list of created files
        """
        all_files = {
            "huggingface": [],
            "jsonl": [],
            "json": [],
        }
        
        # Export standard format
        standard_files = SFTExporter.export_all(
            examples,
            output_dir,
            export_hf=export_hf,
            export_jsonl=export_jsonl,
            format_type="standard",
        )
        
        for fmt, files in standard_files.items():
            all_files[fmt].extend(files)
        
        # Export training format
        training_files = SFTExporter.export_all(
            examples,
            output_dir,
            export_hf=False,  # Only one HF dataset needed
            export_jsonl=export_jsonl,
            format_type="training",
        )
        
        for fmt, files in training_files.items():
            if fmt != "huggingface":  # Skip HF for training format
                all_files[fmt].extend(files)
        
        return all_files

