"""COTExporter - exports COT data to various formats."""

import json
import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Union

from .collector import COTRecord
from .formatter import COTFormatter, FullTraceRecord, ReasoningChainRecord, TrainingExample
from .utils import sanitize_for_json


class COTExporter:
    """
    Exports COT data to JSONL, JSON, and Parquet formats.
    
    Supports exporting:
    - Full trace records
    - Reasoning chain records
    - Training examples
    - All formats together
    """
    
    @staticmethod
    def export_jsonl(
        records: List[Union[COTRecord, Dict[str, Any]]],
        path: str,
        format_type: str = "full_trace",
    ) -> None:
        """
        Export records to JSONL format (one JSON object per line).
        
        Args:
            records: List of COTRecord objects or dicts
            path: Output file path
            format_type: Format to use ("full_trace", "reasoning_chain", "training_example")
        """
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path_obj, 'w', encoding='utf-8') as f:
            for record in records:
                # Convert to dict if needed
                if isinstance(record, COTRecord):
                    if format_type == "full_trace":
                        formatted = COTFormatter.to_full_trace(record)
                    elif format_type == "reasoning_chain":
                        formatted = COTFormatter.to_reasoning_chain(record)
                    elif format_type == "training_example":
                        formatted = COTFormatter.to_training_example(record)
                    else:
                        formatted = record
                    
                    data = formatted.to_dict() if hasattr(formatted, 'to_dict') else record.to_dict()
                else:
                    data = record
                
                # Sanitize and write
                sanitized = sanitize_for_json(data)
                f.write(json.dumps(sanitized, ensure_ascii=False) + '\n')
    
    @staticmethod
    def export_json(
        records: List[Union[COTRecord, Dict[str, Any]]],
        path: str,
        format_type: str = "full_trace",
        indent: int = 2,
    ) -> None:
        """
        Export records to JSON format.
        
        Args:
            records: List of COTRecord objects or dicts
            path: Output file path
            format_type: Format to use
            indent: JSON indentation
        """
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert records to dicts
        data_list = []
        for record in records:
            if isinstance(record, COTRecord):
                if format_type == "full_trace":
                    formatted = COTFormatter.to_full_trace(record)
                elif format_type == "reasoning_chain":
                    formatted = COTFormatter.to_reasoning_chain(record)
                elif format_type == "training_example":
                    formatted = COTFormatter.to_training_example(record)
                else:
                    formatted = record
                
                data = formatted.to_dict() if hasattr(formatted, 'to_dict') else record.to_dict()
            else:
                data = record
            
            data_list.append(sanitize_for_json(data))
        
        # Write JSON
        with open(path_obj, 'w', encoding='utf-8') as f:
            json.dump(data_list, f, indent=indent, ensure_ascii=False)
    
    @staticmethod
    def export_parquet(
        records: List[Union[COTRecord, Dict[str, Any]]],
        path: str,
        format_type: str = "full_trace",
    ) -> None:
        """
        Export records to Parquet format.
        
        Args:
            records: List of COTRecord objects or dicts
            path: Output file path
            format_type: Format to use
        """
        try:
            import pandas as pd
        except ImportError:
            raise ImportError(
                "pandas and pyarrow are required for Parquet export. "
                "Install with: pip install pandas pyarrow"
            )
        
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert to dicts
        data_list = []
        for record in records:
            if isinstance(record, COTRecord):
                if format_type == "full_trace":
                    formatted = COTFormatter.to_full_trace(record)
                elif format_type == "reasoning_chain":
                    formatted = COTFormatter.to_reasoning_chain(record)
                elif format_type == "training_example":
                    formatted = COTFormatter.to_training_example(record)
                else:
                    formatted = record
                
                data = formatted.to_dict() if hasattr(formatted, 'to_dict') else record.to_dict()
            else:
                data = record
            
            data_list.append(sanitize_for_json(data))
        
        # Convert to DataFrame and save
        df = pd.DataFrame(data_list)
        df.to_parquet(path_obj, index=False, engine='pyarrow')
    
    @staticmethod
    def export_all(
        records: List[COTRecord],
        output_dir: str,
        formats: List[str] = None,
        include_all_structures: bool = True,
    ) -> Dict[str, List[str]]:
        """
        Export records in all requested formats and structures.
        
        Args:
            records: List of COTRecord objects
            output_dir: Output directory
            formats: List of formats ["jsonl", "json", "parquet"] (all if None)
            include_all_structures: Export full_trace, reasoning_chain, and training_example
            
        Returns:
            Dict mapping format to list of created files
        """
        if formats is None:
            formats = ["jsonl", "json", "parquet"]
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        created_files = {fmt: [] for fmt in formats}
        
        if include_all_structures:
            structure_types = ["full_trace", "reasoning_chain", "training_example"]
        else:
            structure_types = ["full_trace"]
        
        for format_type in structure_types:
            for fmt in formats:
                filename = f"{format_type}.{fmt}"
                filepath = output_path / filename
                
                try:
                    if fmt == "jsonl":
                        COTExporter.export_jsonl(records, str(filepath), format_type)
                    elif fmt == "json":
                        COTExporter.export_json(records, str(filepath), format_type)
                    elif fmt == "parquet":
                        COTExporter.export_parquet(records, str(filepath), format_type)
                    else:
                        continue
                    
                    created_files[fmt].append(str(filepath))
                    print(f"Exported {len(records)} records to {filepath}")
                    
                except Exception as e:
                    print(f"Error exporting {filepath}: {e}")
        
        return created_files
    
    @staticmethod
    def export_combined(
        records: List[COTRecord],
        output_dir: str,
        formats: List[str] = None,
    ) -> Dict[str, str]:
        """
        Export all structures combined in each format.
        
        Args:
            records: List of COTRecord objects
            output_dir: Output directory
            formats: List of formats (all if None)
            
        Returns:
            Dict mapping format to file path
        """
        if formats is None:
            formats = ["jsonl", "json", "parquet"]
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        created_files = {}
        
        # Format all records with all structures
        formatted_records = []
        for record in records:
            formatted_records.append(COTFormatter.format_all(record))
        
        for fmt in formats:
            filename = f"all_structures.{fmt}"
            filepath = output_path / filename
            
            try:
                if fmt == "jsonl":
                    COTExporter.export_jsonl(formatted_records, str(filepath))
                elif fmt == "json":
                    COTExporter.export_json(formatted_records, str(filepath))
                elif fmt == "parquet":
                    COTExporter.export_parquet(formatted_records, str(filepath))
                else:
                    continue
                
                created_files[fmt] = str(filepath)
                print(f"Exported combined structures to {filepath}")
                
            except Exception as e:
                print(f"Error exporting {filepath}: {e}")
        
        return created_files


