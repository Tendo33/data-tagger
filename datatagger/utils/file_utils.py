import gc
import json
import os
import shutil
import uuid
from typing import Any, Dict, List, Optional, Tuple

# Optional imports for GPU memory management
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
    )
    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False


class CheckpointManager:
    """Manages checkpoint data and state files for resumable processing.
    
    This class handles saving and loading of processing checkpoints, allowing
    long-running tasks to be resumed from the last saved state.
    """
    
    def __init__(self, data_file: str, state_file: str) -> None:
        """Initialize the checkpoint manager.
        
        Args:
            data_file: Path to the file containing processed data
            state_file: Path to the file containing processing state
        """
        self.data_file = data_file
        self.state_file = state_file

    def save(self, dataset: List[Dict[str, Any]], current_index: int) -> None:
        """Save checkpoint data and state.
        
        Args:
            dataset: List of processed data items
            current_index: Current processing index in the dataset
        """
        tmp_data_file = self.data_file + ".tmp"
        tmp_state_file = self.state_file + ".tmp"
        # 只保存已处理部分
        with open(tmp_data_file, "w", encoding="utf-8") as f:
            json.dump(dataset[:current_index], f, ensure_ascii=False, indent=2)
        with open(tmp_state_file, "w", encoding="utf-8") as f:
            json.dump({"current_index": current_index}, f)
        shutil.move(tmp_data_file, self.data_file)
        shutil.move(tmp_state_file, self.state_file)

    def load(self) -> Optional[Tuple[List[Dict[str, Any]], int]]:
        """Load checkpoint data and state.
        
        Returns:
            Tuple of (processed_data, current_index) if checkpoint exists,
            None if no checkpoint is found
        """
        if not (os.path.exists(self.data_file) and os.path.exists(self.state_file)):
            return None
        with open(self.state_file, "r", encoding="utf-8") as f:
            state = json.load(f)
        current_index = state.get("current_index", 0)
        with open(self.data_file, "r", encoding="utf-8") as f:
            processed_data = json.load(f)
        return processed_data, current_index

    def cleanup(self) -> None:
        """Clean up checkpoint files.
        
        Removes both data and state checkpoint files.
        """
        for f in [self.data_file, self.state_file]:
            if os.path.exists(f):
                os.remove(f)


# File I/O utilities
def load_jsonl_to_list(jsonl_file_path: str) -> List[Dict[str, Any]]:
    """Load JSONL file into a list of dictionaries.
    
    Args:
        jsonl_file_path: Path to the JSONL file
        
    Returns:
        List of dictionaries parsed from the JSONL file
    """
    data_list = []
    with open(jsonl_file_path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                json_obj = json.loads(line)
                data_list.append(json_obj)
    return data_list


def load_dataset_from_file(filename: str) -> List[Dict[str, Any]]:
    """Load dataset from JSON or JSONL file.
    
    Args:
        filename: Path to the dataset file
        
    Returns:
        List of dictionaries containing the dataset
        
    Raises:
        ValueError: If file format is not supported
    """
    if filename.endswith(".json"):
        with open(filename, "r", encoding="utf-8") as file:
            return json.load(file)
    elif filename.endswith(".jsonl"):
        return load_jsonl_to_list(filename)
    else:
        raise ValueError("Invalid file format. Please provide a .json or .jsonl file.")


def save_dataset(data: List[Dict[str, Any]], file_path: str, ext: str = ".jsonl") -> None:
    """Save dataset to JSON or JSONL file.
    
    Args:
        data: List of dictionaries to save
        file_path: Path to the output file
        ext: File extension (.jsonl or .json)
        
    Raises:
        ValueError: If file format is not supported
    """
    if ext == ".jsonl":
        with open(file_path, "w", encoding="utf-8") as file:
            for obj in data:
                file.write(json.dumps(obj, ensure_ascii=False) + "\n")
    elif ext == ".json":
        with open(file_path, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
    else:
        raise ValueError("Invalid file format. Please provide a .json or .jsonl file.")


def generate_uuid(name: str) -> str:
    """Generate a UUID based on a name string.
    
    Args:
        name: String to generate UUID from
        
    Returns:
        UUID string generated from the name
    """
    namespace = uuid.NAMESPACE_DNS
    return str(uuid.uuid5(namespace, name))


def release_gpu_memory(llm: Any) -> None:
    """Release GPU memory to prevent memory leaks.
    
    This function safely releases GPU memory by properly cleaning up
    VLLM distributed environments and clearing CUDA cache.
    
    Args:
        llm: VLLM model or object to clean up
    """
    try:
        # Clean up VLLM distributed environment
        if VLLM_AVAILABLE:
            destroy_model_parallel()
            destroy_distributed_environment()
        
        # Clean up the LLM object if it has a cleanup method
        if hasattr(llm, 'cleanup') and callable(llm.cleanup):
            llm.cleanup()
        
        # Force garbage collection
        gc.collect()
        
        # Clear CUDA cache if torch is available
        if TORCH_AVAILABLE and torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            
    except Exception as e:
        # Don't raise exceptions during cleanup to avoid masking original errors
        pass
