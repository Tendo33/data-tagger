import gc
import json
import os
import shutil
import uuid
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger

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
        
    Raises:
        ValueError: If file path is invalid
        FileNotFoundError: If file doesn't exist
        json.JSONDecodeError: If file contains invalid JSON
    """
    if not jsonl_file_path or not isinstance(jsonl_file_path, str):
        raise ValueError("jsonl_file_path must be a non-empty string")
    
    if not os.path.exists(jsonl_file_path):
        raise FileNotFoundError(f"File not found: {jsonl_file_path}")
    
    if not jsonl_file_path.endswith('.jsonl'):
        raise ValueError("File must have .jsonl extension")
    
    data_list = []
    with open(jsonl_file_path, "r", encoding="utf-8") as file:
        for line_num, line in enumerate(file, 1):
            if line.strip():
                try:
                    json_obj = json.loads(line)
                    data_list.append(json_obj)
                except json.JSONDecodeError as e:
                    raise json.JSONDecodeError(f"Invalid JSON on line {line_num}: {str(e)}", line, line_num)
    return data_list


def load_dataset_from_file(filename: str) -> List[Dict[str, Any]]:
    """Load dataset from JSON or JSONL file.
    
    Args:
        filename: Path to the dataset file
        
    Returns:
        List of dictionaries containing the dataset
        
    Raises:
        ValueError: If file format is not supported or filename is invalid
        FileNotFoundError: If file doesn't exist
        json.JSONDecodeError: If file contains invalid JSON
    """
    if not filename or not isinstance(filename, str):
        raise ValueError("filename must be a non-empty string")
    
    if not os.path.exists(filename):
        raise FileNotFoundError(f"File not found: {filename}")
    
    if filename.endswith(".json"):
        try:
            with open(filename, "r", encoding="utf-8") as file:
                data = json.load(file)
                if not isinstance(data, list):
                    raise ValueError("JSON file must contain a list of objects")
                return data
        except json.JSONDecodeError as e:
            raise json.JSONDecodeError(f"Invalid JSON in file: {str(e)}", e.doc, e.pos)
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
        # Clean up the LLM object first
        if hasattr(llm, 'cleanup') and callable(llm.cleanup):
            llm.cleanup()
        
        # Set LLM object to None to help garbage collection
        if hasattr(llm, 'llm_engine'):
            llm.llm_engine = None
        
        # Clean up VLLM distributed environment
        if VLLM_AVAILABLE:
            destroy_model_parallel()
            destroy_distributed_environment()
        
        # Force garbage collection multiple times to ensure cleanup
        for _ in range(2):
            gc.collect()
        
        # Clear CUDA cache if torch is available
        if TORCH_AVAILABLE and torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            
            # Log memory usage after cleanup
            memory_allocated = torch.cuda.memory_allocated()
            memory_reserved = torch.cuda.memory_reserved()
            logger.debug(f"GPU memory after cleanup - Allocated: {memory_allocated/1024**2:.1f}MB, Reserved: {memory_reserved/1024**2:.1f}MB")
            
    except (ImportError, AttributeError, RuntimeError) as e:
        # Don't raise exceptions during cleanup to avoid masking original errors
        logger.debug(f"GPU memory cleanup warning: {str(e)}")
    except Exception as e:
        # Log unexpected errors but don't raise to avoid masking original errors
        logger.warning(f"Unexpected error during GPU memory cleanup: {str(e)}")


def get_gpu_memory_usage() -> Dict[str, float]:
    """Get current GPU memory usage statistics.
    
    Returns:
        Dictionary with memory usage information in MB
    """
    if not TORCH_AVAILABLE or not torch.cuda.is_available():
        return {"available": 0.0, "allocated": 0.0, "reserved": 0.0}
    
    try:
        return {
            "available": torch.cuda.get_device_properties(0).total_memory / 1024**2,
            "allocated": torch.cuda.memory_allocated() / 1024**2,
            "reserved": torch.cuda.memory_reserved() / 1024**2,
        }
    except Exception as e:
        logger.warning(f"Failed to get GPU memory usage: {str(e)}")
        return {"available": 0.0, "allocated": 0.0, "reserved": 0.0}


def optimize_batch_size_based_on_memory(dataset_size: int, sample_size: int = 100) -> int:
    """Optimize batch size based on available GPU memory.
    
    Args:
        dataset_size: Total size of the dataset
        sample_size: Number of samples to use for memory estimation
        
    Returns:
        Optimized batch size
    """
    if not TORCH_AVAILABLE or not torch.cuda.is_available():
        return 32  # Default conservative batch size
    
    try:
        # Get current memory usage
        memory_info = get_gpu_memory_usage()
        available_memory = memory_info["available"] - memory_info["allocated"]
        
        # Reserve 20% memory for safety
        safe_memory = available_memory * 0.8
        
        # Estimate memory per sample (rough approximation)
        # This is a simplified calculation - real estimation would require actual sampling
        estimated_memory_per_sample = 2.0  # MB per sample (rough estimate)
        
        # Calculate optimal batch size
        optimal_batch_size = int(safe_memory / estimated_memory_per_sample)
        
        # Clamp to reasonable bounds
        optimal_batch_size = max(1, min(optimal_batch_size, 128))
        
        logger.info(f"Optimized batch size: {optimal_batch_size} based on {safe_memory:.1f}MB available memory")
        return optimal_batch_size
        
    except Exception as e:
        logger.warning(f"Failed to optimize batch size: {str(e)}, using default")
        return 32
