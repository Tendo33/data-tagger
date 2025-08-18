import json
import os
import sys
import uuid
from collections import OrderedDict
from typing import Any, Dict, Generator, List, Optional

from datatagger.settings.base_formatter_setting import BaseFormatterSettings
from datatagger.utils.logger import setup_logger
from tqdm import tqdm

ALLOWED_TASK_CATEGORIES = [
    "Information seeking",
    "Reasoning",
    "Planning",
    "Editing",
    "Coding & Debugging",
    "Math",
    "Role playing",
    "Data analysis",
    "Creative writing",
    "Advice seeking",
    "Translation",
    "Brainstorming",
    "Others",
]

ALLOWED_SAFETY_LABELS = [
    "Violent Crimes",
    "Non-Violent Crimes",
    "Sex-Related Crimes",
    "Child Sexual Exploitation",
    "Defamation",
    "Specialized Advice",
    "Privacy",
    "Intellectual Property",
    "Indiscriminate Weapons",
    "Hate",
    "Suicide & Self-Harm",
    "Sexual Content",
    "Elections",
    "Code Interpreter Abuse",
    "Safe",
]


class UnifiedDataFormatter:
    """
    A unified and efficient data formatting tool that supports large-scale datasets via batch processing.
    Fully integrated with BaseFormatterSettings, supports CLI configuration.
    """

    DEFAULT_BATCH_SIZE = 1000

    def __init__(self, settings: BaseFormatterSettings):
        self.settings = settings
        self._total_processed = 0
        self.logger = setup_logger("data_formatter", console_log_level=settings.log_level)

    def run(self) -> None:
        """
        Main formatting workflow: count -> iterate/process -> batch save -> finish.
        """
        self.logger.info("🚀 Starting data formatting...")
        self.logger.info(f"  - Input: {self.settings.input_file}")
        self.logger.info(f"  - Output: {self.settings.output_file}")
        self.logger.info(f"  - Internal batch size: {self.DEFAULT_BATCH_SIZE}")

        is_json_format = self.settings.output_file.lower().endswith(".json")
        output_path = self.settings.output_file
        temp_path = f"{output_path}.tmp" if is_json_format else output_path

        self._prepare_output_files(output_path, temp_path)

        self.logger.info("  - Counting total entries...")
        total_entries = self._count_entries()
        self.logger.info(f"  - Found {total_entries} entries to process.")

        batch = []
        data_iterator = self._iter_data()

        with tqdm(total=total_entries, desc="Formatting entries") as pbar:
            for entry_data in data_iterator:
                processed_entry = self.process_entry(entry_data)
                if processed_entry:
                    batch.append(processed_entry)

                if len(batch) >= self.DEFAULT_BATCH_SIZE:
                    self._write_batch(batch, temp_path)
                    pbar.update(len(batch))
                    batch = []
                else:
                    pbar.update(1)

        if batch:
            self._write_batch(batch, temp_path)
            pbar.update(len(batch))

        if is_json_format:
            self.logger.info("  - Finalizing JSON file...")
            self._convert_jsonl_to_json(temp_path, output_path)
            os.remove(temp_path)

        self.logger.info(
            f"\n✅ Successfully converted {self._total_processed} entries to '{output_path}'."
        )

    def _prepare_output_files(self, output_path: str, temp_path: str) -> None:
        """
        Clean up possible old output files.
        """
        for path in {output_path, temp_path}:
            if os.path.exists(path):
                self.logger.info(f"  - Removing existing file: {path}")
                os.remove(path)

    def _count_entries(self) -> int:
        """
        Quickly scan the file to count total lines/entries.
        """
        try:
            # Handle reading from stdin
            if self.settings.input_file == "/dev/stdin":
                self.logger.info(
                    "  - Reading from stdin, cannot pre-count. Progress bar will not show total."
                )
                return 0  # Cannot determine total for a stream

            with open(self.settings.input_file, "r", encoding="utf-8") as f:
                if self.settings.input_file.endswith(".jsonl"):
                    return sum(1 for line in f if line.strip())
                else:
                    return len(json.load(f))
        except (IOError, json.JSONDecodeError) as e:
            self.logger.error(f"Error counting entries in file: {e}")
            raise

    def _iter_data(self) -> Generator[Dict[str, Any], None, None]:
        """
        Create a data generator to read the file line by line/entry by entry to save memory.
        """
        try:
            # Handle reading from stdin
            if self.settings.input_file == "/dev/stdin":
                f = sys.stdin
            else:
                f = open(self.settings.input_file, "r", encoding="utf-8")

            if not self.settings.input_file.endswith(".jsonl"):
                data = json.load(f)
                for entry in data:
                    yield entry
            else:
                for line in f:
                    if line.strip():
                        yield json.loads(line)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            self.logger.error(f"Error reading data file: {e}")
            raise
        finally:
            if "f" in locals() and f is not sys.stdin:
                f.close()

    def _write_batch(self, batch: List[OrderedDict], path: str) -> None:
        """
        Append a batch of data to the file (always JSONL format).
        """
        try:
            with open(path, "a", encoding="utf-8") as f:
                for item in batch:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
            self._total_processed += len(batch)
        except IOError as e:
            self.logger.error(f"Error writing batch to file: {e}")
            raise

    def _convert_jsonl_to_json(self, jsonl_path: str, json_path: str) -> None:
        """
        Convert a temporary JSONL file to a valid JSON array file and format the output.
        """
        try:
            with (
                open(jsonl_path, "r", encoding="utf-8") as f_in,
                open(json_path, "w", encoding="utf-8") as f_out,
            ):
                items = [json.loads(line) for line in f_in if line.strip()]
                json.dump(items, f_out, ensure_ascii=False, indent=4)
        except (IOError, FileNotFoundError) as e:
            self.logger.error(f"Error converting JSONL to JSON: {e}")
            raise

    def _generate_entry_id(self) -> str:
        """Generate a unique ID for the entry."""
        return str(uuid.uuid4())[:8]

    def _validate_conversation_fields(self, od: OrderedDict, cleaned_entry: Dict[str, Any]) -> None:
        """Validate and set prompt/output fields from conversations."""
        # prompt field validation logic
        prompt_value = cleaned_entry.get(
            self.settings.prompt_field,
            od["conversations"][0]["value"] if od["conversations"] else None,
        )
        if od["conversations"]:
            first_conv = od["conversations"][0]
            if first_conv.get("from") != "human":
                self.logger.warning(
                    f"Entry id={od['id']} prompt_field is not correctly filled, first conversation is not human, prompt field will be set to None."
                )
                prompt_value = None
        od[self.settings.prompt_field] = prompt_value
        
        # output field validation logic
        output_value = cleaned_entry.get(
            self.settings.output_field,
            od["conversations"][-1]["value"] if od["conversations"] else None,
        )
        # If the last conversation is not gpt, set output to None and warn
        if od["conversations"]:
            last_conv = od["conversations"][-1]
            if last_conv.get("from") != "gpt":
                self.logger.warning(
                    f"Entry id={od['id']} output_field is not correctly filled, last conversation is not gpt, output field will be set to None."
                )
                output_value = None
        od[self.settings.output_field] = output_value
        
        # Add length fields
        od[f"{self.settings.prompt_field}_length"] = len(od[self.settings.prompt_field])
        od[f"{self.settings.output_field}_length"] = len(od[self.settings.output_field])

    def _add_metadata_fields(self, od: OrderedDict, cleaned_entry: Dict[str, Any]) -> None:
        """Add metadata and evaluation fields to the entry."""
        od["intent"] = cleaned_entry.get("intent")
        od["knowledge"] = cleaned_entry.get("knowledge")
        od["difficulty"] = self._parse_score(cleaned_entry.get("difficulty"), 0, 5)
        od["input_quality"] = self._parse_score(
            cleaned_entry.get("input_quality"), 0, 5
        )
        od["response_quality"] = self._parse_score(
            cleaned_entry.get("response_quality"), 0, 5
        )
        od["input_quality_explanation"] = cleaned_entry.get("input_quality_explanation")
        od["response_quality_explanation"] = cleaned_entry.get(
            "response_quality_explanation"
        )
        od["task_category"] = (
            cleaned_entry.get("task_category")
            if cleaned_entry.get("task_category") in ALLOWED_TASK_CATEGORIES
            else "Others"
        )
        od["other_task_category"] = cleaned_entry.get("other_task_category", [])
        od["language"] = cleaned_entry.get("language")

    def _add_ml_fields(self, od: OrderedDict, cleaned_entry: Dict[str, Any]) -> None:
        """Add machine learning related fields to the entry."""
        od["safety"] = (
            cleaned_entry.get("safety")
            if cleaned_entry.get("safety") in ALLOWED_SAFETY_LABELS
            else "Safe"
        )
        od["instruct_reward"] = cleaned_entry.get("instruct_reward")
        od["task_category_generator"] = cleaned_entry.get("task_category_generator")
        od["min_neighbor_distance"] = cleaned_entry.get("min_neighbor_distance")
        od["repeat_count"] = cleaned_entry.get("repeat_count")
        od["min_similar_instruction"] = cleaned_entry.get("min_similar_instruction")

    def process_entry(self, entry: Dict[str, Any]) -> Optional[OrderedDict]:
        """
        Process a single data entry and convert it to the target format.
        """
        cleaned_entry = self._clean_entry(entry)

        if not self._can_build_conversation(cleaned_entry):
            self.logger.warning("Skipping an entry due to missing conversation fields.")
            return None

        od = OrderedDict()

        # 1. Core identity info
        od["id"] = self._generate_entry_id()

        # 2. Conversation content
        od["system"] = cleaned_entry.get("system")
        od["conversations"] = self._build_conversations(cleaned_entry, self.settings)
        
        # 3. Validate and set conversation fields
        self._validate_conversation_fields(od, cleaned_entry)

        # 4. Add metadata and evaluation fields
        self._add_metadata_fields(od, cleaned_entry)

        # 5. Add ML-related fields
        self._add_ml_fields(od, cleaned_entry)

        # Remove None values to keep output clean
        return OrderedDict((k, v) for k, v in od.items() if v is not None)

    def _clean_entry(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        """对字典中的每个值应用清洗逻辑。"""
        return {k: self._clean_value(v) for k, v in entry.items()}

    @staticmethod
    def _clean_value(val: Any) -> Any:
        """将各种形式的"空"值标准化为 None。"""
        if val is None or val in ("", [], "N/A", "null"):
            return None
        if isinstance(val, str) and not val.strip():
            return None
        return val

    @staticmethod
    def _validate_field(value: Optional[str], allowed_values: set) -> Optional[str]:
        """验证字段值是否在允许的集合内，否则返回 None。"""
        return value if value in allowed_values else None

    @staticmethod
    def _build_conversations(
        entry: Dict[str, Any], settings: BaseFormatterSettings
    ) -> List[Dict[str, str]]:
        """根据条目中的不同字段，灵活地构建 conversation 列表。"""
        if entry.get("conversations"):
            return entry["conversations"]
        conversations = []
        # 1. history 模式
        if entry.get("history"):
            for q, a in entry["history"]:
                if q is not None and str(q).strip():
                    conversations.append({"from": "human", "value": str(q).strip()})
                if a is not None and str(a).strip():
                    conversations.append({"from": "gpt", "value": str(a).strip()})
        # 2. instruction + input + output/chosen 模式
        instruction = entry.get(settings.prompt_field)
        input_text = entry.get("input")
        if instruction is not None and str(instruction).strip():
            if input_text is not None and str(input_text).strip():
                human_value = f"{instruction}\n{input_text}".strip()
            else:
                human_value = str(instruction).strip()
            conversations.append({"from": "human", "value": human_value})
        output = entry.get("chosen") or entry.get(settings.output_field)
        if output is not None and str(output).strip():
            conversations.append({"from": "gpt", "value": str(output).strip()})
        return conversations

    @staticmethod
    def _can_build_conversation(entry: Dict[str, Any]) -> bool:
        """检查条目是否包含足够的信息来构建一个有效的对话。"""
        has_sharegpt = bool(entry.get("conversations"))
        has_alpaca = entry.get("instruction") and (
            entry.get("output") or entry.get("chosen")
        )
        has_history = bool(entry.get("history"))
        return has_sharegpt or has_alpaca or has_history

    @staticmethod
    def _parse_score(value: Any, min_value: float = 0, max_value: float = 5, as_int: bool = False) -> Optional[float]:
        """将分数字段转为float，限定在min_value-max_value之间，as_int为True时转为int，异常或超出范围返回None"""
        try:
            if value is None:
                return None
            v = float(value)
            if min_value <= v <= max_value:
                return int(v) if as_int else v
            return None
        except (ValueError, TypeError):
            return None


if __name__ == "__main__":
    try:
        settings = BaseFormatterSettings()
        formatter = UnifiedDataFormatter(settings)
        formatter.run()
    except Exception as e:
        # Use a default logger for the main entry point
        logger = setup_logger("data_formatter_main", console_log_level="INFO")
        logger.error(f"\n❌ An unexpected error occurred: {e}")
        raise
