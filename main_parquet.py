import re
import json
import logging
import pandas as pd
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

from tap import Tap
from vllm import LLM, SamplingParams
from huggingface_hub import login

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ParquetPipelineConfig(Tap):
    """Configuration for processing Chat-structured Parquet files"""
    # Input/Output
    input_file: Path = Path("prompts.parquet")
    output_dir: Path = Path("outputs/inference_results")
    
    # Model Settings (matching main.py logic)
    model_name: str = 'Qwen/Qwen3-8B'
    tensor_parallel_size: int = 1 # Adjusted for smaller models, set to 2 if needed
    max_model_len: int = 131_072
    gpu_memory_utilization: float = 0.8
    
    # Generation Settings
    temp: float = 0.05
    top_p: float = 1.0
    max_tokens: int = 32_768
    max_retries: int = 3

def check_translation_present(text: str) -> bool:
    try:
        if re.search(r'\\boxed\{(.*?)\}', text).group(1):
            return True
    except (AttributeError, IndexError):
        pass

    return False

class ParquetChatEngine:
    def __init__(self, config: ParquetPipelineConfig):
        self.config = config
        
        # Initialize vLLM
        self.llm = LLM(
            model=self.config.model_name,
            tensor_parallel_size=self.config.tensor_parallel_size,
            max_model_len=self.config.max_model_len,
            gpu_memory_utilization=self.config.gpu_memory_utilization,
            enforce_eager=True
        )

    def run_inference(self, chat_prompts: list, is_raw_prompt: bool = False) -> list:
        """Processes list of message-dicts using vLLM's chat engine."""
        sampling_params = SamplingParams(
            temperature=self.config.temp,
            top_p=self.config.top_p,
            max_tokens=self.config.max_tokens
        )
        
        # vLLM .chat() expects a list of message lists
        # outputs = self.llm.chat(chat_prompts, sampling_params=sampling_params)

        if is_raw_prompt:
            # Use base generation for forced-thinking closure
            outputs = self.llm.generate(chat_prompts, sampling_params=sampling_params)
        else:
            # Standard chat template generation
            outputs = self.llm.chat(chat_prompts, sampling_params=sampling_params)


        return [output.outputs[0].text for output in outputs]

def main():
    # 1. Setup
    # login(token="")

    args = ParquetPipelineConfig().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 2. Load Parquet
    logger.info(f"Loading data from {args.input_file}")
    df = pd.read_parquet(args.input_file)

    # Ensure 'prompt' is a pure Python list of lists of dicts
    # .tolist() on a Series containing arrays often keeps the internal elements as NumPy arrays.
    # We use .apply(list) to force the internal contents to be Python lists.
    chat_messages = df['prompt'].apply(list).tolist()
    df['inference_model'] = args.model_name

    # 3. Initialize Engine & Run
    engine = ParquetChatEngine(args)

    remaining_indices = list(range(len(df)))
    retry_count = 0

    start_time = datetime.now()

    while remaining_indices and retry_count <= args.max_retries:
        logger.info(f"Iteration {retry_count}: Processing {len(remaining_indices)} items...")
        
        current_prompts = []
        is_retry = retry_count > 0
        
        for idx in remaining_indices:
            if not is_retry:
                # First pass: use the standard Chat messages
                current_prompts.append(df.iloc[idx]['prompt'].tolist())
            else:
                # Retry logic: Force the thinking process to end
                prev_resp = df.at[idx, 'model_response']
                
                if "</think>" in prev_resp:
                    # Case 1: Model finished thinking but failed translation format
                    current_prompts.append(df.iloc[idx]['prompt'].tolist())
                else:
                    # Case 2: Infinite loop or token limit hit before </think>
                    # We take the original prompt + partial thought + forced closure
                    # NOTE: This requires converting the chat list to a raw string
                    raw_conv = engine.llm.get_tokenizer().apply_chat_template(
                        df.iloc[idx]['prompt'].tolist(), 
                        tokenize=False, 
                        add_generation_prompt=True
                    )
                    
                    # Truncate previous thought to ~1000 words to avoid context bloat
                    thought_segment = " ".join(prev_resp.split()[1:1001])
                    # Reconstruct prompt: <original_template><thought_fragment></think>
                    forced_prompt = f"{raw_conv}<think>{thought_segment}</think>"
                    current_prompts.append(forced_prompt)

        # Run inference
        # If it's a retry and we are forcing tags, we use raw string generation
        use_raw = is_retry and any(isinstance(p, str) for p in current_prompts)
        responses = engine.run_inference(current_prompts, is_raw_prompt=use_raw)

        # Update DataFrame and determine next batch
        new_remaining = []
        for i, idx in enumerate(remaining_indices):
            resp_text = responses[i]
            df.at[idx, 'model_response'] = resp_text
            
            if not check_translation_present(resp_text):
                new_remaining.append(idx)
                
        
        # Save intermediate result for this iteration
        save_results(df, args, retry_count)
        
        remaining_indices = new_remaining
        retry_count += 1


    logger.info("Pipeline complete.")
    
    duration = datetime.now() - start_time
    logger.info(f"Finished in {duration}.")


def save_results(df, args, counter):
    input_stem = args.input_file.stem 
    model_stem = args.model_name.split('/')[-1]
    out_file = args.output_dir / f"results_{input_stem}_{model_stem}_v{counter}.json"
    
    def json_serializable(obj):
        if hasattr(obj, 'tolist'): return obj.tolist()
        if isinstance(obj, (pd.Timestamp, datetime)): return obj.isoformat()
        return str(obj)

    final_data = df.to_dict(orient='records')

    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(final_data, f, indent=2, ensure_ascii=False, default=json_serializable)

    logger.info(f"Saved version {counter} to {out_file}")

if __name__ == "__main__":
    main()