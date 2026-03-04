import os
import json
import re
import logging
import numpy as np
import pylcs
from pathlib import Path
from typing import Literal, Optional, List, Dict, Any
from textwrap import dedent
from datetime import datetime

from tap import Tap
from tqdm import tqdm
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import LatexTextSplitter, TokenTextSplitter
from langchain_community.vectorstores import Chroma
from vllm import LLM, SamplingParams
from huggingface_hub import login

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Global constants
LANG_MAP = {
    'kvg': 'Kalamang',
    'eng': 'English'
}

# Default hub IDs
MODEL_MAP_HF = {
    'Qwen2.5-7B-Instruct-1M': 'Qwen/Qwen2.5-7B-Instruct-1M',
    'Qwen2.5-14B-Instruct-1M': 'Qwen/Qwen2.5-14B-Instruct-1M',
    'Qwen3-4B': 'Qwen/Qwen3-4B',
    'Qwen3-8B': 'Qwen/Qwen3-8B',
    'Qwen3-14B': 'Qwen/Qwen3-14B',
    'Qwen3-4B-Base': 'Qwen/Qwen3-4B-Base',
}

class PipelineConfig(Tap):
    """Configuration for the Translation Pipeline"""
    
    # General
    debug: bool = False
    direction: Literal['ke', 'ek'] = 'ke'  # ke: Kalamang -> English, ek: English -> Kalamang
    src_lang: Optional[str] = None
    trg_lang: Optional[str] = None
    output_dir: Path = Path('outputs')
    
    # Paths
    base_path: Path = Path("./mtob") 
    train_examples_file: Optional[Path] = None
    test_examples_file: Optional[Path] = None
    wordlist_path: Optional[Path] = None
    book_path: Optional[Path] = None
    
    # Model Settings (vLLM)
    model_name: str = 'Qwen3-4B-Base'
    model_path: Optional[Path] = None  # overrides HF ID if set
    tensor_parallel_size: int = 2
    max_model_len: Optional[int] = None
    gpu_memory_utilization: float = 0.8
    
    # Generation Settings
    temp: float = 0.05
    top_p: float = 1.0
    max_tokens: int = 256
    
    # Retrieval / RAG Settings
    use_reference_wordlist: bool = False
    use_reference_sentences: bool = False
    use_reference_book_passages: bool = False
    num_reference_words: int = 2
    num_reference_sentences: int = 2
    num_reference_passages: int = 2
    book_retrieval_type: Literal["embedding", "lcs"] = "lcs"
    book_type: Literal['txt', 'tex', 'md'] = 'md'
    book_chunk_size: int = 512
    embedding_model_name: str = 'Qwen/Qwen3-Embedding-0.6B'

    def process_args(self) -> None:
        """Post-processing of arguments."""
        # Set default paths if not provided
        if not self.train_examples_file:
            self.train_examples_file = self.base_path / "splits/train_examples.json"
        if not self.test_examples_file:
            self.test_examples_file = self.base_path / f"splits/test_examples_{self.direction}.json"
        if not self.wordlist_path:
            self.wordlist_path = self.base_path / "resources/wordlist.json"
        if not self.book_path:
            self.book_path = self.base_path / f"resources/grammar_book.{self.book_type}"

        # Set Languages
        if self.src_lang is None or self.trg_lang is None:
            if self.direction == 'ke':
                self.src_lang, self.trg_lang = 'kvg', 'eng'
            else:
                self.src_lang, self.trg_lang = 'eng', 'kvg'

        # Set max model length defaults if not provided
        if self.max_model_len is None:
            defaults = {'Qwen2.5-7B-Instruct-1M': 250_000, 'Qwen3-4B': 128_000}
            self.max_model_len = defaults.get(self.model_name, 32_768)
            

# --- Helper Utilities ---
def extract_json_translation(text: str) -> str:
    """Robustly extracts translation from model output."""
    match = re.search(r'\{\s*"translation"\s*:\s*"([^"]*)', text, re.DOTALL)
    if match:
        return match.group(1)
    
    try:
        clean_text = text.replace("```json", "").replace("```", "").strip()
        data = json.loads(clean_text)
        if isinstance(data, dict) and "translation" in data:
            return data["translation"]
    except json.JSONDecodeError:
        pass
        
    return ""

# --- Components ---

class ResourceManager:
    """Handles loading of Datasets, Books, and Wordlists."""
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.wordlist = {}
        self.ref_sentences = []
        self.documents = []
        
    def load_resources(self):
        logger.info("Loading resources...")
        
        # 1. Load Wordlist
        if self.config.use_reference_wordlist and self.config.wordlist_path.exists():
            with open(self.config.wordlist_path, 'r') as f:
                self.wordlist = json.load(f)

        # 2. Load Reference Sentences
        if self.config.use_reference_sentences and self.config.train_examples_file.exists():
            with open(self.config.train_examples_file, 'r') as f:
                raw_train = json.load(f)
            self.ref_sentences = [
                {
                    'source': e['original' if self.config.direction == 'ek' else 'translation'], 
                    'translation': e['translation' if self.config.direction == 'ek' else 'original'],
                } for e in raw_train if 'big-bench-canary' not in e
            ]

        # 3. Load Book/Grammar
        if self.config.use_reference_book_passages and self.config.book_path.exists():
            self._load_book()
            
    def _load_book(self):
        logger.info(f"Loading book from {self.config.book_path}")
        if self.config.book_type == 'latex':
            loader = TextLoader(str(self.config.book_path))
            splitter = LatexTextSplitter()
        else:
            loader = TextLoader(str(self.config.book_path))
            splitter = TokenTextSplitter(chunk_size=self.config.book_chunk_size, chunk_overlap=self.config.book_chunk_size // 2)
        
        self.documents = loader.load_and_split(text_splitter=splitter)

    def get_test_data(self) -> List[Dict]:
        with open(self.config.test_examples_file, 'r') as f:
            data = json.load(f)

        return [
        {
            'source': e['original'], 
            'translation': e['translation'], 
            'ground_truth': e['ground_truth'],
        } for e in data if 'big-bench-canary' not in e]


class Retriever:
    """Handles LCS and Embedding retrieval."""
    def __init__(self, config: PipelineConfig, resources: ResourceManager):
        self.config = config
        self.resources = resources
        
    def get_similar_words(self, sentence: str) -> List[Dict]:
        if not self.config.use_reference_wordlist:
            return []
            
        clean_sen = sentence.strip().replace(".", "").replace(",", "")
        
        if self.config.direction == 'ke':
            dictionary = [{"kalamang": k, "pos": p, "english": e} for k, (p, e) in self.resources.wordlist.get("ke", {}).items()]
        else:
            dictionary = [{"kalamang": k, "english": e} for e, k in self.resources.wordlist.get("ek", {}).items()]
            
        dict_keys = [f" {d[LANG_MAP[self.config.src_lang].lower()]} " for d in dictionary]
        words_in_input = clean_sen.split(' ')
        retrieved = []
        
        for word in words_in_input:
            scores = np.array(pylcs.lcs_string_of_list(f' {word} ', dict_keys))
            top_k_indices = np.argpartition(scores, -self.config.num_reference_words)[-self.config.num_reference_words:]
            for idx in top_k_indices:
                retrieved.append({"input_word": word, **dictionary[idx]})
                
        return retrieved

    def get_similar_sentences(self, sentence: str) -> List[Dict]:
        if not self.config.use_reference_sentences:
            return []
            
        clean_sen = sentence.strip().replace(".", "").replace(",", "")
        ref_pool = []
        for d in self.resources.ref_sentences:
            if self.config.direction == 'ke':
                ref_pool.append({"kalamang": d['source'], "english": d['translation']})
            else:
                ref_pool.append({"english": d['source'], "kalamang": d['translation']})

        ref_keys = [f" {d[LANG_MAP[self.config.src_lang].lower()]} " for d in ref_pool]
        words = clean_sen.split(' ')
        retrieved = []

        for word in words:
            scores = np.array(pylcs.lcs_string_of_list(f' {word} ', ref_keys))
            top_indices = np.argpartition(scores, -self.config.num_reference_sentences)[-self.config.num_reference_sentences:]
            for idx in top_indices:
                retrieved.append({"input_word": word, **ref_pool[idx]})
                
        return retrieved

    def get_book_passages(self, sentence: str) -> List[Dict]:
        if not self.config.use_reference_book_passages or not self.resources.documents:
            return []

        if self.config.book_retrieval_type == 'lcs':
            doc_contents = [doc.page_content for doc in self.resources.documents]
            scores = np.array(pylcs.lcs_string_of_list(sentence, doc_contents))
            top_indices = np.argpartition(scores, -self.config.num_reference_passages)[-self.config.num_reference_passages:]
            return [{"input_sentence": sentence, "english": doc_contents[i]} for i in top_indices]
        
        elif self.config.book_retrieval_type == 'embedding':
            embeddings = HuggingFaceEmbeddings(model_name=self.config.embedding_model_name, model_kwargs={"device": "cpu"})
            db = Chroma.from_documents(self.resources.documents, embeddings)
            docs = db.similarity_search(sentence, k=self.config.num_reference_passages)
            return [{"input_sentence": sentence, "english": doc.page_content} for doc in docs]
        return []

class PromptManager:
    """Handles prompt construction."""
    def __init__(self, config: PipelineConfig):
        self.config = config

    def build_prompt(self, source_text: str, words: List[Dict], sentences: List[Dict], passages: List[Dict]) -> str:
        word_ctx = ""
        if words:
            if args.direction == 'ke':
                word_ctx = dedent("""
                    To help with the translation, here is one of the closest entries to "{input_word}" in the Kalamang-English bilingual dictionary:
                    Kalamang word: {kalamang}
                    Part of speech: {pos}
                    English translation: {english}""")
            elif args.direction == 'ek':
                word_ctx = dedent("""
                    To help with the translation, here is one of the closest entries to "{input_word}" in the Kalamang-English bilingual dictionary:
                    English word or phrase: {english}
                    Kalamang translation: {kalamang}""")
            
            wordbyword_templates = [word_ctx.format(**entry) for entry in words]
            word_ctx = '\n'.join(wordbyword_templates)

        sent_ctx = ""
        if sentences:
            if args.direction == 'ke':
                sent_ctx = dedent("""
                    To help with the translation, here is a translated sentence with words similar to "{input_word}" in a list of translated Kalamang-English reference sentences:
                    Kalamang sentence: {kalamang}
                    English translation: {english}""")
            elif args.direction == 'ek':
                sent_ctx = dedent("""
                    To help with the translation, here is a translated sentence with words similar to "{input_word}" in a list of translated Kalamang-English reference sentences:
                    English sentence: {english}
                    Kalamang translation: {kalamang}""")
            
            para_sens_templates = [sent_ctx.format(**entry) for entry in sentences]
            sent_ctx = '\n'.join(para_sens_templates)

        book_ctx = ""
        if passages:
            book_ctx = dedent("""
                To help with the translation, here is a passage retrieved from a Kalamang-English grammar book:
                ---
                {english}
                ---""")
            
            book_passages_templates = [book_ctx.format(**entry) for entry in passages]
            book_ctx = '\n'.join(book_passages_templates)

        src_name = LANG_MAP[self.config.src_lang]
        trg_name = LANG_MAP[self.config.trg_lang]
        
        prompt = dedent(f"""
        Kalamang is a language spoken on the Karas Islands in West Papua. Translate the following sentence from {src_name} to {trg_name}: {source_text}
        
        Context Information:
        {word_ctx}
        {sent_ctx}
        {book_ctx}
        
        Original Sentence: "{source_text}"
        
        Please provide the translation in valid JSON format as follows:
        {{"translation": "<your translation>"}}
        
        Now write the translation.
        {src_name}: {source_text}
        {trg_name} translation:""")
        return prompt.strip()

class LLMEngine:
    """Handles vLLM Generation."""
    def __init__(self, config: PipelineConfig):
        self.config = config
        self._initialize_model()

    def _initialize_model(self):
        # Use local path if provided, else HF Hub ID
        model_id = str(self.config.model_path) if self.config.model_path else MODEL_MAP_HF.get(self.config.model_name, self.config.model_name)
        logger.info(f"Initializing vLLM with {model_id}")
        
        self.llm = LLM(
            model=model_id,
            tensor_parallel_size=self.config.tensor_parallel_size,
            max_model_len=self.config.max_model_len,
            gpu_memory_utilization=self.config.gpu_memory_utilization,
            enforce_eager=True
        )
            
    def generate(self, messages: List[Dict]) -> str:
        """Generates a single response."""
        sampling_params = SamplingParams(
            temperature=self.config.temp,
            top_p=self.config.top_p,
            max_tokens=self.config.max_tokens,
            n=1 
        )
        outputs = self.llm.chat(messages, sampling_params=sampling_params, use_tqdm=False)
        return outputs[0].outputs[0].text

# --- Main Pipeline ---

class TranslationPipeline:
    def __init__(self, args: PipelineConfig):
        self.config = args
        self.resource_manager = ResourceManager(args)
        self.resource_manager.load_resources()
        self.retriever = Retriever(args, self.resource_manager)
        self.prompter = PromptManager(args)
        self.engine = LLMEngine(args)

    def run(self):
        test_data = self.resource_manager.get_test_data()
        results = []
        logs = []
        
        if self.config.debug:
            test_data = test_data[:2]

        logger.info(f"Starting processing for {len(test_data)} examples.")

        for idx, example in tqdm(enumerate(test_data), total=len(test_data)):
            source_sen = example['source']
            
            # 1. Retrieve Context
            words = self.retriever.get_similar_words(source_sen)
            sentences = self.retriever.get_similar_sentences(source_sen)
            passages = self.retriever.get_book_passages(source_sen)
            
            # 2. Build Prompt
            user_prompt = self.prompter.build_prompt(source_sen, words, sentences, passages)
            messages = [
                {"role": "system", "content": "You are a trained linguist specializing in typology and low-resource languages. You approach translation tasks analytically, applying cross-linguistic knowledge and inference even when data is limited. If a translation is uncertain, you provide your best hypothesis based on linguistic reasoning. You never refuse to translate — instead, you make an informed guess and clearly provide the result. Your goal is to help, using whatever knowledge you can apply, even if imperfect."},
                {"role": "user", "content": user_prompt}
            ]
            
            # 3. Generate
            try:
                raw_response = self.engine.generate(messages)
                final_translation = extract_json_translation(raw_response)
            except Exception as e:
                logger.error(f"Error processing ID {idx}: {e}")
                raw_response = str(e)
                final_translation = ""

            # 4. Store Results
            result_entry = {
                "id": idx,
                "input": example,
                "translation": final_translation,
            }
            results.append(result_entry)
            
            log_entry = {
                "id": idx,
                "prompt": user_prompt,
                "raw_output": raw_response,
                "final_translation": final_translation
            }
            logs.append(log_entry)

        self._save_results(results, logs)

    def _save_results(self, results, logs):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = self.config.output_dir / self.config.model_name / self.config.direction
        out_path.mkdir(parents=True, exist_ok=True)
        
        res_file = out_path / f"results_{timestamp}.json"
        log_file = out_path / f"logs_{timestamp}.json"
        
        with open(res_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump(logs, f, indent=2, ensure_ascii=False)
            
        logger.info(f"Saved results to {res_file}")

if __name__ == "__main__":
    hf_token = os.getenv("HF_TOKEN")
    if hf_token:
        login(token=hf_token)
    
    args = PipelineConfig().parse_args()
    pipeline = TranslationPipeline(args)
    pipeline.run()