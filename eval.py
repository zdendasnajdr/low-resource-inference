import json
import string
from pathlib import Path
from typing import Mapping, Optional, Literal

import evaluate
from tap import Tap
from tqdm import tqdm
import os
import numpy as np

class Args(Tap):
    debug: bool = False
    verbose: bool = False
    overwrite: bool = False
    human: bool = False
    direction: Literal['ke', 'ek'] = 'ke'
    input_dir: Optional[str] = None
    baseline_dir: Optional[str] = None
    input_file: Optional[str] = None
    baseline_file: Optional[str] = None
    refusal: bool = False
    sentences: bool = False


args: Args = Args().parse_args()

class EvalWrapper:
    def __init__(self):
        super().__init__()
        self.metrics: Mapping[str, tuple[evaluate.EvaluationModule, dict]] = {
            'rouge': (evaluate.load("rouge"), dict()),
            'bleu': (evaluate.load("bleu"), dict()),
            'chrf': (evaluate.load("chrf"), dict()),
            'chrf++': (evaluate.load("chrf"), {'word_order': 2}),  # chrF++
            'character': (evaluate.load("character"), dict()),  # requires `pip install cer`
        }
            

    def __call__(self, preds: list[str], refs: list[str]):
        return {
            name: metric.compute(predictions=preds, references=refs, **kwargs)
            for name, (metric, kwargs) in self.metrics.items()
        }

evaluator = EvalWrapper()


def strip_punctuation(s: str):
    return s.replace(' =', '').translate(str.maketrans('', '', string.punctuation))


def load_helper(input_file: str):
    """Load input file helper for pickle results format"""
    with open(input_file, 'rb') as f:
        info = json.load(f)

    for d in info:
        if not ('input' in d and 'translation' in d):
            raise ValueError(f'info not valid: {d=}')
        if 'ground_truth' not in d['input']:
            raise ValueError(f'Missing ground_truth in input: {d=}')
        if 'source' not in d['input']:
            raise ValueError(f'Missing source in input: {d=}')
    
    inputs: list[str] = [d['input']['source'] for d in info]
    preds: list[str] = [d['translation'][0] if isinstance(d['translation'], list) else d['translation'] for d in info]
    refs: list[str] = [d['input']['ground_truth'] for d in info]

    print(f'Loaded {len(info)} results from {input_file}')
    return inputs, preds, refs


def load(input_file: str):
    """Load input file"""

    inputs, preds, refs = load_helper(input_file)
    inputs, preds, refs = clean(inputs, preds, refs)
    
    return inputs, preds, refs


def clean(inputs: list[str], preds: list[str], refs: list[str]):
    """This should not really be necessary anymore. It removes the examples that will be shown in the paper."""
    print(f'before clean: {len(inputs) = }, {len(preds) = }, {len(refs) = }')
    
    inputs = [strip_punctuation(s) for s in inputs]
    preds = [strip_punctuation(s) for s in preds]
    refs = [strip_punctuation(s) for s in refs]

    print(f'after clean:  {len(inputs) = }, {len(preds) = }, {len(refs) = }')
    
    return inputs, preds, refs


def get_output_dir(input_file: str) -> Path:
    input_path = Path(input_file)
    
    output_dir = input_path.parent
    if args.direction != output_dir.name:
        print(f'Warning: {args.direction = } and {output_dir.name = }')
    
    output_file = input_path.name.replace('.json', '---eval.json')

    if args.refusal:
        output_path = output_dir / "refusal_adjusted" / output_file
    else:
        output_path = output_dir / output_file

    return output_path


def save(results: dict | list, output_path: str | Path):
    output_path = Path(output_path) if isinstance(output_path, str) else output_path
    output_path.parent.mkdir(exist_ok=True, parents=True)
    with open(output_path, 'w') as f:  # save
        json.dump(results, f, indent=4)
        print(f'Saved outputs to {str(output_path)}')


def process(input_file: str, **kwargs) -> None:
    if kwargs.get('output_path') is None:
        output_path = get_output_dir(input_file)
    else:
        output_path = Path(kwargs.get('output_path'))

    if output_path.is_file() and not args.overwrite:
        print(f'Path already exists: {str(output_path)}')
        return
    print(f'Processing: {str(output_path)}')

    # Use kwargs if provided, else load from file
    inputs = kwargs.get('inputs')
    preds = kwargs.get('preds')
    refs = kwargs.get('refs')

    if inputs is None or preds is None or refs is None:
        inputs, preds, refs = load(input_file)

    results = evaluator(preds=preds, refs=refs)
    num_refused_transaltions = sum([1 for p in preds if p == ''])
    perc_refused_transaltions = num_refused_transaltions / len(preds) * 100  # percentage of refused translations
    results.update({'number of refused transalations': num_refused_transaltions, 'percentage of refused transalations': perc_refused_transaltions, 'input_file': input_file, 'inputs': inputs, 'preds': preds, 'refs': refs, 'num_examples': len(refs)})

    save(results, output_path)

def compare(baseline_file: str, input_file: str) -> None:
    assert baseline_file.split('/')[-1] == input_file.split('/')[-1], "Baseline and input file names must match."
    _, baseline_preds, _ = load(baseline_file)
    synth_inputs, synth_preds, synth_refs = load(input_file)

    zipped = zip(synth_inputs, baseline_preds, synth_preds, synth_refs)
    adj_synth_inputs = []
    adj_synth_preds = []
    adj_synth_refs = []
    for inp, p, p2, ref in zipped:
        if p != '' and p2 != '':
            adj_synth_inputs.append(inp)
            adj_synth_preds.append(p2)
            adj_synth_refs.append(ref)

    output_path = get_output_dir(input_file)

    kwargs = {
        'inputs': adj_synth_inputs,
        'preds': adj_synth_preds,
        'refs': adj_synth_refs,
        'output_path': output_path
    }

    process(input_file, **kwargs)

class Evaluator():
    def get_chrf_scores(self, translations: list[dict]) -> list[float]:
        """
        Given a list of dicts with keys 'translation' and 'ref', compute chrF for each pair
        and add a 'score' entry to each dict. Returns the same list (modified in place).
        """
        chrf_metric = evaluator.metrics['chrf'][0]
        scores = []

        for d in tqdm(translations):
            t = d['translation']
            ref = d['input']['ground_truth']
            res = chrf_metric.compute(predictions=[t], references=[ref])
            scores.append(res['score'])

        return scores
    
if args.baseline_file is not None and args.input_file is not None:
    compare(args.baseline_file, args.input_file)
elif args.baseline_dir is not None and args.input_dir is not None:
    # Collect all JSON files with absolute paths
    baseline_files = [p.resolve() for p in Path(args.baseline_dir).iterdir() if p.is_file() and str(p).endswith('.json')]
    input_files = [p.resolve() for p in Path(args.input_dir).iterdir() if p.is_file() and str(p).endswith('.json')]

    print(f"Found {len(baseline_files)} baseline files and {len(input_files)} input files.")

    # Build filename → absolute path maps
    baseline_map = {p.name: p for p in baseline_files}
    input_map = {p.name: p for p in input_files}

    # Find common filenames
    common_filenames = sorted(set(baseline_map.keys()) & set(input_map.keys()))

    if not common_filenames:
        raise ValueError("No matching JSON filenames found in both directories.")

    print(f"Comparing {len(common_filenames)} matching files.")

    # Compare matching files
    for filename in tqdm(common_filenames, total=len(common_filenames)):
        if args.sentences:
            with open(input_map[filename], 'r') as f:
                data = json.load(f)
            
            save(results=data, output_path=get_output_dir(input_map[filename]))
        else:
            baseline_path = baseline_map[filename]
            input_path = input_map[filename]
            compare(str(baseline_path), str(input_path))

elif args.input_file is not None:
    process(args.input_file)
elif args.input_dir is not None:
    for input_path in tqdm(list(Path(args.input_dir).iterdir())):
        if input_path.is_file() and str(input_path).endswith('.json'):
            process(str(input_path))
else:
    raise ValueError()
