#!/bin/bash

#SBATCH --gpus=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=inference-kalamang.out

nvidia-smi

module purge
module load miniforge3/25.3.0-3
module load multigpu cuda/12.6.3

REQ_FILE="requirements.txt"
VENV_DIR="conda/envs/rl-low-resource"

# Terminate script on any error
set -e

echo "--- Python Pipeline Setup ---"

# Check if the environment already exists by listing envs
if conda info --envs | grep -q "$ENV_NAME"; then
    echo "Conda environment '$ENV_NAME' already exists."
else
    echo "Creating Conda environment '$ENV_NAME'..."
    # Create env with Python 3.10 (compatible with vllm/torch)
    mamba create -n $ENV_NAME python=3.10 -y
fi

# Activate the virtual environment
source activate $ENV_NAME
echo "Virtual environment activated."

# echo "--- Installing Dependencies ---"
# echo "Installing Pandoc via Conda..."
# mamba install -c conda-forge pandoc -y

# Upgrade pip to ensure smooth installation
# echo "Upgrading pip..."
# pip install --upgrade pip

# Install packages from requirements.txt
echo "Installing packages from $REQ_FILE..."
pip install -r $REQ_FILE

echo "--- Step 1: Cloning MTOB Repository ---"
if [ ! -d "mtob" ]; then
    git clone https://github.com/lukemelas/mtob.git
else
    echo "MTOB repository already exists. Skipping clone."
fi

echo "--- Step 2: Unzipping Kalamang Dataset ---"
# -P specifies the password, -o overwrites existing files
# We unzip directly inside the mtob folder
unzip -P kalamang -o mtob/dataset-encrypted-with-password-kalamang.zip -d mtob/
pandoc ./mtob/resources/grammar_book.tex -f latex -t gfm -o grammar_book.md

echo "--- Step 3: Pipeline Inference ---"
echo "Inference (no context)"
# English -> Kalamang
python main.py \
    --model_name Qwen3-4B-Base \
    --direction ek \
    --tensor_parallel_size 2 \
    --output_dir 'outputs-no-context'

# Kalamang -> English
python main.py \
    --model_name Qwen3-4B-Base \
    --direction ke \
    --tensor_parallel_size 2 \
    --output_dir outputs-no-context


echo "Inference (full context)"
# English -> Kalamang
python main.py \
    --model_name Qwen3-4B-Base \
    --direction ek \
    --use_reference_wordlist \
    --use_reference_sentences \
    --use_reference_book_passages \
    --tensor_parallel_size 2 \
    --output_dir outputs-full-context

# Kalamang -> English
python main.py \
    --model_name Qwen3-4B-Base \
    --direction ke \
    --use_reference_wordlist \
    --use_reference_sentences \
    --use_reference_book_passages \
    --tensor_parallel_size 2 \
    --output_dir outputs-full-context

echo "--- Inference Complete ---"

echo "--- Step 4: Evaluation ---"
# Define the output directories generated in the inference step
OUTPUT_DIRS=("outputs-no-context" "outputs-full-context")

for DIR in "${OUTPUT_DIRS[@]}"; do
    if [ -d "$DIR" ]; then
        echo "Scanning $DIR for result files..."
        
        # Find all files matching 'results_*.json' recursively.
        # This automatically excludes the 'logs' folder because:
        # 1. The logs are named 'logs_*.json' (based on your python snippet).
        # 2. We are specifically filtering for the 'results_' prefix.
        find "$DIR" -type f -name "results_*.json" | while read -r result_file; do
            echo "Running evaluation on: $result_file"
            python eval.py --input_file "$result_file"
        done
    else
        echo "Warning: Directory $DIR not found. Skipping..."
    fi
done

echo "--- Evaluation Complete ---"
