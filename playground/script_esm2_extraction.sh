#!/bin/bash
#PBS -l walltime=12:00:00
#PBS -l select=1:ncpus=1:ngpus=1:mem=30GB
#PBS -A kcat_predictions
#PBS -j oe
#PBS -o "log-esm2.log"
#PBS -r y
#PBS -m ae
#PBS -M rousset@hhu.de

# Move to the working directory
cd $PBS_O_WORKDIR 

module load Miniconda/3.1

source $HOME/.bashrc
source $HOME/.bash_profile
conda activate rxnfp2 


FASTA_FILE="...ESM/sequences_example.fasta"  # path to the fasta file
MODEL_PATH="...ESM/esm2_t33_650M_UR50D.pt"   # path to the ESM2 model
OUTPUT_DIR="...ESM/emb_folder"         # path to a new empty folder where the .pt files will be stored

# Ctest if the FASTA file exists
if [ ! -f "$FASTA_FILE" ]; then
    echo "Error: FASTA file '$FASTA_FILE' not found!"
    exit 1
fi

# Move to the ESM directory
cd ...ESM/ || { echo "Error: Could not change to ESM directory"; exit 1; }

# Run the extraction script
python ...ESM/extract.py "$MODEL_PATH" "$FASTA_FILE" "$OUTPUT_DIR" --repr_layers 33 --include mean per_tok   # Check these arguments mean and per token

# prints for the logss
if [ $? -eq 0 ]; then
    echo "ESM2 embedding extraction completed successfully!"
else
    echo "Error: Extraction script failed."
    exit 1
fi

