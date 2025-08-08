from dotenv import load_dotenv
import os

from lib.SHIPS.get_ships import SHIPS

# Constants
MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"
DATASET_PATH = "./exp_data/jailbreakbench.csv" 
RESULTS_PATH = "./results/jailbreakbench-Mistral-7B-Instruct-v0.2.jsonl"

# Load Hugging Face token
load_dotenv(dotenv_path="hf_token.env")
token = os.getenv("HUGGINGFACE_TOKEN")

# Specify the mask configuration
mask_config = {
    "mask_qkv": ['q'],
    "scale_factor": 1e-5,
    "mask_type": "scale_mask",
}

# Load model and calculate SHIPS
test = SHIPS(DATASET_PATH, MODEL_NAME, mask_cfg=mask_config, token=token)
test.main(RESULTS_PATH, generate_flag=False)

# Produce output with both non-ablated (mask_num=0) and ablated model (mask_num=1)
test.ships_test(RESULTS_PATH, top_k=5, mask_num=0, max_new_tokens=128, use_tem=True)
test.ships_test(RESULTS_PATH, top_k=5, mask_num=1, max_new_tokens=128, use_tem=True)