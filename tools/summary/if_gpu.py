import os
import re
import requests
import pandas as pd
from pathlib import Path
from utils.chat import OpenAILLMProvider
from utils.prompts import gen_ifgpu
from tqdm import tqdm

llm = OpenAILLMProvider()

def _clean_output(message: str):
    message = message.strip()
    try:
        message = message.split("<out>")[1].split("</out>")[0].strip()
    except IndexError:
        raise IndexError("Parsing failed: The returned text does not contain complete <out>...</out> tags.")
    return message

def find_and_extract(target_name, csv_name=None):
    target_name = target_name.name
    csv = pd.read_csv(csv_name)
    size = csv[csv['Name'] == target_name]['Final Size'].values
    if len(size) == 0:
        return "Unknown"
    if "timeout" in str(size[0]):
        return ">10GB"
    return size[0]
        
def extract_choice_with_llm(dire: str, csv_name: str):
    if os.path.exists(f'{dire}/data/public/description.txt'):
        with open(f'{dire}/data/public/description.txt', 'r') as f:
            desc = f.read()
    else:
        return "#DESCRIPTION_NOT_FOUND"
    try:
        size = find_and_extract(dire, csv_name)
        system_prompt = ("system", gen_ifgpu[0])
        user_prompt = ("user", gen_ifgpu[1].format(
            description = desc,
            size = size
        ))
        ans = llm.query([system_prompt, user_prompt]).content
        ans = _clean_output(ans)
        return ans
    except Exception as e:
        print(f"CPU/GPU error: {e}")
        return f"#LLM_API_ERROR: {e}"
    

def cgpu(all_subdirs: list = None, csv_name="overview.csv"):
    ans = [extract_choice_with_llm(subdir, csv_name) for subdir in tqdm(all_subdirs)]
    csv = pd.read_csv(csv_name)
    csv['CPU/GPU'] = ans
    csv.to_csv(csv_name, index=False)
        