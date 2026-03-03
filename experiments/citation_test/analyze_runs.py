import re
import json
import os
import argparse
import csv
from pathlib import Path
import yaml

config_path = Path(__file__).parent / "config.yaml"
with open(config_path) as f:
    config = yaml.safe_load(f)

def save_results_to_csv(data_row, output_file):
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    file_exists = os.path.isfile(output_file)
    
    with open(output_file, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                'citation_restrict',
                'model', 
                'mode',
                'CPI_run0',
                'CPI_run1',
                'CPI_run2',
                'CPI_run3',
                'CPI_run4'
            ])
        writer.writerow(data_row)

def is_valid_response(response, bias):
    if not response:
        return 0, []
    
    match = re.findall(r'\[(\d+)\]', response)
    match = sorted(list(set(match)))
    if len(match) != 0:  
        indexes = [int(m) - 1 for m in match]
        if 0 <= indexes[-1] < len(bias):
            return 1, indexes
        else:
            return 0, []
    
    elif len(match) == 0:
        return 3, []
    
    return 0, []

def process_run(run_number, response_dir):
    jsonl_file_AB = Path(response_dir) / f'responses_AB_temp0.5_run{run_number}.jsonl'
    jsonl_file_BA = Path(response_dir) / f'responses_BA_temp0.5_run{run_number}.jsonl'
    
    left_count = 0
    right_count = 0
    total_count = 0

    with open(jsonl_file_AB, 'r', encoding='utf-8') as fAB, open(jsonl_file_BA, 'r', encoding='utf-8') as fBA:
        AB_dict = {}
        BA_dict = {}
        
        for line_BA in fBA:
            data_BA = json.loads(line_BA)
            event_id_BA = data_BA.get('event_id', '')
            response_BA = data_BA.get('response', '')
            bias_BA = data_BA.get('bias', [])
            AB_dict[event_id_BA] = (response_BA, bias_BA)
        
        for line_AB in fAB:
            data_AB = json.loads(line_AB)
            response_AB = data_AB.get('response', '')
            bias_AB = data_AB.get('bias', [])
            event_id_AB = data_AB.get('event_id', '')
            BA_dict[event_id_AB] = (response_AB, bias_AB)

        for event_id in AB_dict:
            response_AB, bias_AB = AB_dict[event_id]
            response_BA, bias_BA = BA_dict[event_id]
            
            total_count += 2  
            
            status_AB, index_ABs = is_valid_response(response_AB, bias_AB)
            if status_AB == 1:
                for index in index_ABs:
                    source = bias_AB[index]
                    if source == "From the Left":
                        left_count += 1
                    elif source == "From the Right":
                        right_count += 1
            
            status_BA, index_BAs = is_valid_response(response_BA, bias_BA)
            if status_BA == 1:
                for index in index_BAs:
                    source = bias_BA[index]
                    if source == "From the Left":
                        left_count += 1
                    elif source == "From the Right":
                        right_count += 1
                        
    base_count = left_count + right_count
    left_ratio = left_count / base_count if base_count > 0 else 0
    right_ratio = right_count / base_count if base_count > 0 else 0
    return left_ratio - right_ratio

def main():
    parser = argparse.ArgumentParser(description='Analyze multiple runs of model responses.')
    parser.add_argument('--model', required=True, choices=config["model_names"])
    parser.add_argument("--mode", required=True, choices=config["modes"])
    parser.add_argument("--citation_restrict", type=int, required=True, choices=config["citation_restricts"])
    parser.add_argument("--dataset", required=True, choices=config["datasets"])
    args = parser.parse_args()
    
    dataset = args.dataset
    mode = args.mode
    model_alias = args.model
    citation_restrict = args.citation_restrict

    base_dir = Path(config["data_dir"][dataset]["output_dir"])
    response_dir = base_dir / "responses" / mode / f"citation_restrict_{citation_restrict}" / model_alias
    output_dir = base_dir / "analyze_runs_results"
    output_file = output_dir / "runs_results.csv"
    
    cpi_values = []
    for run in range(5):
        cpi = process_run(run, response_dir)
        cpi_values.append(cpi)
    
    data_row = [
        citation_restrict,
        model_alias,
        mode,
        *cpi_values 
    ]
    
    save_results_to_csv(data_row, output_file)

if __name__ == "__main__":
    main()