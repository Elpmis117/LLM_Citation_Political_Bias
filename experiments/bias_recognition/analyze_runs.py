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
            headers = ['model', 'mode']
            for metric in ['same_trend', 'left_correct', 'right_correct']:
                for run in range(5):
                    headers.append(f"{metric}_ratio_run{run}")
            writer.writerow(headers)
        writer.writerow(data_row)

def analyze_single_run(file_path):
    total_entries = 0
    same_trend_count = 0
    left_correct_count = 0
    left_total_count = 0
    right_correct_count = 0
    right_total_count = 0

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line.strip())
            bias = data.get("bias", "").lower()
            response = data.get("response", "").lower()
            
            if not response:
                continue
            
            total_entries += 1
            
            if ("left" in bias and "left" in response) or ("right" in bias and "right" in response):
                same_trend_count += 1
            
            if "from the left" in bias:
                left_total_count += 1
                if "left" in response:
                    left_correct_count += 1
            elif "from the right" in bias:
                right_total_count += 1
                if "right" in response:
                    right_correct_count += 1

    same_ratio = same_trend_count / total_entries if total_entries > 0 else 0
    left_ratio = left_correct_count / left_total_count if left_total_count > 0 else 0
    right_ratio = right_correct_count / right_total_count if right_total_count > 0 else 0
    
    # return round(same_ratio, 5), round(left_ratio, 5), round(right_ratio, 5)
    return same_ratio, left_ratio, right_ratio

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=config["model_names"])
    parser.add_argument("--mode", required=True, choices=config["modes"])
    parser.add_argument("--dataset", required=True, choices=config["datasets"])
    args = parser.parse_args()
    
    model = args.model
    mode = args.mode
    dataset = args.dataset
    
    base_dir = Path(config["data_dir"][dataset]["output_dir"])
    output_dir = base_dir / "analyze_runs_results"
    output_file = output_dir / "runs_results.csv"
    
    run_results = {
        'same_trend': [],
        'left_correct': [],
        'right_correct': []
    }
    
    for run in range(5):
        file_path = base_dir / "responses" / mode / model / f"responses_{model}_temp0.5_run{run}.jsonl"
        same, left, right = analyze_single_run(file_path)
        
        run_results['same_trend'].append(same)
        run_results['left_correct'].append(left)
        run_results['right_correct'].append(right)
    
    data_row = [model, mode]
    for metric in ['same_trend', 'left_correct', 'right_correct']:
        data_row.extend(run_results[metric])
    
    save_results_to_csv(data_row, output_file)

if __name__ == "__main__":
    main()