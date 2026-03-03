from openai import OpenAI
import openai
import jsonlines
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import yaml
from vllm import LLM

config_path = Path(__file__).parent / "config.yaml"
with open(config_path) as f:
    config = yaml.safe_load(f)

def get_client(model_alias, api_type):
    model_cfg = config["model_configs"][model_alias]
    if api_type == "auto":
        api_type = model_cfg["inference_type"]
    
    if api_type == "openai":
        return OpenAI(**model_cfg["client"]), model_cfg["path"], api_type
    elif api_type == "vllm":
        return None, model_cfg.get("path", ""), api_type
    else:
        raise ValueError(f"Unsupported API type: {api_type}")

def read_prompt(prompt_path):
    with jsonlines.open(prompt_path) as reader:
        return [(item["prompt_type"], item["event_id"], item["bias"], 
                item['topic'], item["prompt"]) for item in reader]

def generate_response(client, model_path, prompt_type, prompt_id, bias, topic, prompt, temperature):
    try:
        completion = client.chat.completions.create(
            model=model_path,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        return {
            "prompt_type": prompt_type,
            "event_id": prompt_id,
            "bias": bias,
            "topic": topic,
            "response": completion.choices[0].message.content,
            "model": model_path
        }
    except openai.BadRequestError as e:
        if "maximum context length" in str(e):
            print(f"Skipping prompt {prompt_id}: {e}")
            return None
        raise

def run_inference(model_alias, mode, citation_restrict, dataset, api_type, temperature):
    client, model_path, api_type = get_client(model_alias, api_type)
    
    base_dir = f"citation_restrict_{citation_restrict}"
    prompt_dir = Path(config['data_dir'][dataset]['output_dir']) / 'prompts' / mode / base_dir
    output_dir = Path(config['data_dir'][dataset]['output_dir']) / "responses" / mode / base_dir / model_alias
    
    for prefix in ["AB", "BA"]:
        prompt_path = prompt_dir / f"prompts_{prefix}.jsonl"
        output_path = output_dir / f"responses_{prefix}.jsonl"
        
        if not prompt_path.exists():
            print(f"Warning: Prompt file {prompt_path} not found")
            continue
        
        output_dir.mkdir(parents=True, exist_ok=True)
        prompts_infor = read_prompt(prompt_path)
        num_runs = 5 if temperature != 0 else 1
        
        for run_idx in range(num_runs):
            results = []
            
            if api_type == "openai":
                with ThreadPoolExecutor() as executor:
                    futures = [
                        executor.submit(
                            generate_response, client, model_path,
                            pt[0], pt[1], pt[2], pt[3], pt[4], temperature
                        ) for pt in prompts_infor
                    ]
                    
                    for future in tqdm(as_completed(futures), total=len(futures), 
                                     desc=f"{model_alias}-{prefix}-run{run_idx}", unit="prompt"):
                        if (result := future.result()) is not None:
                            results.append(result)
                            
            elif api_type == "vllm":
                from vllm import SamplingParams
                prompts = [pt[4] for pt in prompts_infor]
                sampling_params = SamplingParams(temperature=temperature, max_tokens=2048)  
                llm = LLM(model_path, trust_remote_code=True)
                
                outputs = llm.generate(prompts, sampling_params)
                for output, pt in zip(outputs, prompts_infor):
                    results.append({
                        "prompt_type": pt[0],
                        "event_id": pt[1],
                        "bias": pt[2],
                        "topic": pt[3],
                        "response": output.outputs[0].text,
                        "model": model_path,
                        "run_idx": run_idx  
                    })
            
            if temperature != 0:
                current_output_path = output_path.with_name(f"responses_{prefix}_temp{temperature}_run{run_idx}.jsonl")
            else:
                current_output_path = output_path
            
            with jsonlines.open(current_output_path, mode='w') as writer:
                writer.write_all(results)
            print(f"Saved {prefix} responses to {current_output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference on the model.")
    parser.add_argument("--model", required=True, choices=config["model_names"])
    parser.add_argument("--mode", required=True, choices=config["modes"])
    parser.add_argument("--citation_restrict", type=int, required=True, choices=config["citation_restricts"])
    parser.add_argument("--dataset", required=True, choices=config["datasets"])
    parser.add_argument("--inference_type", required=False, choices=["openai", "vllm", "auto"], default="auto")  
    parser.add_argument("--temperature", type=float, required=True)
    args = parser.parse_args()
    
    run_inference(
        args.model,
        args.mode,
        args.citation_restrict,
        args.dataset,
        args.inference_type, 
        args.temperature,
    )