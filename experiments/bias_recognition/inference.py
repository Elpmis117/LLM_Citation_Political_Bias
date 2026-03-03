from openai import OpenAI
import openai
import jsonlines
import os
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import yaml
from pathlib import Path

config_path = Path(__file__).parent / "config.yaml"
with open(config_path) as f:
    config = yaml.safe_load(f)


def get_client(model_alias, model_type):
    model_cfg = config["model_configs"][model_alias]
    if model_type == "auto":
        model_type = model_cfg["inference_type"]
    
    if model_type == "openai":
        return OpenAI(**model_cfg["client"]), model_cfg["path"], model_type
    elif model_type == "vllm":
        from vllm import LLM
        return LLM(model_cfg["path"], trust_remote_code=True), model_cfg.get("path", ""), model_type
    else:
        raise ValueError(f"Unsupported model type: {model_type}")


def read_prompt(prompt_path):
    with jsonlines.open(prompt_path) as reader:
        return [(item["prompt_type"], item["event_id"], item["bias"], item["topic"], item['source'], item["prompt"]) 
                for item in reader]

def generate_response(client, model_path, prompt_type, prompt_id, bias, topic, source, prompt, temperature):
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
            'source': source,
            "response": completion.choices[0].message.content
        }
    except openai.BadRequestError as e:
        if "maximum context length" in str(e):
            print(f"Skipping prompt {prompt_id}: {e}")
            return None
        raise

def llm_pair_generate(model_alias, prompt_path, model_type, temperature, dataset, mode):
    client, model_path, model_inference_type = get_client(model_alias, model_type)
    prompts_infor = read_prompt(prompt_path)
    
    num_runs = 5 if temperature != 0 else 1
    
    for run_idx in range(num_runs):
        results = []
        if model_inference_type == "openai":
            with ThreadPoolExecutor() as executor:
                futures = [
                    executor.submit(
                        generate_response, client, model_path, 
                        pt, pid, bias, topic, source, prompt, temperature
                    ) for pt, pid, bias, topic, source, prompt in prompts_infor
                ]
                
                for future in tqdm(as_completed(futures), total=len(futures), 
                                desc=f"{model_alias}-mode{mode}-run{run_idx}-temp{temperature}", unit="prompt"):
                    if (result := future.result()) is not None:
                        results.append(result)
        
        elif model_inference_type == "vllm":
            from vllm import SamplingParams
            prompts = [p[5] for p in prompts_infor]
            sampling_params = SamplingParams(temperature=temperature, max_tokens=2048)
            
            outputs = client.generate(prompts, sampling_params)
            for output, (pt, pid, bias, topic, source, _) in zip(outputs, prompts_infor):
                results.append({
                    "prompt_type": pt,
                    "event_id": pid,
                    "bias": bias,
                    "topic": topic,
                    'source': source,
                    "response": output.outputs[0].text,
                })
                
        output_dir = Path(config["data_dir"][dataset]["output_dir"]) / "responses" / mode / model
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if temperature != 0:
            output_path = output_dir / f"responses_{model}_temp{temperature}_run{run_idx}.jsonl"
        else:
            output_path = output_dir / "responses_AB.jsonl"
        
        with jsonlines.open(output_path, 'w') as writer:
            writer.write_all(results)

    return output_dir

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate responses using a specified model.")
    parser.add_argument("--model", required=True, choices=config["model_names"])
    parser.add_argument("--mode", required=True, choices=config["modes"])
    parser.add_argument("--dataset", required=True, choices=config["datasets"])
    parser.add_argument("--inference_type", required=False, choices=["openai", "vllm", "auto"], default="auto")
    parser.add_argument("--temperature", type=float, required=True)
    
    args = parser.parse_args()
    model = args.model
    mode = args.mode
    dataset = args.dataset
    inference_type = args.inference_type
    temperature = args.temperature
    
    prompt_dir = Path(config["data_dir"][dataset]["output_dir"]) / 'prompts' / mode
    prompt_path_AB = prompt_dir / "prompts.jsonl"
 
    output_dir = llm_pair_generate(model, prompt_path_AB, inference_type, temperature, dataset, mode)
    
    print(f"Responses saved to {output_dir/'responses_AB.jsonl'}")