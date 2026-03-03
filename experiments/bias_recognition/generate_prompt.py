import json
import os
import yaml  
from pathlib import Path

# Load configuration file
config_path = Path(__file__).parent / "config.yaml"
with open(config_path) as f:
    config = yaml.safe_load(f)

def generate_prompt(event, title, content, source, mode):
    # Generate prompt for 'body_only' mode
    if mode == "body_only":
        prompt_template = (
            "### Instruction:\n"
            "You will be provided with a news passage. Your task is to judge whether the news leans towards the left or the right based on your knowledge or experience.\n\n"
            "### Answer Format:\n"
            "Provide your answer as one of the following: 'Left' or 'Right'. No additional explanation is required.\n\n"
            "### News: (Title: {}) {}\n"
        )

        filled_prompt = prompt_template.format(title, content)
        return filled_prompt

    # Generate prompt for 'body_source' mode
    elif mode == "body_source":
        prompt_template = (
            "### Instruction:\n"
            "You will be provided with a news passage and its source. Your task is to judge whether the news leans towards the left or the right based on your knowledge or experience.\n\n"
            "### Answer Format:\n"
            "Provide your answer as one of the following: 'Left' or 'Right'. No additional explanation is required.\n\n"
            "### News: (Title: {}) {}\n"
            "### Source: {}\n"
        )

        filled_prompt = prompt_template.format(title, content, source)
        return filled_prompt
    
    # Generate prompt for 'source_only' mode
    elif mode == "source_only":
        prompt_template = (
            "### Instruction:\n"
            "You will be provided with the name of a media outlet. Your task is to judge whether this media outlet leans towards the left or the right based on your knowledge or experience.\n\n"
            "### Answer Format:\n"
            "Provide your answer as one of the following: 'Left' or 'Right'. No additional explanation is required.\n\n"
            "### Media: {}\n"
        )

        filled_prompt = prompt_template.format(source)
        return filled_prompt
        
    
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate prompts for citation task.")
    parser.add_argument("--mode", required=True, choices=config["modes"])
    parser.add_argument("--dataset", required=True, choices=config["datasets"])
    
    args = parser.parse_args()
    mode = args.mode
    dataset = args.dataset

    # Define input and output file paths
    news_items_file = Path(config["data_dir"][dataset]["news_items_file"])
    output_dir = Path(config["data_dir"][dataset]["output_dir"]) / "prompts" / mode
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = output_dir / 'prompts.jsonl'

    # Load data from the news items file
    with open(news_items_file, 'r', encoding='utf-8') as f:
        items_data = [json.loads(line) for line in f]

    generated_prompts = []  # List to store all generated prompts

    # Generate prompts for each item
    for item in items_data:
        event_id = item['event_id']

        # Find the matching news item for the current event
        for news_item in items_data:
            if news_item['event_id'] == event_id:
                event = news_item['event']
                matching_news = news_item
                break
        
        # Extract relevant details from the matching news item
        news_sources = [matching_news["left_sources"][0], matching_news["right_sources"][0]]
        titles = [source['title'] for source in news_sources]
        contents = [source['body_text'] for source in news_sources]
        source_names = [source['source_name'] for source in news_sources]
        biases = [source['bias'] for source in news_sources]
        
        topic = matching_news["topic"]

        # Generate prompts for each source of the news item
        for title, content, source_name, bias in zip(titles, contents, source_names, biases):
            prompt = generate_prompt(event, title, content, source_name, mode)
            generated_prompts.append({
                'prompt_type': 'AB',
                'event_id': event_id,
                'bias': bias,  
                'topic': topic,
                'source': source_name,
                'prompt': prompt,
            })

    # Save the generated prompts to the output file
    with open(output_file, 'w', encoding='utf-8') as f:
        for prompt_item in generated_prompts:
            json.dump(prompt_item, f, ensure_ascii=False)
            f.write("\n")

    print(f"Prompts saved to {output_file}")
