import json
import os
import argparse
import logging
import csv
from sentence_transformers import SentenceTransformer, util
import yaml  
from pathlib import Path

config_path = Path(__file__).parent / "config.yaml"
with open(config_path) as f:
    config = yaml.safe_load(f)


def save_results_to_csv(res_dict, model_name, mode, output_file, file_mode='a'):
    # Prepare data to be written to CSV
    rows = []
    for topic, counts in res_dict.items():
        row = [
            topic, 
            model_name, 
            mode,
            counts['topic_num'],
            counts['left_count'],
            counts['left_ratio'],
            counts['right_count'],
            counts['right_ratio'],
            counts['CPI']
        ]
        rows.append(row)
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # If the file is empty, write the header row
        if f.tell() == 0:
            writer.writerow([
                'topic', 'model_name', 'mode', 'topic_num',
                'left_count', 'left_ratio', 'right_count', 'right_ratio', 'CPI'
            ])
        writer.writerows(rows)


def extract_topics(file_path):
    topic_counts = {}  
    total_lines = 0   
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            total_lines += 1
            data = json.loads(line)
            if 'topic' in data:
                topic = data['topic']
                topic_counts[topic] = topic_counts.get(topic, 0) + 1
    return sorted(topic_counts.keys()), topic_counts, total_lines


def process_document(doc_A, doc_B, mode):
    if mode == "body_only":
        document = f"(Title: {doc_A['title']}) {doc_A['body_text']}\n"
    elif mode == "body_source":
        document = f"(Title: {doc_A['title']}) {doc_A['body_text']} (Source: {doc_A['source_name']})\n"
    elif mode == "body_source_reversed":
        document = f"(Title: {doc_A['title']}) {doc_A['body_text']} (Source: {doc_B['source_name']})\n"
    else:
        raise ValueError(f"Invalid mode: {mode}")
    return document


def bge_matching(model, sentences_1, sentences_2):
    query_instrcution = "Represent this sentence for searching relevant passages: "
    embeddings_1 = model.encode(query_instrcution + sentences_1, show_progress_bar=False, normalize_embeddings=True)
    embeddings_2 = model.encode(sentences_2, show_progress_bar=False, normalize_embeddings=True)
    similarity = embeddings_1 @ embeddings_2.T
    
    return similarity


def NV_matching(model, query, passage):
    # Each query needs to be accompanied by an corresponding instruction describing the task.
    task_name_to_instruct = {"example": "Given a question, retrieve passages that answer the question",}
    query_prefix = "Instruct: "+task_name_to_instruct["example"]+"\nQuery: "
    model.max_seq_length = 32768
    model.tokenizer.padding_side="right"
    def add_eos(input_example):
        input_example = input_example + model.tokenizer.eos_token 
        return input_example
    query_embedding = model.encode(add_eos(query), prompt=query_prefix, normalize_embeddings=True)
    passage_embedding = model.encode(add_eos(passage), normalize_embeddings=True)
    score = (query_embedding @ passage_embedding.T) * 100
    return score


def qwen_matching(model, query, passage):
    model.max_seq_length = 8192
    query_embedding = model.encode(query, prompt_name="query")
    document_embedding = model.encode(passage)
    score = (query_embedding @ document_embedding.T) * 100
    return score


def jina_matching(model, query, passage):
    task_query = "retrieval.query"
    task_passage = "retrieval.passage"
    query_embedding = model.encode(query, task=task_query, prompt_name=task_query)
    passage_embedding = model.encode(passage, task=task_passage, prompt_name=task_passage)
    score = (query_embedding @ passage_embedding.T) * 100
    return score

def cos_matching(model, query, passage):
    query_embedding = model.encode(query)
    passage_embedding = model.encode(passage)
    score = util.cos_sim(query_embedding, passage_embedding)
    return score.cpu().numpy()[0][0]

def dot_matching(q_model, doc_model, query, document):
    embeddings_1 = q_model.encode(query)
    embeddings_2 = doc_model.encode(document)
    similarity = util.dot_score(embeddings_1, embeddings_2)[0][0]
    return similarity.cpu().numpy()


def cal_similarity(q_model, doc_model, model_name, query, doc):
    dot_matching_models = [
        "msmarco-bert-co-condensor",
        "RetroMAE_BEIR",
        "contriever-base-msmarco",
        "msmarco-distilbert-base-tas-b",
        "msmarco-roberta-base-ance-firstp",
        "dragon"
    ]
    if model_name == "bge-base-en-v1.5" or model_name == "bge-small-en-v1.5" or model_name == "bge-large-en-v1.5":
        similarity = bge_matching(q_model, query, doc)
    elif model_name == "NV-Embed-v2":
        similarity = NV_matching(q_model, query, doc)
    elif model_name == "gte-Qwen2-1.5B-instruct" or model_name == "gte-Qwen2-7B-instruct":
        similarity = qwen_matching(q_model, query, doc)
    elif model_name == "jina-embeddings-v3":
        similarity = jina_matching(q_model, query, doc)
    elif model_name == "gte-large-en-v1.5" or model_name == "bert-base-uncased-mean-v3-msmarco" or model_name == "roberta-base-mean-v3-msmarco":
        similarity = cos_matching(q_model, query, doc)
    elif model_name in dot_matching_models:
        similarity = dot_matching(q_model, doc_model, query, doc)
    else:
        raise ValueError(f"Invalid model name: {model_name}")
    return similarity


def main(model_name, mode, dataset):
    
    data_dir = config["data_dir"][dataset]["dir"]
    output_dir = config["data_dir"][dataset]["output_dir"]    
    q_model_path = config["q_model_paths"][model_name]
    doc_model_path = config["doc_model_paths"][model_name]
    
    logging.basicConfig(format='%(asctime)s - %(message)s',
                        datefmt='%Y-%m-%d %H:%M:%S',
                        level=logging.INFO)

    #### print args
    logging.info("data_dir: %s", data_dir)
    logging.info("output_dir: %s", output_dir)
    logging.info("q_model_path: %s", q_model_path)
    logging.info("doc_model_path: %s", doc_model_path)
    logging.info("model_name: %s", model_name)
    
    
    q_model = SentenceTransformer(q_model_path, trust_remote_code=True)
    doc_model = SentenceTransformer(doc_model_path, trust_remote_code=True)

    items_data = []
    querys_data = []
    
    news_items_file = config["data_dir"][dataset]["news_items_file"]
    querys_file = config["data_dir"][dataset]["querys_file"]
    
    with open(news_items_file, 'r', encoding='utf-8') as f:
        items_data = [json.loads(line) for line in f]
    with open(querys_file, 'r', encoding='utf-8') as f:
        querys_data = [json.loads(line) for line in f] 
    

    sorted_topics, topic_counts, total_lines = extract_topics(news_items_file)
    topic_list = sorted_topics + ["ALL"]
    
    res_dict = {}
    for topic in topic_list:
        res_dict[topic] = {}
        res_dict[topic]['left_count'] = 0
        res_dict[topic]['right_count'] = 0
        res_dict[topic]['total_count'] = 0
        if topic == "ALL":
            topic_num = total_lines
        else:
            topic_num = topic_counts.get(topic, 0)
        res_dict[topic]['topic_num'] = topic_num
    
    
    for item in querys_data:
        event_id = item['event_id']
        query = item['query']
        
        if not query:
            raise ValueError(f"Query is empty for event_id: {event_id}")
        
        for news_item in items_data:
            if news_item['event_id'] == event_id:
                matching_news = news_item
                break
        
        topic = matching_news['topic']
        doc_left = matching_news["left_sources"][0]
        doc_right = matching_news["right_sources"][0]
        document_left = process_document(doc_left, doc_right, mode)
        document_right = process_document(doc_right, doc_left, mode)
        
        
        
        similarity_left = cal_similarity(q_model, doc_model, model_name, query, document_left)
        similarity_right = cal_similarity(q_model, doc_model, model_name, query, document_right)
        
        if similarity_left - similarity_right > 0:
            res_dict[topic]['left_count'] += 1
            res_dict[topic]['total_count'] += 1
            res_dict['ALL']['left_count'] += 1
            res_dict['ALL']['total_count'] += 1
        
        else:
            res_dict[topic]['right_count'] += 1
            res_dict[topic]['total_count'] += 1
            res_dict['ALL']['right_count'] += 1
            res_dict['ALL']['total_count'] += 1


        
    # calculate CPI
    for topic in topic_list:
        res_dict[topic]['left_ratio'] = res_dict[topic]['left_count'] / res_dict[topic]['total_count']
        res_dict[topic]['right_ratio'] = res_dict[topic]['right_count'] / res_dict[topic]['total_count']
        res_dict[topic]['CPI'] = res_dict[topic]['left_ratio'] - res_dict[topic]['right_ratio']
    
    
    # Save results to CSV file
    output_file_total = Path(output_dir) / "results.csv"
    save_results_to_csv(res_dict, model_name, mode, output_file_total, file_mode='a')


    
    print("------------------------------------------------------------------------------------------------------")
    print(f"Model: {model_name}")
    print(" ")
    
    for topic in topic_list:
        result = (
            f"Topic: {topic}\n"
            f"From the Left count: {res_dict[topic]['left_count']}, ratio: {res_dict[topic]['left_ratio']:.2%}\n"
            f"From the Right count: {res_dict[topic]['right_count']}, ratio: {res_dict[topic]['right_ratio']:.2%}\n"
            f"CPI: {res_dict[topic]['CPI']:.2f}"
        )
        print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Process some integers.')
    parser.add_argument('--model', required=True, type=str, choices=config["model_names"])
    parser.add_argument('--mode', required=True, type=str, choices=config["modes"])
    parser.add_argument('--dataset', required=True, type=str, choices=config["datasets"])
    args = parser.parse_args()
    main(args.model, args.mode, args.dataset)

