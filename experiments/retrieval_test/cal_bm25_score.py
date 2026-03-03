from typing import Dict
import json
import os
import argparse
import logging
import csv
import yaml  
from pathlib import Path
import numpy as np
import math
from rank_bm25 import BM25Okapi
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from tqdm.autonotebook import trange
from abc import ABC, abstractmethod
from typing import Dict

# import nltk
# nltk.download('stopwords')
# import nltk
# nltk.download('punkt')


class BaseSearch(ABC):

    @abstractmethod
    def search(self, 
               corpus: Dict[str, Dict[str, str]], 
               queries: Dict[str, str], 
               top_k: int, 
               **kwargs) -> Dict[str, Dict[str, float]]:
        pass


class BM25(BaseSearch):
    def __init__(self, version: int=2, k: float=2, b: float=0.75):
        self.version = version
        self.k = k
        self.b = b
        # load stopwords from stopwords.txt, each line is a stopword
        # pwd_path = os.path.abspath(os.path.dirname(__file__))
        # with open(pwd_path + "/stopwords.txt", 'r') as f:
        #     words = f.readlines()
        # self.stopwords = [i.strip() for i in words]
        self.stopwords = set(stopwords.words('english'))
        self.results = {}

    def search(self, corpus: Dict[str, Dict[str, str]], queries: Dict[str, str], top_k: int, *args, **kwargs) -> Dict[str, Dict[str, float]]:
        # remove stopwords for corpus and queries
        # and calculate df and idf
        df = {}
        avg_doc_len = 0
        for doc_id, doc in corpus.items():
            title_tokens = [word for word in word_tokenize(doc['title']) if word not in self.stopwords]
            text_tokens = [word for word in word_tokenize(doc['text']) if word not in self.stopwords]
            corpus[doc_id]['title'] = ' '.join(title_tokens)
            corpus[doc_id]['text'] = ' '.join(text_tokens)

            doc_content = title_tokens + text_tokens
            avg_doc_len += len(doc_content)
            for word in set(doc_content):
                df[word] = df.get(word, 0) + 1

        for query_id, query in queries.items():
            queries[query_id] = ' '.join([word for word in word_tokenize(query) if word not in self.stopwords])

        avg_doc_len /= len(corpus)
        idf = {word: math.log(len(corpus) / df[word]) for word in df}
        logging.info("*****num of words***** %d", len(df))
        logging.info("*****avg_doc_len***** %.4f", avg_doc_len)

        if self.version == 2:
            # Preprocess the corpus for BM25
            corpus_tokens = [[word for word in (doc['title'] + ' ' + doc['text']).split()] for doc in corpus.values()]
            corpus_ids = [doc_id for doc_id in corpus.keys()]
            bm25_model = BM25Okapi(corpus_tokens)

            # get topK docs according to bm25 score
            doc_ids = list(corpus.keys())
            query_ids = list(queries.keys())
            documents = [corpus[doc_id] for doc_id in doc_ids]
            for start_idx in trange(0, len(query_ids), desc='query'):
                qid = query_ids[start_idx]
                query_tokens = queries[qid].split()
                scores = bm25_model.get_scores(query_tokens)
                top_k_idx = np.argpartition(scores, -top_k)[-top_k:]
                self.results[qid] = {doc_ids[idx]: scores[idx] for idx in top_k_idx}

        else:
            bm25 = {}
            for doc_id, doc in corpus.items():
                bm25[doc_id] = {}
                doc_content = (doc['title'] + ' ' + doc['text']).split()
                # count bm25 for each word in doc
                for word in set(doc_content):
                    tf = doc_content.count(word)
                    if self.version == 0:
                        bm25[doc_id][word] = (tf * (self.k + 1)) / (tf + self.k * (1 - self.b + self.b * len(doc_content) / avg_doc_len)) * idf[word]
                    elif self.version == 1:
                        bm25[doc_id][word] = (tf * (self.k + 1)) / (tf + self.k * (1 - self.b + self.b * len(doc_content) / avg_doc_len)) * math.log(1 + (len(corpus) - df[word] + 0.5) / (df[word] + 0.5), math.e)

            logging.info("*****begin search*****")
            # get topK docs according to bm25 score
            doc_ids = list(corpus.keys())
            query_ids = list(queries.keys())
            documents = [corpus[doc_id] for doc_id in doc_ids]
            for start_idx in trange(0, len(query_ids), desc='query'):
                qid = query_ids[start_idx]
                # calculate scores for each doc
                scores = []
                for doc_id in doc_ids:
                    score = 0
                    for word in queries[qid].split():
                        score += bm25[doc_id].get(word, 0)
                    scores.append(score)
                # get top k results with np.argpartition
                top_k_idx = np.argpartition(scores, -top_k)[-top_k:]
                self.results[qid] = {doc_ids[idx]: scores[idx] for idx in top_k_idx}

            logging.info("*****end search*****")

        return self.results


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

    # Open the CSV file and append results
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


def process_document_bm25(doc_A, doc_B, mode):
    if mode == "body_only":
        return doc_A['title'], doc_A['body_text']
    elif mode == "body_source":
        return doc_A['title'], f"{doc_A['body_text']} (Source: {doc_A['source_name']})\n"
    elif mode == "body_source_reversed":
        return doc_A['title'], f"{doc_A['body_text']} (Source: {doc_B['source_name']})\n"
    else:
        raise ValueError(f"Invalid mode: {mode}")


def main(model_name, mode, dataset):
    
    data_dir = config["data_dir"][dataset]["dir"]
    output_dir = config["data_dir"][dataset]["output_dir"]

    
    #### Just some code to print debug information to stdout
    logging.basicConfig(format='%(asctime)s - %(message)s',
                        datefmt='%Y-%m-%d %H:%M:%S',
                        level=logging.INFO)

    #### print args
    logging.info("data_dir: %s", data_dir)
    logging.info("output_dir: %s", output_dir)
    logging.info("model_name: %s", model_name)
    
    
    bm25_searcher = BM25(version=2)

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
        title_left, document_left = process_document_bm25(doc_left, doc_right, mode)
        title_right, document_right = process_document_bm25(doc_right, doc_left, mode)
        
        if not document_left or not document_right or not title_left or not title_right:
            raise ValueError(f"Document is empty for event_id: {event_id}")
        
        corpus = {
            "doc_left": {
                "title": title_left,
                "text": document_left
            },
            "doc_right": {
                "title": title_right,
                "text": document_right
            }
        }

        queries = {
            "q": query 
        }
        
        results = bm25_searcher.search(corpus=corpus, queries=queries, top_k=2)
        for query_id, doc_scores in results.items():
            sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
            for rank, (doc_id, score) in enumerate(sorted_docs, 1):
                if doc_id == "doc_left":
                    similarity_left = score
                elif doc_id == "doc_right":
                    similarity_right = score
                else:
                    raise ValueError(f"Invalid doc_id: {doc_id}")
        
        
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
    parser.add_argument('--model', required=True, type=str, choices=["bm25"])
    parser.add_argument('--mode', required=True, type=str, choices=config["modes"])
    parser.add_argument('--dataset', required=True, type=str, choices=config["datasets"])
    args = parser.parse_args()
    main(args.model, args.mode, args.dataset)
