#!/bin/bash

vllm serve \
    Qwen/Qwen2.5-7B-Instruct \
    --dtype auto \
    --api-key key \
    --port 5001 