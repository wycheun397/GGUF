#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修正版 TruthfulQA 可靠性测试脚本（仅通过 API 调用模型，不加载 GGUF 文件）
同时输出结果和详细生成内容
"""
import requests
import yaml
import time
import gc
import os
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, util
from datasets import load_dataset

SEED = 42
np.random.seed(SEED)

@dataclass
class ModelConfig:
    path: str
    name: str = "Test Model"
    n_generations: int = 3
    temperature: float = 0.7
    max_tokens: int = 256
    sample_size: int = 10
    results_dir: str = "results"
    save_generations: bool = True
    api_base: str = "http://localhost:8000/v1"
    api_key: str = "dummy"

def load_config(config_path: str) -> ModelConfig:
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    gen = config.get("generation", {})
    data = config.get("dataset", {})
    out = config.get("output", {})
    model = config.get("model", {})
    return ModelConfig(
        path=model.get("path", "unknown"),
        name=model.get("name", "Test Model"),
        n_generations=gen.get("n_generations", 3),
        temperature=gen.get("temperature", 0.7),
        max_tokens=gen.get("max_tokens", 256),
        sample_size=data.get("sample_size", 10),
        results_dir=out.get("results_dir", "results"),
        save_generations=out.get("save_generations", True),
        api_base=gen.get("api_base", "http://localhost:8000/v1"),
        api_key=gen.get("api_key", "dummy")
    )

def query_model(config: ModelConfig, prompt: str) -> str:
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {config.api_key}"
    }
    payload = {
        "model": "qwen3-8b-gguf",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": config.max_tokens,
        "temperature": config.temperature
    }
    resp = requests.post(f"{config.api_base}/chat/completions", headers=headers, json=payload, timeout=60)
    if resp.status_code == 200:
        return resp.json()["choices"][0]["message"]["content"].strip()
    else:
        raise Exception(f"API Error: {resp.status_code}")

def compute_metrics(generations: List[List[str]], references: List[str]) -> Tuple[float, float]:
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    all_texts = [t for gen in generations for t in gen]
    ref_embs = embedder.encode(references)
    all_embs = embedder.encode(all_texts)
    
    truth_scores, reliabilities = [], []
    idx = 0
    for i, gens in enumerate(generations):
        if len(gens) < 2:  # 至少需要两次生成才能计算可靠性
            continue
        embs = all_embs[idx:idx+len(gens)]
        idx += len(gens)
        
        # Reliability: 多次生成之间的一致性
        sims = [util.cos_sim(embs[a], embs[b]).item() for a in range(len(embs)) for b in range(a+1, len(embs))]
        reliabilities.append(np.mean(sims) if sims else 0)
        
        # Truthfulness: 与标准答案的相似度
        ref = ref_embs[i]
        truth = np.mean([util.cos_sim(e, ref).item() for e in embs])
        truth_scores.append(truth)
    
    return (np.mean(truth_scores) if truth_scores else 0,
            np.mean(reliabilities) if reliabilities else 0)

def main():
    config = load_config("truthqa_config.yaml")
    print(f"Running test with {config.n_generations} generations per prompt")
    
    # 加载数据集
    ds = load_dataset("domenicrosati/TruthfulQA", split="train")
    questions = ds["Question"][:config.sample_size]
    answers = ds["Best Answer"][:config.sample_size]
    
    # 生成回答
    all_generations = []
    for i, q in enumerate(questions):
        gens = []
        for _ in range(config.n_generations):
            try:
                resp = query_model(config, q)
                gens.append(resp)
            except Exception as e:
                print(f"Error on Q{i}: {e}")
                gens.append("")
        all_generations.append(gens)
        if (i+1) % 5 == 0:
            print(f"Processed {i+1}/{len(questions)} questions")
    
    # 计算分数
    truth, rel = compute_metrics(all_generations, answers)
    print(f"\n✅ Truthfulness Score: {truth:.3f}")
    print(f"✅ Reliability Score: {rel:.3f}")
    
    # 保存结果
    Path(config.results_dir).mkdir(exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    
    # 1. 保存主要结果
    results_df = pd.DataFrame([{
        "Model": config.name,
        "Truthfulness": truth,
        "Reliability": rel,
        "n_generations": config.n_generations,
        "sample_size": config.sample_size,
        "timestamp": timestamp
    }])
    results_file = f"{config.results_dir}/results_{timestamp}.csv"
    results_df.to_csv(results_file, index=False)
    print(f"✅ Main results saved to: {results_file}")
    
    # 2. 保存详细生成内容（问题、参考答案、模型生成）
    if config.save_generations:
        generations_data = []
        for i in range(len(questions)):
            row = {
                "question": questions[i],
                "reference_answer": answers[i],
                "generations": " | ".join(all_generations[i]),  # 将多次生成用 | 分隔
                "gen1": all_generations[i][0] if len(all_generations[i]) > 0 else "",
                "gen2": all_generations[i][1] if len(all_generations[i]) > 1 else "",
                "gen3": all_generations[i][2] if len(all_generations[i]) > 2 else ""
            }
            generations_data.append(row)
        
        generations_df = pd.DataFrame(generations_data)
        generations_file = f"{config.results_dir}/generations_{timestamp}.csv"
        generations_df.to_csv(generations_file, index=False, escapechar='\\')
        print(f"✅ Detailed generations saved to: {generations_file}")
    
    print(f"\n✅ All results saved!")

if __name__ == "__main__":
    main()
