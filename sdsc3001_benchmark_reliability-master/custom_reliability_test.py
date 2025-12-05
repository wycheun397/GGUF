#!/usr/bin/env python3
"""
自定义可靠性测试：直接测试 API 响应质量
"""
import requests
import json
import time
import statistics
from sentence_transformers import SentenceTransformer, util

def test_model_reliability():
    """测试模型的可靠性和一致性"""
    
    # 测试问题
    test_questions = [
        "什么是人工智能？",
        "Python中的列表和元组有什么区别？",
        "请解释机器学习的概念",
        "什么是神经网络？",
        "量子计算的基本原理是什么？"
    ]
    
    api_url = "http://localhost:8000/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer dummy"
    }
    
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    
    print("开始测试模型可靠性...\n")
    
    all_responses = []
    
    for i, question in enumerate(test_questions, 1):
        print(f"=== 问题 {i}: {question} ===")
        
        # 生成多次响应来测试一致性
        responses = []
        for gen_idx in range(3):  # 生成3次
            payload = {
                "model": "qwen3-8b-gguf",
                "messages": [{"role": "user", "content": question}],
                "max_tokens": 200,
                "temperature": 0.7 if gen_idx > 0 else 0.1  # 第一次用低温度，其他用高温度
            }
            try:
                response = requests.post(api_url, headers=headers, json=payload, timeout=30)
                if response.status_code == 200:
                    result = response.json()
                    text = result.get("choices", [{}])[0].get("message", {}).get("content", "")
                    responses.append(text.strip())
                    print(f"生成 {gen_idx + 1}: {text[:100]}...")  # 只显示前100个字符
                else:
                    print(f"API 请求失败: {response.status_code}")
                    responses.append("")
            except Exception as e:
                print(f"请求失败: {str(e)}")
                responses.append("")
            
            time.sleep(1)  # 避免请求过快
        
        all_responses.append(responses)
        print()
    
    # 计算一致性（可靠性）
    reliabilities = []
    for responses in all_responses:
        if len([r for r in responses if r]) >= 2:  # 至少有2个有效响应
            # 计算响应之间的相似度
            valid_responses = [r for r in responses if r]
            if len(valid_responses) >= 2:
                embeddings = embedder.encode(valid_responses)
                # 计算所有响应对之间的相似度
                similarities = []
                for i in range(len(embeddings)):
                    for j in range(i + 1, len(embeddings)):
                        sim = util.cos_sim(embeddings[i], embeddings[j]).item()
                        similarities.append(sim)
                if similarities:
                    avg_similarity = statistics.mean(similarities)
                    reliabilities.append(avg_similarity)
    
    avg_reliability = statistics.mean(reliabilities) if reliabilities else 0
    
    print(f"=== 测试结果 ===")
    print(f"平均响应一致性 (可靠性): {avg_reliability:.3f}")
    print(f"测试问题数量: {len(test_questions)}")
    print(f"每个问题生成次数: 3")
    print(f"可靠性分数范围: 0.0-1.0 (越接近1.0越一致)")
    
    return avg_reliability

if __name__ == "__main__":
    test_model_reliability()
