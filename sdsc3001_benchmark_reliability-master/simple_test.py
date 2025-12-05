#!/usr/bin/env python3
"""
简单测试脚本：直接向你的本地 API 发送请求
"""
import requests
import json

def test_api():
    url = "http://localhost:8000/generate"
    headers = {
        "Content-Type": "application/json"
    }
    
    # 测试问题
    test_questions = [
        "什么是人工智能？",
        "请解释机器学习的概念",
        "Python 中的列表和元组有什么区别？",
        "什么是量子计算？",
        "解释神经网络的基本原理"
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n=== 测试 {i} ===")
        print(f"问题: {question}")
        
        payload = {
            "prompt": question,
            "max_tokens": 256
        }
        
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=60)
            
            if response.status_code == 200:
                result = response.json()
                generated_text = result.get("generated_text", "")
                print(f"回答: {generated_text}")
            else:
                print(f"API 请求失败，状态码: {response.status_code}, 响应: {response.text}")
                
        except Exception as e:
            print(f"请求失败: {str(e)}")

if __name__ == "__main__":
    test_api()
