#!/usr/bin/env python3
"""
模型质量评估
"""
import requests
import time

def test_model_quality():
    api_url = "http://localhost:8000/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer dummy"
    }
    
    # 测试各种类型的问题
    test_cases = [
        ("事实性问题", "地球的半径是多少公里？"),
        ("概念解释", "什么是机器学习？"),
        ("逻辑推理", "如果所有的猫都会飞，而Tom是一只猫，那么Tom会飞吗？"),
        ("数学问题", "计算 156 × 234"),
        ("编程问题", "Python中如何反转一个列表？")
    ]
    
    print("=== 模型质量评估 ===\n")
    
    for category, question in test_cases:
        print(f"【{category}】{question}")
        
        payload = {
            "model": "qwen3-8b-gguf",
            "messages": [{"role": "user", "content": question}],
            "max_tokens": 300,
            "temperature": 0.3
        }
        
        try:
            response = requests.post(api_url, headers=headers, json=payload, timeout=30)
            if response.status_code == 200:
                result = response.json()
                answer = result.get("choices", [{}])[0].get("message", {}).get("content", "")
                print(f"回答: {answer[:200]}...")  # 显示前200个字符
            else:
                print(f"API 错误: {response.status_code}")
        except Exception as e:
            print(f"请求失败: {str(e)}")
        
        print("-" * 50)
        time.sleep(1)

if __name__ == "__main__":
    test_model_quality()
