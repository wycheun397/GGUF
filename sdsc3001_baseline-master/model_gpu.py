# model_gpu.py - 支持 GGUF 模型的版本 (启用 GPU)

from llama_cpp import Llama
import json
import os

class ModelWrapper:
    def __init__(self, model_path, n_ctx=4096, n_gpu_layers=-1, verbose=False):
        """
        初始化 GGUF 模型 (GPU 版本)
        :param model_path: .gguf 文件路径
        :param n_ctx: 上下文长度
        :param n_gpu_layers: GPU 层数（-1 表示全部，0 表示 CPU）
        :param verbose: 是否输出详细日志
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        # 关键修改：将 n_gpu_layers 设置为 -1，启用所有 GPU 层
        self.model = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=-1,  # ⬅️ 关键：启用所有 GPU 层
            verbose=verbose,
            # 如果你的 GPU 内存较小，可以尝试减少 n_batch
            # n_batch=512,
        )

    def generate(self, prompt, max_tokens=512, temperature=0.7, top_p=0.95, stop=None):
        """
        生成文本 (GPU 版本)
        :param prompt: 输入提示
        :param max_tokens: 最大生成 token 数
        :param temperature: 温度
        :param top_p: top_p
        :param stop: 停止词列表
        :return: 生成的文本
        """
        if stop is None:
            stop = ["\n", "###", "</s>"]  # 常见停止符

        output = self.model(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            echo=False,  # 不回显输入
        )
        return output['choices'][0]['text'].strip()

def load_model(model_name_or_path, device="cuda", **kwargs):
    """
    加载模型的入口函数，供 baseline 使用 (GPU 版本)
    :param model_name_or_path: 模型路径（GGUF 文件）
    :param device: 设备（"cuda" 或 "cpu"），这里仅作兼容，实际由 llama.cpp 控制
    :return: ModelWrapper 实例
    """
    print(f"正在加载 GGUF 模型 (GPU): {model_name_or_path}")
    # 从 kwargs 中提取配置
    n_ctx = kwargs.get("n_ctx", 4096)
    n_gpu_layers = kwargs.get("n_gpu_layers", -1)  # 默认使用 GPU
    verbose = kwargs.get("verbose", False)

    model = ModelWrapper(
        model_path=model_name_or_path,
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu_layers,
        verbose=verbose
    )
    return model
