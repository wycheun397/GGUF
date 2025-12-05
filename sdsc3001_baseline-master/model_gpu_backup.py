# model.py - や GGUF 家セ

from llama_cpp import Llama
import json
import os

class ModelWrapper:
    def __init__(self, model_path, n_ctx=4096, n_gpu_layers=-1, verbose=False):
        """
        ﹍て GGUF 家
        :param model_path: .gguf ゅン隔?
        :param n_ctx: ゅ?
        :param n_gpu_layers: GPU ??-1 ボ场
        :param verbose: 琌???らв
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"家ゅンぃ: {model_path}")

        self.model = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=verbose,
            # ???誹惠璶?俱
            # n_batch=512,
            # n_threads=4,
        )

    def generate(self, prompt, max_tokens=512, temperature=0.7, top_p=0.95, stop=None):
        """
        ネΘゅセ
        :param prompt: ?矗ボ
        :param max_tokens: 程ネΘ token ?
        :param temperature: ?
        :param top_p: top_p
        :param stop: 氨ゎ?
        :return: ネΘゅセ
        """
        if stop is None:
            stop = ["\n", "###", "</s>"]  # 盽?氨ゎ才

        output = self.model(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            echo=False,  # ぃ??
        )
        return output['choices'][0]['text'].strip()

def load_model(model_name_or_path, device="cuda", **kwargs):
    """
    ?家ㄧ?ㄑ baseline ㄏノ
    :param model_name_or_path: 家隔?GGUF ゅン
    :param device: ??"cuda" ┪ "cpu"?ń?甧??パ llama.cpp 北
    :return: ModelWrapper ?ㄒ
    """
    print(f"タ? GGUF 家: {model_name_or_path}")
    # ? kwargs い矗皌竚
    n_ctx = kwargs.get("n_ctx", 4096)
    n_gpu_layers = kwargs.get("n_gpu_layers", -1)
    verbose = kwargs.get("verbose", False)

    model = ModelWrapper(
        model_path=model_name_or_path,
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu_layers,
        verbose=verbose
    )
    return model