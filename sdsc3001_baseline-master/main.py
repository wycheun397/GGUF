from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer
from typing import List, Dict, Optional
import torch
import json
import time
import logging
import yaml

logging.basicConfig(level=logging.DEBUG)

app = FastAPI()

# Global model, tokenizer
model = None
tokenizer = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, tokenizer
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    server_params = config.get('server', {})
    model_id = server_params.get('model', "Qwen/Qwen3-8B")
    dtype = server_params.get('dtype', "auto")
    trust = server_params.get('trust_remote_code', True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=trust,
        torch_dtype=dtype,
        device_map="auto"
    )
    yield
    # Cleanup
    del model, tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

app = FastAPI(lifespan=lifespan)

# Original custom endpoint
class PromptRequest(BaseModel):
    prompt: str
    max_tokens: int = 256
    temperature: float = 0.0

@app.post("/generate")
async def generate_text(req: PromptRequest):
    if model is None:
        raise RuntimeError("Model not initialized")
    formatted_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": req.prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=req.max_tokens,
        do_sample=True if req.temperature > 0 else False,
        temperature=req.temperature,
        top_k=50,
        pad_token_id=tokenizer.eos_token_id
    )
    generated_text = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
    return {"generated_text": generated_text}

# OpenAI-compatible endpoint
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    temperature: Optional[float] = 0.0
    max_tokens: Optional[int] = 256
    top_p: Optional[float] = 1.0
    n: Optional[int] = 1  # Only 1 for streaming simplicity
    stream: Optional[bool] = False  # NEW: Support stream

async def stream_generator(req: ChatCompletionRequest, formatted_prompt: str):
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    generation_kwargs = {
        **inputs,
        "streamer": streamer,
        "max_new_tokens": req.max_tokens,
        "do_sample": True if req.temperature > 0 else False,
        "temperature": req.temperature,
        "top_p": req.top_p,
        "top_k": 50,
        "pad_token_id": tokenizer.eos_token_id
    }
    # Run generation in background thread
    from threading import Thread
    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    # Yield chunks in OpenAI SSE format
    generated_text = ""
    for new_text in streamer:
        generated_text += new_text
        chunk = {
            "id": "chatcmpl-dummy",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": req.model or server_params.get('model', "Qwen/Qwen3-8B"),
            "choices": [{"index": 0, "delta": {"content": new_text}, "finish_reason": None}]
        }
        yield f"data: {json.dumps(chunk)}\n\n"

    # Final chunk
    prompt_tokens = len(inputs['input_ids'][0])
    completion_tokens = len(tokenizer.encode(generated_text))
    final_chunk = {
        "id": "chatcmpl-dummy",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": req.model or server_params.get('model', "Qwen/Qwen3-8B"),
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
    }
    yield f"data: {json.dumps(final_chunk)}\n\n"
    yield "data: [DONE]\n\n"

@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    try:
        logging.info(f"Received request: {req.dict()}")
        
        if model is None:
            raise RuntimeError("Model not initialized")
        
        formatted_prompt = tokenizer.apply_chat_template(
            [msg.dict() for msg in req.messages],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        
        if req.stream:
            return StreamingResponse(stream_generator(req, formatted_prompt), media_type="text/event-stream")
        
        # Non-streaming (existing logic)
        inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=req.max_tokens,
            do_sample=True if req.temperature > 0 else False,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=50,
            pad_token_id=tokenizer.eos_token_id
        )
        generated_text = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
        
        choices = [{
            "index": 0,
            "message": {"role": "assistant", "content": generated_text},
            "finish_reason": "stop" if tokenizer.eos_token in generated_text else "length"
        }]
        
        prompt_tokens = len(inputs['input_ids'][0])
        completion_tokens = len(tokenizer.encode(generated_text))
        
        response_dict = {
            "id": "chatcmpl-dummy",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.model or server_params.get('model', "Qwen/Qwen3-8B"),
            "choices": choices,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens
            }
        }
        
        logging.info(f"Returning response: {response_dict}")
        return response_dict
    except Exception as e:
        logging.error(f"Error in endpoint: {str(e)}")
        raise