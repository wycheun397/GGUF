#!/bin/bash

echo "=== 开始运行 GPU 基准测试 ==="

# 清理旧的 Ray 进程
echo "清理旧的 Ray 进程..."
ray stop --force 2>/dev/null || true

# 设置环境变量
export OPENAI_API_BASE='http://localhost:8000/v1'
export OPENAI_API_KEY='dummy'

# 设置 Ray 相关环境变量以增加超时和减少冲突
export RAY_GCS_RPC_SERVER_CONNECT_TIMEOUT_S=180  # 增加到 180 秒
export RAY_TIMEOUT_MS_TASK_WAIT_FOR_DEATH_INFO=180000
export RAY_memory_monitor_refresh_ms=0
export RAY_graceful_actor_teardown_enabled=0
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
export RAY_DEDUP_LOGS=0  # 关闭日志去重以获得更多信息

# 启动 Ray 集群（使用较少的资源）
echo "启动 Ray 集群..."
ray start --head --num-cpus 2 --num-gpus 0 --port=6379 --dashboard-port=8265 --metrics-export-port=8080 --disable-usage-stats

# 等待 Ray 集群启动
echo "等待 Ray 集群启动... (20秒)"
sleep 20

# 检查 Ray 集群状态
echo "检查 Ray 集群状态..."
if ray status > /dev/null 2>&1; then
    echo "✅ Ray 集群启动成功！"
else
    echo "❌ Ray 集群启动失败！"
    kill $SERVER_PID 2>/dev/null || true
    ray stop 2>/dev/null || true
    exit 1
fi
# 运行 GPU 基准测试
echo "开始运行 GPU 基准测试..."
python token_benchmark_ray.py \
  --model '/home/wycheun397/qwen3/qwen3-8b-gguf/qwen3-8b.gguf' \
  --mean-input-tokens 256 \
  --stddev-input-tokens 64 \
  --mean-output-tokens 128 \
  --stddev-output-tokens 32 \
  --max-num-completed-requests 10 \
  --timeout 1200 \
  --num-concurrent-requests 2 \
  --results-dir results_gpu \
  --llm-api openai \
  --additional-sampling-params '{"temperature": 0.7, "top_p": 0.9, "max_tokens": 128}'

BENCHMARK_EXIT_CODE=$?

# 等待几秒钟确保所有进程都完成
sleep 5

# 清理
echo "停止 Ray 集群..."
ray stop 2>/dev/null || true

if [ $BENCHMARK_EXIT_CODE -eq 0 ]; then
    echo "✅ GPU 基准测试完成！"
    echo "结果保存在: /home/wycheun397/qwen3/sdsc3001_benchmark-main/results_gpu/"
else
    echo "❌ GPU 基准测试失败，退出码: $BENCHMARK_EXIT_CODE"
fi

echo "=== 脚本执行完毕 ==="
