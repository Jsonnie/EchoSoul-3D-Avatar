#!/bin/bash
# EchoSoul 3D Avatar Startup Script
# Please set your DeepSeek API key and local paths before running.

export DEEPSEEK_API_KEY="${DEEPSEEK_API_KEY:-your_deepseek_api_key_here}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export LAM_ROOT="${LAM_ROOT:-$(pwd)/LAM}"
export BLENDER_PATH="${BLENDER_PATH:-blender}"
export SENSEVOICE_DIR="${SENSEVOICE_DIR:-$(pwd)/models/SenseVoiceSmall}"
export F5_CKPT="${F5_CKPT:-$(pwd)/models/F5-TTS/F5TTS_v1_Base/model_1250000.safetensors}"
export F5_VOCAB="${F5_VOCAB:-$(pwd)/models/F5-TTS/F5TTS_v1_Base/vocab.txt}"
export PYTHONUNBUFFERED=1

python webapp/backend.py
