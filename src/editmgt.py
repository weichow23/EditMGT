# Copyright 2025 EditMGT Team. All rights reserved.
import torch
from diffusers import VQModel
from transformers import CLIPTextModelWithProjection, CLIPTokenizer, AutoModel, AutoTokenizer
from src.scheduler import Scheduler
from src.pipeline import Pipeline
from src.transformer import Transformer2DModel


def init_edit_mgt(
    device='cuda:0',
    enable_bf16=False,
    precision=None,
    model_path='WeiChow/EditMGT',
    allow_tf32=True,
):
    """
    Initialize the EditMGT inference pipeline.

    Args:
        device: Target device (e.g., 'cuda:0').
        enable_bf16: Legacy flag; selects precision='bf16' when True.
        precision: One of {'fp16', 'bf16', 'fp32'}. Defaults to 'fp16'
            (mixed precision with FP32 VQ-VAE and text projection for numerical stability).
        model_path: HuggingFace repo ID or local checkpoint directory.
        allow_tf32: Enable TF32 matmul on Ampere/Hopper GPUs.
    """
    if allow_tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    if precision is None:
        precision = "bf16" if enable_bf16 else "fp16"
    precision = precision.lower()
    if precision not in ("fp16", "bf16", "fp32"):
        raise ValueError(f"Unsupported precision '{precision}'. Choose from 'fp16', 'bf16', 'fp32'.")

    text_encoder_clip = CLIPTextModelWithProjection.from_pretrained(
        model_path, subfolder="text_encoder"
    )
    tokenizer_clip = CLIPTokenizer.from_pretrained(
        model_path, subfolder="tokenizer"
    )
    gemma_dtype = torch.float32 if (precision == "fp32" or not torch.cuda.is_available()) else torch.bfloat16
    model_gemma = AutoModel.from_pretrained(
        model_path, subfolder="llm_encoder", torch_dtype=gemma_dtype, output_hidden_states=True
    )
    tokenizer_gemma = AutoTokenizer.from_pretrained(model_path, subfolder="llm_encoder")

    vq_model = VQModel.from_pretrained(model_path, subfolder="vqvae")
    scheduler = Scheduler.from_pretrained(model_path, subfolder="scheduler")

    if precision == "fp16":
        model = Transformer2DModel.from_pretrained(model_path, subfolder="editmgt", torch_dtype=torch.float16)
        if model.connector is not None:
            model.connector.to(torch.float32)
        model.context_embedder.to(torch.float32)
        model.encoder_proj_layer_norm.to(torch.float32)
        autocast_dtype = torch.float16
    elif precision == "bf16":
        model = Transformer2DModel.from_pretrained(model_path, subfolder="editmgt", torch_dtype=torch.bfloat16)
        autocast_dtype = torch.bfloat16
    else:
        model = Transformer2DModel.from_pretrained(model_path, subfolder="editmgt", torch_dtype=torch.float32)
        autocast_dtype = None

    pipe = Pipeline(
        transformer=model,
        tokenizer=tokenizer_clip,
        text_encoder=text_encoder_clip,
        vqvae=vq_model,
        scheduler=scheduler,
        text_encoder_t5=model_gemma,
        tokenizer_t5=tokenizer_gemma,
    )
    pipe.transformer_autocast_dtype = autocast_dtype
    if str(device) != "cpu":
        pipe = pipe.to(device)

    return pipe