# Copyright 2025 EditMGT Team. All rights reserved.
"""ComfyUI custom nodes for EditMGT image editing."""

import gc
import importlib
import os
import sys
from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image
import torch

DEFAULT_NEGATIVE_PROMPT = (
    "worst quality, low quality, low res, blurry, distortion, watermark, logo, "
    "signature, text, jpeg artifacts, signature, sketch, duplicate, ugly, identifying mark"
)

_REPO_DIR = os.path.dirname(os.path.abspath(__file__))
_EDITMGT_IMPORTS: Dict[str, Any] = {}
_PIPE_CACHE: Dict[str, Any] = {"key": None, "pipe": None}


def _get_comfy_helpers():
    """Return optional ComfyUI runtime helpers when running inside ComfyUI."""
    mm = None
    folder_paths = None
    progress_bar_cls = None
    try:
        import comfy.model_management as mm  # type: ignore
    except ImportError:
        pass
    try:
        import folder_paths  # type: ignore
    except ImportError:
        pass
    try:
        from comfy.utils import ProgressBar as progress_bar_cls  # type: ignore
    except ImportError:
        pass
    return mm, folder_paths, progress_bar_cls


def _import_editmgt_modules() -> Dict[str, Any]:
    """
    Lazily import EditMGT's `src.*` modules while isolating against any unrelated
    `src` package registered by other ComfyUI custom nodes.
    """
    if _EDITMGT_IMPORTS:
        return _EDITMGT_IMPORTS

    stashed_modules: Dict[str, Any] = {}
    existing_src = sys.modules.get("src")
    need_isolation = False
    if existing_src is not None:
        src_file = getattr(existing_src, "__file__", None) or ""
        src_paths = [os.path.abspath(p) for p in getattr(existing_src, "__path__", [])]
        belongs_here = (
            (src_file and os.path.abspath(src_file).startswith(_REPO_DIR))
            or any(p.startswith(_REPO_DIR) for p in src_paths)
        )
        need_isolation = not belongs_here

    if need_isolation:
        for mod_name in list(sys.modules.keys()):
            if mod_name == "src" or mod_name.startswith("src."):
                stashed_modules[mod_name] = sys.modules.pop(mod_name)

    added_sys_path = False
    if _REPO_DIR not in sys.path:
        sys.path.insert(0, _REPO_DIR)
        added_sys_path = True
    elif need_isolation:
        sys.path.insert(0, _REPO_DIR)
        added_sys_path = True

    try:
        editmgt_mod = importlib.import_module("src.editmgt")
        dataset_mod = importlib.import_module("src.dataset_utils")
        _EDITMGT_IMPORTS["init_edit_mgt"] = editmgt_mod.init_edit_mgt
        _EDITMGT_IMPORTS["tokenize_prompt"] = dataset_mod.tokenize_prompt
        _EDITMGT_IMPORTS["encode_prompt"] = dataset_mod.encode_prompt
    finally:
        if added_sys_path and _REPO_DIR in sys.path:
            sys.path.remove(_REPO_DIR)
        if need_isolation:
            for mod_name in list(sys.modules.keys()):
                if mod_name == "src" or mod_name.startswith("src."):
                    sys.modules.pop(mod_name, None)
            sys.modules.update(stashed_modules)

    return _EDITMGT_IMPORTS


def _resolve_model_path(model_path: str) -> str:
    """Resolve local ComfyUI models/editmgt paths or pass through HF repo IDs."""
    model_path = (model_path or "WeiChow/EditMGT").strip()
    if os.path.exists(model_path):
        return model_path

    _, folder_paths, _ = _get_comfy_helpers()
    if folder_paths is not None:
        models_dir = getattr(folder_paths, "models_dir", None)
        if models_dir:
            candidate = os.path.join(models_dir, "editmgt", model_path)
            if os.path.exists(candidate):
                return candidate
    return model_path


def _comfy_image_to_pil_list(image: torch.Tensor):
    """Convert ComfyUI IMAGE tensor [B, H, W, C] float32 in [0, 1] to list of RGB PIL Images."""
    if image.ndim == 3:
        image = image.unsqueeze(0)
    arr = image.detach().cpu().float().numpy()
    arr = np.clip(arr * 255.0, 0.0, 255.0).round().astype(np.uint8)
    pil_list = []
    for i in range(arr.shape[0]):
        frame = arr[i]
        if frame.shape[-1] == 4:
            frame = frame[..., :3]
        elif frame.shape[-1] == 1:
            frame = np.repeat(frame, 3, axis=-1)
        pil_list.append(Image.fromarray(frame, mode="RGB"))
    return pil_list


def _pil_list_to_comfy_image(images) -> torch.Tensor:
    """Convert list of RGB PIL Images to ComfyUI IMAGE tensor [B, H, W, C] float32 in [0, 1]."""
    tensors = []
    for img in images:
        if img.mode != "RGB":
            img = img.convert("RGB")
        arr = np.asarray(img, dtype=np.float32) / 255.0
        tensors.append(torch.from_numpy(arr))
    return torch.stack(tensors, dim=0)


class EditMGTLoader:
    """Load and cache the EditMGT inference pipeline for ComfyUI."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_path": (
                    "STRING",
                    {
                        "default": "WeiChow/EditMGT",
                        "multiline": False,
                        "tooltip": "Hugging Face repo ID or local EditMGT checkpoint directory.",
                    },
                ),
                "precision": (
                    ["fp16", "bf16", "fp32"],
                    {
                        "default": "fp16",
                        "tooltip": "fp16 (default mixed precision, ~13.6 GB VRAM), bf16, or fp32.",
                    },
                ),
                "offload_text_encoder": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Keep CLIP & Gemma2 on CPU between calls to reduce peak VRAM (~8.5 GB in fp16).",
                    },
                ),
                "allow_tf32": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Enable TF32 matrix multiplication on Ampere/Hopper GPUs.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("EDITMGT_PIPE",)
    RETURN_NAMES = ("editmgt_pipe",)
    FUNCTION = "load_model"
    CATEGORY = "EditMGT"

    def load_model(
        self,
        model_path: str = "WeiChow/EditMGT",
        precision: str = "fp16",
        offload_text_encoder: bool = False,
        allow_tf32: bool = True,
    ) -> Tuple[Dict[str, Any]]:
        mm, _, _ = _get_comfy_helpers()
        if mm is not None:
            device = mm.get_torch_device()
        else:
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        resolved_path = _resolve_model_path(model_path)
        use_offload = bool(offload_text_encoder and device.type == "cuda")
        cache_key = (resolved_path, precision, use_offload, bool(allow_tf32), str(device))

        if _PIPE_CACHE["key"] == cache_key and _PIPE_CACHE["pipe"] is not None:
            return (_PIPE_CACHE["pipe"],)

        # Free previously cached pipeline before loading a new configuration
        if _PIPE_CACHE["pipe"] is not None:
            _PIPE_CACHE["pipe"] = None
            _PIPE_CACHE["key"] = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if mm is not None:
            mm.soft_empty_cache()

        mods = _import_editmgt_modules()
        init_edit_mgt = mods["init_edit_mgt"]

        if use_offload:
            # Load to CPU first so peak VRAM never spikes to hold text encoders + transformer together
            pipe = init_edit_mgt(
                device="cpu",
                precision=precision,
                model_path=resolved_path,
                allow_tf32=allow_tf32,
            )
            pipe.transformer.to(device)
            pipe.vqvae.to(device)
        else:
            pipe = init_edit_mgt(
                device=device,
                precision=precision,
                model_path=resolved_path,
                allow_tf32=allow_tf32,
            )

        bundle = {
            "pipe": pipe,
            "device": device,
            "precision": precision,
            "offload_text_encoder": use_offload,
        }
        _PIPE_CACHE["key"] = cache_key
        _PIPE_CACHE["pipe"] = bundle
        return (bundle,)


class EditMGTEdit:
    """Run EditMGT image editing on a ComfyUI IMAGE tensor."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "editmgt_pipe": ("EDITMGT_PIPE",),
                "image": ("IMAGE",),
                "prompt": (
                    "STRING",
                    {
                        "default": "Make it into Ghibli style",
                        "multiline": True,
                    },
                ),
                "negative_prompt": (
                    "STRING",
                    {
                        "default": DEFAULT_NEGATIVE_PROMPT,
                        "multiline": True,
                    },
                ),
                "steps": ("INT", {"default": 16, "min": 4, "max": 64, "step": 1}),
                "guidance_scale": ("FLOAT", {"default": 6.0, "min": 1.0, "max": 20.0, "step": 0.5}),
                "reference_strength": ("FLOAT", {"default": 1.1, "min": 0.5, "max": 2.0, "step": 0.05}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "auto_resize_to_1024": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "EditMGT is trained at 1024x1024; keep True to edit at 1024x1024 and resize back.",
                    },
                ),
            },
            "optional": {
                "local_guidance": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.005,
                        "tooltip": "Region-Hold local guidance strength (0.0 disables; try 0.01 for localized edits).",
                    },
                ),
                "local_query_text": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional target keyword in prompt for Region-Hold attention localization.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "edit"
    CATEGORY = "EditMGT"

    def _encode_prompts_offloaded(
        self,
        pipe,
        device: torch.device,
        prompt_text: str,
        neg_prompt_text: str,
        guidance_scale: float,
    ):
        """Temporarily move text encoders to GPU, encode prompts, then offload back to CPU."""
        mods = _import_editmgt_modules()
        tokenize_prompt = mods["tokenize_prompt"]
        encode_prompt = mods["encode_prompt"]

        raw_transformer = getattr(pipe.transformer, "_orig_mod", pipe.transformer)
        arch = raw_transformer.text_encoder_architecture
        encoders = [pipe.text_encoder, pipe.text_encoder_t5] if pipe.text_encoder_t5 is not None else pipe.text_encoder
        tokenizers = [pipe.tokenizer, pipe.tokenizer_t5] if pipe.tokenizer_t5 is not None else pipe.tokenizer

        try:
            pipe.text_encoder.to(device)
            if pipe.text_encoder_t5 is not None:
                pipe.text_encoder_t5.to(device)

            with torch.no_grad():
                pos_ids = tokenize_prompt(tokenizers, [prompt_text], arch, device=device)
                encoder_hidden_states, prompt_embeds = encode_prompt(encoders, pos_ids, arch)

                neg_encoder_hidden_states = None
                neg_prompt_embeds = None
                if guidance_scale > 1.0:
                    neg_list = [neg_prompt_text] if neg_prompt_text else [""]
                    neg_ids = tokenize_prompt(tokenizers, neg_list, arch, device=device)
                    neg_encoder_hidden_states, neg_prompt_embeds = encode_prompt(encoders, neg_ids, arch)
        finally:
            pipe.text_encoder.to("cpu")
            if pipe.text_encoder_t5 is not None:
                pipe.text_encoder_t5.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()

        return encoder_hidden_states, prompt_embeds, neg_encoder_hidden_states, neg_prompt_embeds

    def edit(
        self,
        editmgt_pipe: Dict[str, Any],
        image: torch.Tensor,
        prompt: str,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        steps: int = 16,
        guidance_scale: float = 6.0,
        reference_strength: float = 1.1,
        seed: int = 42,
        auto_resize_to_1024: bool = True,
        local_guidance: float = 0.0,
        local_query_text: str = "",
    ) -> Tuple[torch.Tensor]:
        pipe = editmgt_pipe["pipe"]
        device = editmgt_pipe["device"]
        offload_text_encoder = editmgt_pipe.get("offload_text_encoder", False)
        mm, _, progress_bar_cls = _get_comfy_helpers()

        pil_inputs = _comfy_image_to_pil_list(image)
        pbar = progress_bar_cls(steps * len(pil_inputs)) if progress_bar_cls is not None else None

        neg_text = negative_prompt.strip()
        neg_arg = neg_text if neg_text else None
        query_text = (local_query_text or "").strip()
        use_local = float(local_guidance) > 0.0

        outputs = []
        try:
            if use_local:
                raw_tf = getattr(pipe.transformer, "_orig_mod", pipe.transformer)
                total_blocks = len(raw_tf.transformer_blocks) + len(raw_tf.single_transformer_blocks)
                default_blocks = [i for i in range(28, 37) if i < total_blocks]
                pipe.local_guidance = float(local_guidance)
                pipe.local_query_text = query_text if query_text else None
                pipe.attention_enable_blocks = default_blocks or [max(0, total_blocks - 1)]
            else:
                pipe.local_guidance = 0.0
                pipe.local_query_text = None
                pipe.attention_enable_blocks = None

            # Precompute text embeddings once across the batch when offloading text encoders
            precomputed = None
            keep_encoders_for_query = offload_text_encoder and use_local and bool(query_text)
            if offload_text_encoder and not keep_encoders_for_query:
                precomputed = self._encode_prompts_offloaded(
                    pipe=pipe,
                    device=device,
                    prompt_text=prompt,
                    neg_prompt_text=neg_text,
                    guidance_scale=float(guidance_scale),
                )
            elif keep_encoders_for_query:
                pipe.text_encoder.to(device)
                if pipe.text_encoder_t5 is not None:
                    pipe.text_encoder_t5.to(device)

            for idx, pil_img in enumerate(pil_inputs):
                w, h = pil_img.size
                gen_device = device if device.type == "cuda" else torch.device("cpu")
                generator = torch.Generator(device=gen_device).manual_seed(int(seed) + idx)

                def _step_callback(step_idx, timestep, latents):
                    if mm is not None:
                        mm.throw_exception_if_processing_interrupted()
                    if pbar is not None:
                        pbar.update(1)

                call_kwargs = dict(
                    height=h,
                    width=w,
                    num_inference_steps=int(steps),
                    guidance_scale=float(guidance_scale),
                    reference_strength=float(reference_strength),
                    reference_image=[pil_img],
                    generator=generator,
                    auto_resize_to_1024=bool(auto_resize_to_1024),
                    callback=_step_callback,
                    callback_steps=1,
                )

                if precomputed is not None:
                    enc_hs, p_emb, neg_enc_hs, neg_p_emb = precomputed
                    call_kwargs["encoder_hidden_states"] = enc_hs
                    call_kwargs["prompt_embeds"] = p_emb
                    if neg_p_emb is not None:
                        call_kwargs["negative_encoder_hidden_states"] = neg_enc_hs
                        call_kwargs["negative_prompt_embeds"] = neg_p_emb
                else:
                    call_kwargs["prompt"] = [prompt]
                    call_kwargs["negative_prompt"] = neg_arg

                result = pipe(**call_kwargs)
                outputs.append(result.images[0])
        finally:
            if hasattr(pipe.transformer, "clear_attention_hooks"):
                pipe.transformer.clear_attention_hooks()
            pipe.local_guidance = 0.0
            pipe.local_query_text = None
            pipe.attention_enable_blocks = None
            if offload_text_encoder:
                pipe.text_encoder.to("cpu")
                if pipe.text_encoder_t5 is not None:
                    pipe.text_encoder_t5.to("cpu")
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        return (_pil_list_to_comfy_image(outputs),)


NODE_CLASS_MAPPINGS = {
    "EditMGTLoader": EditMGTLoader,
    "EditMGTEdit": EditMGTEdit,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "EditMGTLoader": "EditMGT Loader",
    "EditMGTEdit": "EditMGT Image Edit",
}
