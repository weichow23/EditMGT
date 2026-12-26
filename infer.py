'''
Copyright 2025 EditMGT Team. All rights reserved.
'''
import os
import sys
sys.path.append("./")
from PIL import Image
from src.editmgt import init_edit_mgt
from src.v2_model import negative_prompt

if __name__ == "__main__":
    # Supports precision='fp16' (default), 'bf16', or 'fp32'
    pipe = init_edit_mgt(device='cuda:0')

    # pipe.local_guidance=0.01 # After starting, it will use the local GS auxiliary mode.
    # pipe.local_query_text = 'owl' # Use specific words as attention queries
    # pipe.attention_enable_blocks = [i for i in range(28, 37)]  # attention layer used
    input_image = Image.open('assets/case_5.jpg')
    w, h = input_image.size
    result = pipe(
        prompt=['Make it into Ghibli style'],
        height=h,
        width=w,
        num_inference_steps=16, # 16 steps is the default setting in our paper; increase to 24-36 for complex edits
        guidance_scale=6,
        reference_strength=1.1,
        reference_image=[input_image],
        negative_prompt=negative_prompt or None,
    )
    output_dir = "./output"
    os.makedirs(output_dir, exist_ok=True)

    file_path = os.path.join(output_dir, f"edited_case_5.png")
    result.images[0].save(file_path)
