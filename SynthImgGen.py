from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image
import torch
import time 
import math


pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "stabilityai/stable-diffusion-2",
    torch_dtype=torch.float16
).to("cuda")  

init_image = Image.open("Query_Images/UEslm2bdYSM_dist-369.97.jpg").convert("RGB")
#print(type(init_image.size))
image_size = init_image.size
if image_size[0] * image_size[1] > 2138400:
    width_scaling = 1920 / image_size[0] 
    height_scaling = 1080 / image_size[1]
    scaling_factor = width_scaling if width_scaling < height_scaling else height_scaling
    new_img_size = ( math.trunc(image_size[0] * scaling_factor) , math.trunc(image_size[1] * scaling_factor) )
    init_image.thumbnail(new_img_size, Image.LANCZOS)

prompt = "A pathway with tall crops along the side"
strength = 0.7
guidance_scale = 7.5

image = pipe(prompt=prompt, image=init_image, strength=strength, guidance_scale=guidance_scale).images[0]

filename = f"generated_{int(time.time())}.png"
print(f"generated_{int(time.time())}.png")
image.save("Synthetic_Images/" + filename)
image.show()
