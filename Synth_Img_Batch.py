from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image
import torch
import time
import math
import os

output_dir = "Diffusion_Testing"

IMAGES_GENERATED = 1
PAUSE_TIMER = 0 # SECONDS


image_batch = [
    "Diffusion_Testing\Background.png",
    "Diffusion_Testing\Crops.png"
]

images_path = ""

prompt_batch = ( # YOU HAVE TO KEEP THE FIRST COMMAAAAAAAA
    "A grassy pathway",
    "Tall crops on the side of a pathway" 
)

default_prompt = "A pathway with tall crops along the side"

def image_folder_scan(path):
    if path:
        dir_list = os.listdir(path)
        dir_list = [path + img_name for img_name in dir_list] # appends the path to the start of each directory
        if dir_list:
            global image_batch
            image_batch = image_batch + dir_list
        else:
            print("Warning: No images in given path")

def open_and_resize_image(image_path):
    image = Image.open(image_path).convert("RGB")
    if image.size[0] * image.size[1] > 2138400:
        image_size = image.size
        scaling_factor = min(1920 / image_size[0], 1080 / image_size[1])
        new_img_size = (math.trunc(image_size[0] * scaling_factor),
                        math.trunc(image_size[1] * scaling_factor))
        image.thumbnail(new_img_size, Image.LANCZOS)
    return image

image_folder_scan(images_path)

img_list = [open_and_resize_image(path) for path in image_batch] if image_batch else []
prompt_list = list(prompt_batch) if prompt_batch else []

if not prompt_list:
    prompt_list = [default_prompt]


if len(prompt_list) == 1 and len(img_list) >= 1:
    pairs = [(img, prompt_list[0]) for img in img_list]
elif len(img_list) == 1 and len(prompt_list) > 1:
    pairs = [(img_list[0], p) for p in prompt_list]
elif len(img_list) > 1 and len(prompt_list) >= 1:
    if len(img_list) > len(prompt_list):
        pairs = [(img_list[i], prompt_list[i] if i < len(prompt_list) else prompt_list[-1])
                 for i in range(len(img_list))]
    else:
        pairs = list(zip(img_list, prompt_list))
else:
    raise ValueError("At least one image path and one prompt must be provided.")

pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "stabilityai/stable-diffusion-2",
    torch_dtype=torch.float16
).to("cuda")  

strength = 0.7
guidance_scale = 7.5

os.makedirs(output_dir, exist_ok=True)

for idx, (img, prompt) in enumerate(pairs):
    print(f"Processing image {idx+1} to generate {IMAGES_GENERATED} images with prompt: {prompt}")
    for i in range(IMAGES_GENERATED):
        generator = torch.Generator("cuda").manual_seed(int(time.time()) + i)
        result = pipe(
            prompt=prompt,
            image=img,
            strength=strength,
            guidance_scale=guidance_scale,
            generator=generator
        )
        output_image = result.images[0]
        filename = f"generated_{int(time.time())}_{idx+1}_{i+1}.png"
        filepath = os.path.join(output_dir, filename)
        output_image.save(filepath)
        print(f"Saved {filepath}")
    time.sleep(PAUSE_TIMER)
