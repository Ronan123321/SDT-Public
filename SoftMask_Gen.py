from diffusers import StableDiffusionInpaintPipeline
from PIL import Image, ImageFilter, ImageDraw, ImageChops
from napari.settings import get_settings
import napari.settings._application
import napari.settings
from skimage import io
import numpy as np
import math
import shutil
import random
import torch
import napari
import time

print(torch.version.cuda)

image_path = r"Query_Images\New\AI_1.jpg"
move_to = "Query_Images/Used/"

prompts = [
    "field of tall crops",
    "field of vine crops",
    "field of grass crops",
    "field of wheat crops"
]

def make_multiple_of_8(image):
    width, height = image.size
    new_width = (width + 7) // 8 * 8
    new_height = (height + 7) // 8 * 8
    padded_image = Image.new("RGB", (new_width, new_height), (0, 0, 0))
    padded_image.paste(image, (0, 0)) 
    return padded_image

def open_and_resize_image(image_path):
    image = Image.open(image_path).convert("RGB")
    # resize if the image area is larger than a given threshold (like 2138400 pixels)
    if image.size[0] * image.size[1] > 2138400:
        image_size = image.size
        scaling_factor = min(1920 / image_size[0], 1080 / image_size[1])
        new_img_size = (math.trunc(image_size[0] * scaling_factor),
                        math.trunc(image_size[1] * scaling_factor))
        image.thumbnail(new_img_size, Image.LANCZOS)
    return image

init_image = open_and_resize_image(image_path)
init_image = make_multiple_of_8(init_image)  # ensure dimensions are a multiple of 8

mask = Image.new("L", init_image.size, 0)  # black mask
draw = ImageDraw.Draw(mask)

# use Napari to draw soft mask (user input)
def draw_softmask(image):
    viewer = napari.Viewer()
    viewer.add_image(image, name='Base Image')
    shapes_layer = viewer.add_shapes(name='Mask', shape_type='polygon', edge_color='red')
    settings = get_settings()
    settings.application.window_maximized = True
    napari.run()
    return shapes_layer.data 

resized_image_np = np.array(init_image)

masks_list = draw_softmask(resized_image_np)
polygon_points_list = []

if masks_list:
    for masks in masks_list:
        polygon_masks = np.array(masks, dtype=np.float32)[:, ::-1]  # swap coords
        polygon_points_list.append([tuple(coord) for coord in polygon_masks])

for polygon_points in polygon_points_list:
    draw.polygon(polygon_points, fill=248)

# apply gaussian blur for soft mask
gaussian_blur = 5
#soft_mask = mask.filter(ImageFilter.GaussianBlur(radius=random.randrange(1,30)))
expanded_mask = mask.filter(ImageFilter.GaussianBlur(radius=gaussian_blur))
blended_mask = ImageChops.lighter(mask, expanded_mask)
blended_mask.save("soft_mask.png") 

pipe = StableDiffusionInpaintPipeline.from_pretrained(
    "stabilityai/stable-diffusion-2-inpainting",
    torch_dtype=torch.float16
).to("cuda")

width, height = init_image.size 
mask_strength = 0.8
images_per_prompt= 2
negative_prompt = "grass"

for prompt in prompts:
    for i in range(images_per_prompt):
        generator = torch.Generator("cuda").manual_seed(int(time.time()) + i)

        result = pipe(prompt=prompt, negative_prompt=negative_prompt, image=init_image, mask_image=blended_mask, width=width, height=height, mask_strength=mask_strength).images[0]
        time_save = int(time.time()) + i # i just for fun
        result.save("Diffusion_Testing/images/image_" + str(time_save) + ".png")
        blended_mask.save("Diffusion_Testing/masks/image_" + str(time_save) + ".png")

shutil.move(image_path, move_to)
