# SYNTETHIC DATA TOOLS


## Description

Many different scripts that I used in the crop detection project. It simplifies gathering sorting and creating
It uses tkinter and napari for UI and StableDiffusionInpaintPipeline from the diffusers library
More specifically it uses the 'stabilityai/stable-diffusion-2' model

## The tools:

### CollectImages

This uses unplash api to collect images based on keywords. This was what I used to get a large range of potential datapoints.

It takes in queries to use, downloads an amount of images specified then stores the query to avoid duplicate requests

```python
queries = [
    "farming pathway", "crop pathway farm"
]

used_queries = open("used_queries.csv", "a")
```

***

### ImageSorting

A simple ui with keep and remove buttons. I used this to verify compisition of each image, however it can be used to sort for any parameters.

![alt text](https://github.com/Ronan123321/SDT/blob/master/examples/image_sorting.png)

***

### **SoftMask_Gen**

A napari ui which allows drawing of a mask on a base image. The mask should represent, both, the expected output for testing, as well as the area that will be included in stable diffusion. This is then ran through the diffusion model with the prompts specified.

This was the final pipeline for generating the synthetic data

![til](https://github.com/Ronan123321/SDT/blob/master/examples/napari_example.gif)

This then creates the following mask

![alt_text](https://github.com/Ronan123321/SDT/blob/master/examples/soft_mask.png)

This is then used to generate the new images ready to fine-tune the segformer-B0

#### Here is some of the code:

Generation can be adjusted with the following parameters
```python
prompts = [
    "field of tall crops",
    "field of vine crops",
    "field of grass crops",
    "field of wheat crops"
]

mask_strength = 0.8
images_per_prompt= 2
negative_prompt = "grass"
```
Here negative prompt is used to avoid grass like in the example video I was sent for the [CropDetection-B0](https://github.com/Ronan123321/CropDetection-B0) project. There are some more but they arent as influential. 

It uses a Gaussian blur as I found it effective
```python
gaussian_blur = 5
expanded_mask = mask.filter(ImageFilter.GaussianBlur(radius=gaussian_blur))
blended_mask = ImageChops.lighter(mask, expanded_mask)
```

An easy improvement would be changing the followin
```python
image_path = r"Query_Images\New\ZvMy1zWZgpw.jpg"
move_to = "Query_Images/Used/"
```
The image had to be specefied manually. Making it go iterate over images in the directory would be way faster, not only do you not have to change the image name but each time you run the script it has to load 'stabilityai/stable-diffusion-2-inpainting' causing long wait times.

This wasn't a major issue because I was generating many images from a small batch but definetly an oversight(or being lazy).

***

## Unfinished/Unused

### napari_testing

I wasnt sure if it was the right tool for the job, I used this to try it out.

### SynthImgGen
This was my first attempt at using Stable Diffusion so unofficially SDTv1
Uses one image and one prompt to generate a second image, I wasn't sure how effective it would be so I started small.

### Synth_Img_Batch
This was building off of SynthImgGen, so SDTv2
Generates a batch of synthetic datapoints based on a list of images(or path to directory) and a list of prompts. These would be ran in parralel so the first image would be used with the first prompt and so on.

However because this was transforming the whole image, the compisition could be changed making it useless.

SoftMask_Gen would be SDTv3 but didnt went it to get confusing so it remains unofficial

***

./Img_Gen_Model contains attempts at replacing the process that was accomplished by the scripts described above.

### Pix2Pix

This was an attempt at replacing the need for sourcing images externally. I wasnt experience with Generative Adversial Networks so this is more or less code copied from a tutorial.

I dont remember if I ever actually tried it but it wasnt in the final pipeline

### U-Net CNN

The U-Net was meant to be a joint Image + Mask model which would automate what is done with the SoftMask_Gen script. This I pursued further than the Pix2Pix but with no success


In the end Stable Diffusion was more realistic for of this project. They were good practice with pytorch instead of huggingface which I usually have to use.


## More...

### Hallucinations
Some of my favorites were


![alt_text](https://github.com/Ronan123321/SDT/blob/master/examples/berries2.png)


To be fair I shouldnt have tried blueberries for tall crops, however


![alt_text](https://github.com/Ronan123321/SDT/blob/master/examples/berries.png)


This one is probably not my fault

The best were when words appeared in the images


![alt_text](https://github.com/Ronan123321/SDT/blob/master/examples/creepy_crops.png)
![alt_text](https://github.com/Ronan123321/SDT/blob/master/examples/creepy_crops2.png)
