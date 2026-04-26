import napari
from skimage import io
import numpy as np

image = io.imread('Diffusion_Testing\BigAImage.png')

viewer = napari.Viewer()
viewer.add_image(image, name='Base Image')

shapes_layer = viewer.add_shapes(name='Mask', shape_type='polygon', edge_color='red')
napari.run()

masks = shapes_layer.data  
print("Annotated shapes:", masks)
