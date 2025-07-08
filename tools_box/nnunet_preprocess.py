import numpy as np
from PIL import Image
import os

root = '/home/mjc/code/nnUNet/nnUNet_raw_data_base/nnUNet_preprocessed/Dataset888_CRC/val/image/'
for i in os.listdir(root):
    data = np.load(os.path.join(root,i))
    img = Image.fromarray(data[0,0,:,:].astype(np.uint8))
   
    png_file = os.path.join(root,i).replace('npy','png')
    img.save(png_file)
    print(f"保存成功：{png_file}")