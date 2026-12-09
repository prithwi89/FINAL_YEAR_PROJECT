from PIL import Image
from panel_detect import find_panel, draw_box

img = Image.open("roof.jpg")          # change to your photo's filename
crop, box = find_panel(img)
print("box:", box)
if box:
    draw_box(img, box).save("check_box.png")
    crop.save("check_crop.png")