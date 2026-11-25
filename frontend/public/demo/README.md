# Demo photos

Sample photos for **Try a demo**. They come from the **FoodSeg103 test split**
(Hugging Face `EduardoPacheco/FoodSeg103`, split `validation`), so the models never trained on them.
They were picked by `backend/scripts/pick_demo_images.py`, which scored 400 test images with the
best model (DeepLabV3+, 512 px) by per-image mIoU against the ground-truth masks.

| File | Label | Test index | Foods (ground truth) | Per-image mIoU |
| --- | --- | ---: | --- | ---: |
| demo1.jpg | Steak & salad | 204 | steak, bread, lettuce | 0.97 |
| demo2.jpg | Pork & carrots | 364 | pork, carrot | 0.96 |
| demo3.jpg | Chicken & rice | 5 | chicken duck, rice | 0.94 |
| demo4.jpg | Meatloaf, mash & corn | 64 | steak, corn, potato, cilantro mint | 0.94 |
| demo5.jpg | Chicken & carrots | 8 | chicken duck, carrot | 0.96 |
| demo6.jpg | Steak, corn & muffin | 119 | cake, steak, corn | 0.96 |
| demo7.jpg | Ribs, beans & corn | 214 | soy, pork, corn | 0.95 |

FoodSeg103 images are used for research and education. Credit: Wu et al., *A Large-Scale
Benchmark for Food Image Segmentation* (ACM MM 2021).
