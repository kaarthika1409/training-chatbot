from diffusers import StableDiffusionPipeline
import torch
import matplotlib.pyplot as plt
pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16)
if torch.cuda.is_available():
    pipe.to("cuda")
else:
    print("CUDA not available. Running on CPU, which might be slow.")
prompt=input("Enter the prompt:")
with torch.no_grad():
    image = pipe(prompt).images[0]
plt.imshow(image)
plt.axis('off')
plt.title(prompt)
plt.show()