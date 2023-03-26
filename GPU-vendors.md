I feel I can totally get rid of AWS now. For my AI test cases, there're definitely platforms which provides cheaper and easier access. 


## [lambda labs](https://lambdalabs.com/)
- Most of time it only have 1 * A10 GPU which is not big enough for large model inference or fine-tuning.
- Provide built-in JupyterLab which is super convenient to use. 
- default Ubuntu image
- Fast network available

## [RunPods](https://www.runpod.io/)
- More instances available. I can easily find 4*A100 or 8*V100 etc.
- Multiple image template provided, could even use stable-diffusion directly
- Network is pretty slow. Take >15 mins to download 30GiB models weights.

![runpod_slow_network](https://user-images.githubusercontent.com/4739316/227787267-b1ac8b54-9e49-472a-83c4-c6a909fee174.png)
> Note: runpod is pretty slow.