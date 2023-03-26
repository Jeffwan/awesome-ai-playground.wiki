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

![Untitled](https://s3-us-west-2.amazonaws.com/secure.notion-static.com/60d290b4-e78b-4afe-9072-34e025ae0aa4/Untitled.png)

runpods is pretty slow