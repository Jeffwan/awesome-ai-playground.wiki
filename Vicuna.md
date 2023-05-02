## Prepare Vicuna models

```
git clone https://github.com/lm-sys/FastChat.git /tmp/FastChat && pip3 install -e /tmp/FastChat/
pip3 install protobuf==3.20.0
```


1. Prepare LLaMA

```
wget https://gist.githubusercontent.com/Jeffwan/18b2c98897aee9a8c773efeb7c71ff55/raw/15d70a694988ebfb1d2ee6374806554a8349eb58/llama-download.sh
bash llama-download.sh 7B /home/ubuntu/models

wget https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/llama/convert_llama_weights_to_hf.py
python3 convert_llama_weights_to_hf.py --input_dir ~/models --model_size 7B --output_dir llama-7b
```

2. Prepare Vicuna Delta
```
git clone https://huggingface.co/lmsys/vicuna-7b-delta-v1.1
```


3. Merge weights together and get Vicuna weights
```
python3 -m fastchat.model.apply_delta \
    --base-model-path /home/ubuntu/llama-7b \
    --delta-path /home/ubuntu/vicuna-7b-delta-v1.1 \
    --target-model-path /home/ubuntu/vicuna-7b

```

## Inference 

```
python3 -m fastchat.serve.cli --model-path ~/vicuna-7b
```


