
## Preparation

Download alpaca code base

```
git clone https://github.com/tatsu-lab/stanford_alpaca.git
```

Install nightly transformer packages
> Note: LLama support has been merged into master but have not been released yet, that's why we need to install nightly version for testing.

```
git clone https://github.com/huggingface/transformers.git
cd transformers
pip3 install -e .
pip3 list | grep transformers
transformers             4.28.0.dev0  /root/transformers
```


Since we plan to use `transformers`, we need to covert weights to hugging face format. 
```
$ wget https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/llama/convert_llama_weights_to_hf.py

$ pip install accelerate

$ python3  convert_llama_weights_to_hf.py --input_dir $HOME/models/ --model_size 7B --output_dir $HOME/models/llama_7B
Fetching all parameters from the checkpoint at /root/models/7B.
Loading the checkpoint in a Llama model.
Loading checkpoint shards: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████| 33/33 [00:06<00:00,  5.41it/s]
Saving in the Transformers format.
Fetching the tokenizer from /root/models/tokenizer.model.

$ root@edcc86f8c8f4:~# tree --du -h /$HOME/models/llama_7B/
/root/models/llama_7B/
├── [ 472]  config.json
├── [ 137]  generation_config.json
├── [9.3G]  pytorch_model-00001-of-00002.bin
├── [3.3G]  pytorch_model-00002-of-00002.bin
├── [ 26K]  pytorch_model.bin.index.json
├── [   2]  special_tokens_map.json
├── [488K]  tokenizer.model
└── [ 141]  tokenizer_config.json

```

## 7B transformer Model format

```
# config.json
{
  "architectures": [
    "LlamaForCausalLM"
  ],
  "bos_token_id": 1,
  "eos_token_id": 2,
  "hidden_act": "silu",
  "hidden_size": 4096,
  "initializer_range": 0.02,
  "intermediate_size": 11008,
  "model_type": "llama",
  "num_attention_heads": 32,
  "num_hidden_layers": 32,
  "pad_token_id": 0,
  "rms_norm_eps": 1e-06,
  "tie_word_embeddings": false,
  "torch_dtype": "float16",
  "transformers_version": "4.28.0.dev0",
  "use_cache": true,
  "vocab_size": 32000
}

# generation_config.json
{
  "_from_model_config": true,
  "bos_token_id": 1,
  "eos_token_id": 2,
  "pad_token_id": 0,
  "transformers_version": "4.28.0.dev0"
}

# pytorch_model.bin.index.json
# it's too long and I skip it

# special_tokens_map.json
{}

# tokenizer_config.json
{"bos_token": "", "eos_token": "", "model_max_length": 1000000000000000019884624838656, "tokenizer_class": "LlamaTokenizer", "unk_token": ""}

# tokenizer.model
# two files are exact same 
diff ~/models/llama_7B/tokenizer.model  ~/models/tokenizer.model

```


## Fine tune training

```
pip3 install -r requirements.txt

torchrun --nproc_per_node=4 --master_port=3192 train.py \
    --model_name_or_path /root/models/llama_7B \
    --data_path ./alpaca_data.json \
    --bf16 True \
    --output_dir ./output \
    --num_train_epochs 1 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 8 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 2000 \
    --save_total_limit 1 \
    --learning_rate 2e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --fsdp "full_shard auto_wrap" \
    --fsdp_transformer_layer_cls_to_wrap 'LlamaDecoderLayer' \
    --tf32 True
```

warning 1: fsdp_transformer_layer_cls_to_wrap is deprecated
```
OSError: /root/models/ does not appear to have a file named config.json. Checkout 'https://huggingface.co//root/models//None' for available files.
/usr/local/lib/python3.10/dist-packages/transformers/training_args.py:1356: FutureWarning: using `--fsdp_transformer_layer_cls_to_wrap` is deprecated. Use fsdp_config instead
```

problem 1: 

```
root@5d83a2b86756:~/stanford_alpaca# pip3 list transformers | grep transformers
transformers             4.27.2

[notice] A new release of pip is available: 23.0 -> 23.0.1
[notice] To update, run: python -m pip install --upgrade pip

root@5d83a2b86756:~/stanford_alpaca# python3  convert_llama_weights_to_hf.py --input_dir /root/models/ --model_size 7B --output_dir /root/models/llama_7B
Traceback (most recent call last):
  File "/root/stanford_alpaca/convert_llama_weights_to_hf.py", line 23, in <module>
    from transformers import LlamaConfig, LlamaForCausalLM
```
> Note: 4.27.2 doesn't have the Llama changes, need to install from master. 


problem2: accelerate package is missing

```
root@5d83a2b86756:~# python3  convert_llama_weights_to_hf.py --input_dir /root/models/ --model_size 7B --output_dir /root/models/llama_7B
Fetching all parameters from the checkpoint at /root/models/7B.
Loading the checkpoint in a Llama model.
Traceback (most recent call last):
  File "/root/convert_llama_weights_to_hf.py", line 279, in <module>
    main()
  File "/root/convert_llama_weights_to_hf.py", line 267, in main
    write_model(
  File "/root/convert_llama_weights_to_hf.py", line 225, in write_model
    model = LlamaForCausalLM.from_pretrained(tmp_model_path, torch_dtype=torch.float16, low_cpu_mem_usage=True)
  File "/root/transformers/src/transformers/modeling_utils.py", line 2114, in from_pretrained
    raise ImportError(
ImportError: Using `low_cpu_mem_usage=True` or a `device_map` requires Accelerate: `pip install accelerate`
```

problem3: Try changing fsdp_transformer_layer_cls_to_wrap to LlamaDecoderLayer

```
root@5d83a2b86756:~/stanford_alpaca# torchrun --nproc_per_node=4 --master_port=3192 train.py \
>     --model_name_or_path /root/models/llama_7B \
>     --data_path ./alpaca_data.json \
>     --bf16 True \
>     --output_dir ./output \
>     --num_train_epochs 1 \
>     --per_device_train_batch_size 4 \
>     --per_device_eval_batch_size 4 \
>     --gradient_accumulation_steps 8 \
>     --evaluation_strategy "no" \
>     --save_strategy "steps" \
>     --save_steps 2000 \
>     --save_total_limit 1 \
>     --learning_rate 2e-5 \
>     --weight_decay 0. \
>     --warmup_ratio 0.03 \
>     --lr_scheduler_type "cosine" \
>     --logging_steps 1 \
>     --fsdp "full_shard auto_wrap" \
>     --fsdp_transformer_layer_cls_to_wrap 'LLaMADecoderLayer' \
>     --tf32 True
WARNING:torch.distributed.run:
*****************************************
Setting OMP_NUM_THREADS environment variable for each process to be 1 in default, to avoid your system being overloaded, please further tune the variable for optimal performance in your application as needed.
*****************************************
/root/transformers/src/transformers/training_args.py:1356: FutureWarning: using `--fsdp_transformer_layer_cls_to_wrap` is deprecated. Use fsdp_config instead
  warnings.warn(
/root/transformers/src/transformers/training_args.py:1356: FutureWarning: using `--fsdp_transformer_layer_cls_to_wrap` is deprecated. Use fsdp_config instead
  warnings.warn(
/root/transformers/src/transformers/training_args.py:1356: FutureWarning: using `--fsdp_transformer_layer_cls_to_wrap` is deprecated. Use fsdp_config instead
  warnings.warn(
/root/transformers/src/transformers/training_args.py:1356: FutureWarning: using `--fsdp_transformer_layer_cls_to_wrap` is deprecated. Use fsdp_config instead
  warnings.warn(
Loading checkpoint shards: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:08<00:00,  4.23s/it]
Using pad_token, but it is not set yet.
Loading checkpoint shards: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:09<00:00,  4.68s/it]
Loading checkpoint shards: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:09<00:00,  4.72s/it]
Using pad_token, but it is not set yet.
Using pad_token, but it is not set yet.
WARNING:root:Loading data...
WARNING:root:Formatting inputs...
WARNING:root:Tokenizing inputs... This may take some time...
WARNING:root:Loading data...
WARNING:root:Formatting inputs...
WARNING:root:Tokenizing inputs... This may take some time...
WARNING:root:Loading data...
WARNING:root:Formatting inputs...
WARNING:root:Tokenizing inputs... This may take some time...
Loading checkpoint shards: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:17<00:00,  8.82s/it]
Using pad_token, but it is not set yet.
WARNING:root:Loading data...
WARNING:root:Formatting inputs...
WARNING:root:Tokenizing inputs... This may take some time...
Traceback (most recent call last):
  File "/root/stanford_alpaca/train.py", line 231, in <module>
    train()
  File "/root/stanford_alpaca/train.py", line 225, in train
    trainer.train()
  File "/root/transformers/src/transformers/trainer.py", line 1636, in train
    return inner_training_loop(
  File "/root/transformers/src/transformers/trainer.py", line 1723, in _inner_training_loop
    model = self._wrap_model(self.model_wrapped)
  File "/root/transformers/src/transformers/trainer.py", line 1443, in _wrap_model
    raise Exception("Could not find the transformer layer class to wrap in the model.")
Exception: Could not find the transformer layer class to wrap in the model.
Traceback (most recent call last):
  File "/root/stanford_alpaca/train.py", line 231, in <module>
    train()
  File "/root/stanford_alpaca/train.py", line 225, in train
    trainer.train()
  File "/root/transformers/src/transformers/trainer.py", line 1636, in train
    return inner_training_loop(
  File "/root/transformers/src/transformers/trainer.py", line 1723, in _inner_training_loop
    model = self._wrap_model(self.model_wrapped)
  File "/root/transformers/src/transformers/trainer.py", line 1443, in _wrap_model
    raise Exception("Could not find the transformer layer class to wrap in the model.")
Exception: Could not find the transformer layer class to wrap in the model.
Traceback (most recent call last):
  File "/root/stanford_alpaca/train.py", line 231, in <module>
    train()
  File "/root/stanford_alpaca/train.py", line 225, in train
    trainer.train()
  File "/root/transformers/src/transformers/trainer.py", line 1636, in train
    return inner_training_loop(
  File "/root/transformers/src/transformers/trainer.py", line 1723, in _inner_training_loop
    model = self._wrap_model(self.model_wrapped)
  File "/root/transformers/src/transformers/trainer.py", line 1443, in _wrap_model
    raise Exception("Could not find the transformer layer class to wrap in the model.")
Exception: Could not find the transformer layer class to wrap in the model.
WARNING:torch.distributed.elastic.multiprocessing.api:Sending process 5933 closing signal SIGTERM
ERROR:torch.distributed.elastic.multiprocessing.api:failed (exitcode: 1) local_rank: 0 (pid: 5930) of binary: /usr/bin/python
Traceback (most recent call last):
  File "/usr/local/bin/torchrun", line 8, in <module>
    sys.exit(main())
  File "/usr/local/lib/python3.10/dist-packages/torch/distributed/elastic/multiprocessing/errors/__init__.py", line 346, in wrapper
    return f(*args, **kwargs)
  File "/usr/local/lib/python3.10/dist-packages/torch/distributed/run.py", line 762, in main
    run(args)
  File "/usr/local/lib/python3.10/dist-packages/torch/distributed/run.py", line 753, in run
    elastic_launch(
  File "/usr/local/lib/python3.10/dist-packages/torch/distributed/launcher/api.py", line 132, in __call__
    return launch_agent(self._config, self._entrypoint, list(args))
  File "/usr/local/lib/python3.10/dist-packages/torch/distributed/launcher/api.py", line 246, in launch_agent
    raise ChildFailedError(
torch.distributed.elastic.multiprocessing.errors.ChildFailedError:
============================================================
train.py FAILED
------------------------------------------------------------
Failures:
[1]:
  time      : 2023-03-21_05:15:27
  host      : 5d83a2b86756
  rank      : 1 (local_rank: 1)
  exitcode  : 1 (pid: 5931)
  error_file: <N/A>
  traceback : To enable traceback see: https://pytorch.org/docs/stable/elastic/errors.html
[2]:
  time      : 2023-03-21_05:15:27
  host      : 5d83a2b86756
  rank      : 2 (local_rank: 2)
  exitcode  : 1 (pid: 5932)
  error_file: <N/A>
  traceback : To enable traceback see: https://pytorch.org/docs/stable/elastic/errors.html
------------------------------------------------------------
Root Cause (first observed failure):
[0]:
  time      : 2023-03-21_05:15:27
  host      : 5d83a2b86756
  rank      : 0 (local_rank: 0)
  exitcode  : 1 (pid: 5930)
  error_file: <N/A>
  traceback : To enable traceback see: https://pytorch.org/docs/stable/elastic/errors.html
============================================================
```
https://github.com/tatsu-lab/stanford_alpaca/issues/58#issuecomment-1472042086


problem 4: seems there's no progress after I choose not to log the process. https://github.com/tatsu-lab/stanford_alpaca/issues/113
```
wandb: You chose "Don't visualize my results"
wandb: Tracking run with wandb version 0.14.0
wandb: W&B syncing is set to `offline` in this directory.
wandb: Run `wandb online` or set WANDB_MODE=online to enable cloud syncing.
  0%|      | 0/406 [00:00<?, ?it/s]/usr/local/lib/python3.10/dist-packages/torch/distributed/distributed_c10d.py:2387: UserWarning: torch.distributed._all_gather_base is a private function and will be deprecated. Please use torch.distributed.all_gather_into_tensor instead.
  warnings.warn(
```

```
echo 'export WANDB_PROJECT=alpaca' >> ~/.bashrc 
source ~/.bashrc
```

```
root@c35059eec1c7:~/stanford_alpaca# torchrun --nproc_per_node=4 --master_port=3192 train.py \
>     --model_name_or_path /root/llama-7b-hf \
>     --data_path ./alpaca_data.json \
>     --bf16 True \
>     --output_dir ./output \
>     --num_train_epochs 1 \
>     --per_device_train_batch_size 4 \
>     --per_device_eval_batch_size 4 \
>     --gradient_accumulation_steps 8 \
>     --evaluation_strategy "no" \
>     --save_strategy "steps" \
>     --save_steps 2000 \
>     --save_total_limit 1 \
>     --learning_rate 2e-5 \
>     --weight_decay 0. \
>     --warmup_ratio 0.03 \
>     --lr_scheduler_type "cosine" \
>     --logging_steps 1 \
>     --fsdp "full_shard auto_wrap" \
>     --fsdp_transformer_layer_cls_to_wrap 'LlamaDecoderLayer' \
>     --tf32 True
WARNING:torch.distributed.run:
*****************************************
Setting OMP_NUM_THREADS environment variable for each process to be 1 in default, to avoid your system being overloaded, please further tune the variable for optimal performance in your application as needed.
*****************************************

/usr/local/lib/python3.10/dist-packages/transformers/training_args.py:1356: FutureWarning: using `--fsdp_transformer_layer_cls_to_wrap` is deprecated. Use fsdp_config instead
  warnings.warn(
/usr/local/lib/python3.10/dist-packages/transformers/training_args.py:1356: FutureWarning: using `--fsdp_transformer_layer_cls_to_wrap` is deprecated. Use fsdp_config instead
  warnings.warn(
/usr/local/lib/python3.10/dist-packages/transformers/training_args.py:1356: FutureWarning: using `--fsdp_transformer_layer_cls_to_wrap` is deprecated. Use fsdp_config instead
  warnings.warn(
/usr/local/lib/python3.10/dist-packages/transformers/training_args.py:1356: FutureWarning: using `--fsdp_transformer_layer_cls_to_wrap` is deprecated. Use fsdp_config instead
  warnings.warn(
Loading checkpoint shards: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:10<00:00,  5.04s/it]
Using pad_token, but it is not set yet.
Loading checkpoint shards: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:12<00:00,  6.06s/it]
Loading checkpoint shards: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:12<00:00,  6.24s/it]
Using pad_token, but it is not set yet.
Using pad_token, but it is not set yet.
WARNING:root:Loading data...
WARNING:root:Formatting inputs...
WARNING:root:Tokenizing inputs... This may take some time...
WARNING:root:Loading data...
WARNING:root:Formatting inputs...
WARNING:root:Tokenizing inputs... This may take some time...
WARNING:root:Loading data...
WARNING:root:Formatting inputs...
WARNING:root:Tokenizing inputs... This may take some time...
Loading checkpoint shards: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:22<00:00, 11.29s/it]
Using pad_token, but it is not set yet.
WARNING:root:Loading data...
WARNING:root:Formatting inputs...
WARNING:root:Tokenizing inputs... This may take some time...
/usr/local/lib/python3.10/dist-packages/torch/distributed/distributed_c10d.py:2387: UserWarning: torch.distributed._all_gather_base is a private function and will be deprecated. Please use torch.distributed.all_gather_into_tensor instead.
  warnings.warn(
/usr/local/lib/python3.10/dist-packages/torch/distributed/distributed_c10d.py:2387: UserWarning: torch.distributed._all_gather_base is a private function and will be deprecated. Please use torch.distributed.all_gather_into_tensor instead.
  warnings.warn(
wandb: Currently logged in as: jeffwan. Use `wandb login --relogin` to force relogin
wandb: Tracking run with wandb version 0.14.0
wandb: Run data is saved locally in /root/stanford_alpaca/wandb/run-20230328_185005-ia7vez3w
wandb: Run `wandb offline` to turn off syncing.
wandb: Syncing run vocal-flower-2
wandb: ⭐️ View project at https://wandb.ai/jeffwan/alpaca
wandb: 🚀 View run at https://wandb.ai/jeffwan/alpaca/runs/ia7vez3w
  0%|                                                                                                                                                                                                       | 0/406 [00:00<?, ?it/s]/usr/local/lib/python3.10/dist-packages/torch/distributed/distributed_c10d.py:2387: UserWarning: torch.distributed._all_gather_base is a private function and will be deprecated. Please use torch.distributed.all_gather_into_tensor instead.
  warnings.warn(
/usr/local/lib/python3.10/dist-packages/torch/distributed/distributed_c10d.py:2387: UserWarning: torch.distributed._all_gather_base is a private function and will be deprecated. Please use torch.distributed.all_gather_into_tensor instead.
  warnings.warn(
/usr/local/lib/python3.10/dist-packages/torch/distributed/distributed_c10d.py:2849: UserWarning: torch.distributed._reduce_scatter_base is a private function and will be deprecated. Please use torch.distributed.reduce_scatter_tensor instead.
  warnings.warn(
/usr/local/lib/python3.10/dist-packages/torch/distributed/distributed_c10d.py:2849: UserWarning: torch.distributed._reduce_scatter_base is a private function and will be deprecated. Please use torch.distributed.reduce_scatter_tensor instead.
  warnings.warn(
/usr/local/lib/python3.10/dist-packages/torch/distributed/distributed_c10d.py:2849: UserWarning: torch.distributed._reduce_scatter_base is a private function and will be deprecated. Please use torch.distributed.reduce_scatter_tensor instead.
  warnings.warn(
/usr/local/lib/python3.10/dist-packages/torch/distributed/distributed_c10d.py:2849: UserWarning: torch.distributed._reduce_scatter_base is a private function and will be deprecated. Please use torch.distributed.reduce_scatter_tensor instead.
  warnings.warn(
{'loss': 1.5039, 'learning_rate': 1.5384615384615387e-06, 'epoch': 0.0}
{'loss': 1.5785, 'learning_rate': 3.0769230769230774e-06, 'epoch': 0.0}
{'loss': 1.2977, 'learning_rate': 4.615384615384616e-06, 'epoch': 0.01}
{'loss': 1.1524, 'learning_rate': 6.153846153846155e-06, 'epoch': 0.01}
{'loss': 1.2287, 'learning_rate': 7.692307692307694e-06, 'epoch': 0.01}
  1%|██▎                                                                                                                                                                                          | 5/406 [01:48<2:16:05, 20.36s/it]
```



## Lora

```
git clone https://github.com/tloen/alpaca-lora.git

# Note: this will replace the transformer we installed.
pip3 install -r requirements.txt
```

use local model instead, do not use `decapoda-research/llama-7b-hf` from instructions.
```
python finetune.py \
    --base_model '/root/models/llama_7B/' \
    --data_path './alpaca_data_cleaned.json' \
    --output_dir './lora-alpaca'
```


I notice it's pretty slow and gpu memory is less being used than expected. We should definitely tune the fine tune parameters.
```
root@edcc86f8c8f4:~/alpaca-lora# python finetune.py \
>     --base_model '/root/models/llama_7B/' \
>     --data_path './alpaca_data_cleaned.json' \
>     --output_dir './lora-alpaca'

===================================BUG REPORT===================================
Welcome to bitsandbytes. For bug reports, please submit your error trace to: https://github.com/TimDettmers/bitsandbytes/issues
================================================================================
CUDA_SETUP: WARNING! libcudart.so not found in any environmental path. Searching /usr/local/cuda/lib64...
CUDA SETUP: CUDA runtime path found: /usr/local/cuda/lib64/libcudart.so
CUDA SETUP: Highest compute capability among GPUs detected: 8.0
CUDA SETUP: Detected CUDA version 116
CUDA SETUP: Loading binary /usr/local/lib/python3.10/dist-packages/bitsandbytes/libbitsandbytes_cuda116.so...
Training Alpaca-LoRA model with params:
base_model: /root/models/llama_7B/
data_path: ./alpaca_data_cleaned.json
output_dir: ./lora-alpaca
batch_size: 128
micro_batch_size: 4
num_epochs: 3
learning_rate: 0.0003
cutoff_len: 256
val_set_size: 2000
lora_r: 8
lora_alpha: 16
lora_dropout: 0.05
lora_target_modules: ['q_proj', 'v_proj']
train_on_inputs: True
group_by_length: False
resume_from_checkpoint: None

Overriding torch_dtype=None with `torch_dtype=torch.float16` due to requirements of `bitsandbytes` to enable model loading in mixed int8. Either pass torch_dtype=torch.float16 or don't pass this argument at all to remove this warning.
Loading checkpoint shards: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:11<00:00,  5.85s/it]
Downloading and preparing dataset json/default to /root/.cache/huggingface/datasets/json/default-c0afeca19023df37/0.0.0/0f7e3662623656454fcd2b650f34e886a7db4b9104504885bd462096cc7a9f51...
Downloading data files: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 1/1 [00:00<00:00, 5637.51it/s]
Extracting data files: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 1/1 [00:00<00:00, 1572.08it/s]
Dataset json downloaded and prepared to /root/.cache/huggingface/datasets/json/default-c0afeca19023df37/0.0.0/0f7e3662623656454fcd2b650f34e886a7db4b9104504885bd462096cc7a9f51. Subsequent calls will reuse this data.
100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 1/1 [00:00<00:00, 522.46it/s]
trainable params: 4194304 || all params: 6742609920 || trainable%: 0.06220594176090199
/usr/local/lib/python3.10/dist-packages/transformers/optimization.py:391: FutureWarning: This implementation of AdamW is deprecated and will be removed in a future version. Use the PyTorch implementation torch.optim.AdamW instead, or set `no_deprecation_warning=True` to disable this warning
  warnings.warn(
wandb: (1) Create a W&B account
wandb: (2) Use an existing W&B account
wandb: (3) Don't visualize my results
wandb: Enter your choice: 3
wandb: You chose "Don't visualize my results"
wandb: Tracking run with wandb version 0.14.0
wandb: W&B syncing is set to `offline` in this directory.
wandb: Run `wandb online` or set WANDB_MODE=online to enable cloud syncing.
  1%|█▎                                                                                                                                                                                                               | 7/1170 [02:47<7:38:10, 23.64s/it]


root@edcc86f8c8f4:~# nvidia-smi
Mon Mar 27 06:55:52 2023
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 515.65.01    Driver Version: 515.65.01    CUDA Version: 11.7     |
|-------------------------------+----------------------+----------------------+
| GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |
|                               |                      |               MIG M. |
|===============================+======================+======================|
|   0  NVIDIA A100 80G...  On   | 00000000:06:00.0 Off |                    0 |
| N/A   50C    P0   167W / 300W |   9439MiB / 81920MiB |     63%      Default |
|                               |                      |             Disabled |
+-------------------------------+----------------------+----------------------+

+-----------------------------------------------------------------------------+
| Processes:                                                                  |
|  GPU   GI   CI        PID   Type   Process name                  GPU Memory |
|        ID   ID                                                   Usage      |
|=============================================================================|
+-----------------------------------------------------------------------------+
```

tune parameters
```
python finetune.py \
    --base_model '/root/models/llama_7B/' \
    --data_path './alpaca_data_cleaned.json' \
    --output_dir './lora-alpaca' \
    --batch_size 512 \
    --micro_batch_size 16 \
    --num_epochs 3 \
    --learning_rate 1e-4 \
    --cutoff_len 512 \
    --val_set_size 2000 \
    --lora_r 8 \
    --lora_alpha 16 \
    --lora_dropout 0.05 \
    --lora_target_modules '[q_proj,v_proj]' \
    --train_on_inputs \
    --group_by_length
```

```
root@edcc86f8c8f4:~# nvidia-smi
Mon Mar 27 07:05:50 2023
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 515.65.01    Driver Version: 515.65.01    CUDA Version: 11.7     |
|-------------------------------+----------------------+----------------------+
| GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |
|                               |                      |               MIG M. |
|===============================+======================+======================|
|   0  NVIDIA A100 80G...  On   | 00000000:06:00.0 Off |                    0 |
| N/A   62C    P0   257W / 300W |  15485MiB / 81920MiB |     90%      Default |
|                               |                      |             Disabled |
+-------------------------------+----------------------+----------------------+

+-----------------------------------------------------------------------------+
| Processes:                                                                  |
|  GPU   GI   CI        PID   Type   Process name                  GPU Memory |
|        ID   ID                                                   Usage      |
|=============================================================================|
+-----------------------------------------------------------------------------+
root@edcc86f8c8f4:~#
```

- Problem 1: assert failed in finetune code.

After I move to another GPU machine, finetune code doesn't work and I notice there's no update at that moment. I try to run `transformers._import_structure["models.llama"]` but can not find `LlamaTokenizer`. issue created to track the problem.

```
ubuntu@192-9-155-93:~/alpaca-lora$ python3 finetune.py  --base_model '/home/ubuntu/llama_7B/'  --data_path './alpaca_data_cleaned.json' --output_dir './lora-alpaca'
/home/ubuntu/.local/lib/python3.8/site-packages/pandas/core/computation/expressions.py:20: UserWarning: Pandas requires version '2.7.3' or newer of 'numexpr' (version '2.7.1' currently installed).
  from pandas.core.computation.check import NUMEXPR_INSTALLED
Traceback (most recent call last):
  File "finetune.py", line 17, in <module>
    assert (
AssertionError: LLaMA is now in HuggingFace's main branch.
```

> Note: Seems I can not reproduce it now. It does print `LlamaTokenizer`

```
>>> transformers._import_structure["models.llama"]
['LLAMA_PRETRAINED_CONFIG_ARCHIVE_MAP', 'LlamaConfig', 'LlamaTokenizer', 'LlamaForCausalLM', 'LlamaForSequenceClassification', 'LlamaModel', 'LlamaPreTrainedModel']
```


- Problem 2: undefined symbol: cget_col_row_stats

Find some reference https://github.com/tloen/alpaca-lora/issues/46 and https://github.com/TimDettmers/bitsandbytes/issues/156#issuecomment-1474056975. 

```
Traceback (most recent call last):
  File "finetune.py", line 259, in <module>
    fire.Fire(train)
  File "/home/ubuntu/.local/lib/python3.8/site-packages/fire/core.py", line 141, in Fire
    component_trace = _Fire(component, args, parsed_flag_args, context, name)
  File "/home/ubuntu/.local/lib/python3.8/site-packages/fire/core.py", line 475, in _Fire
    component, remaining_args = _CallAndUpdateTrace(
  File "/home/ubuntu/.local/lib/python3.8/site-packages/fire/core.py", line 691, in _CallAndUpdateTrace
    component = fn(*varargs, **kwargs)
  File "finetune.py", line 84, in train
    model = LlamaForCausalLM.from_pretrained(
  File "/home/ubuntu/.local/lib/python3.8/site-packages/transformers/modeling_utils.py", line 2656, in from_pretrained
    ) = cls._load_pretrained_model(
  File "/home/ubuntu/.local/lib/python3.8/site-packages/transformers/modeling_utils.py", line 2979, in _load_pretrained_model
    new_error_msgs, offload_index, state_dict_index = _load_state_dict_into_meta_model(
  File "/home/ubuntu/.local/lib/python3.8/site-packages/transformers/modeling_utils.py", line 673, in _load_state_dict_into_meta_model
    set_module_8bit_tensor_to_device(model, param_name, param_device, value=param)
  File "/home/ubuntu/.local/lib/python3.8/site-packages/transformers/utils/bitsandbytes.py", line 70, in set_module_8bit_tensor_to_device
    new_value = bnb.nn.Int8Params(new_value, requires_grad=False, has_fp16_weights=has_fp16_weights).to(device)
  File "/home/ubuntu/.local/lib/python3.8/site-packages/bitsandbytes/nn/modules.py", line 196, in to
    return self.cuda(device)
  File "/home/ubuntu/.local/lib/python3.8/site-packages/bitsandbytes/nn/modules.py", line 160, in cuda
    CB, CBt, SCB, SCBt, coo_tensorB = bnb.functional.double_quant(B)
  File "/home/ubuntu/.local/lib/python3.8/site-packages/bitsandbytes/functional.py", line 1616, in double_quant
    row_stats, col_stats, nnz_row_ptr = get_colrow_absmax(
  File "/home/ubuntu/.local/lib/python3.8/site-packages/bitsandbytes/functional.py", line 1505, in get_colrow_absmax
    lib.cget_col_row_stats(ptrA, ptrRowStats, ptrColStats, ptrNnzrows, ct.c_float(threshold), rows, cols)
  File "/usr/lib/python3.8/ctypes/__init__.py", line 386, in __getattr__
    func = self.__getitem__(name)
  File "/usr/lib/python3.8/ctypes/__init__.py", line 391, in __getitem__
    func = self._FuncPtr((name_or_ordinal, self))
AttributeError: /home/ubuntu/.local/lib/python3.8/site-packages/bitsandbytes/libbitsandbytes_cpu.so: undefined symbol: cget_col_row_stats

```

code fix
```
ubuntu@192-9-155-93:~/alpaca-lora$ cp /home/ubuntu/.local/lib/python3.8/site-packages/bitsandbytes/libbitsandbytes_cuda117.so /home/ubuntu/.local/lib/python3.8/site-packages/bitsandbytes/libbitsandbytes_cpu.so
```

- Problem 3: OOM

In order to fast finetune the model, I use global batch 256 and micro batch 64. At the begging, it's already > 20GB on A10 machine, later on it's OOM. 

```
trainable params: 4194304 || all params: 6742609920 || trainable%: 0.06220594176090199
 16%|█▋        | 64/389 [33:35<2:51:47, 31.72s/it]

 17%|█▋        | 67/389 [35:07<2:48:02, 31.31s/it]{'loss': 2.2668, 'learning_rate': 2.6999999999999996e-05, 'epoch': 0.03}
{'loss': 2.2102, 'learning_rate': 5.6999999999999996e-05, 'epoch': 0.05}
{'loss': 2.0028, 'learning_rate': 8.699999999999999e-05, 'epoch': 0.08}
{'loss': 1.5893, 'learning_rate': 0.000117, 'epoch': 0.1}
{'loss': 1.2645, 'learning_rate': 0.000147, 'epoch': 0.13}
{'loss': 1.1417, 'learning_rate': 0.00017699999999999997, 'epoch': 0.15}
Traceback (most recent call last):
  File "finetune.py", line 259, in <module>
    fire.Fire(train)
  File "/home/ubuntu/.local/lib/python3.8/site-packages/fire/core.py", line 141, in Fire
    component_trace = _Fire(component, args, parsed_flag_args, context, name)
  File "/home/ubuntu/.local/lib/python3.8/site-packages/fire/core.py", line 475, in _Fire
    component, remaining_args = _CallAndUpdateTrace(
  File "/home/ubuntu/.local/lib/python3.8/site-packages/fire/core.py", line 691, in _CallAndUpdateTrace
    component = fn(*varargs, **kwargs)
  File "finetune.py", line 226, in train
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
  File "/home/ubuntu/.local/lib/python3.8/site-packages/transformers/trainer.py", line 1644, in train
    return inner_training_loop(
  File "/home/ubuntu/.local/lib/python3.8/site-packages/transformers/trainer.py", line 1911, in _inner_training_loop
    tr_loss_step = self.training_step(model, inputs)
  File "/home/ubuntu/.local/lib/python3.8/site-packages/transformers/trainer.py", line 2657, in training_step
    loss = self.compute_loss(model, inputs)
  File "/home/ubuntu/.local/lib/python3.8/site-packages/transformers/trainer.py", line 2689, in compute_loss
    outputs = model(**inputs)
  File "/home/ubuntu/.local/lib/python3.8/site-packages/torch/nn/modules/module.py", line 1501, in _call_impl
    return forward_call(*args, **kwargs)
  File "/home/ubuntu/.local/lib/python3.8/site-packages/peft/peft_model.py", line 529, in forward
    return self.base_model(
  File "/home/ubuntu/.local/lib/python3.8/site-packages/torch/nn/modules/module.py", line 1501, in _call_impl
    return forward_call(*args, **kwargs)
  File "/home/ubuntu/.local/lib/python3.8/site-packages/accelerate/hooks.py", line 165, in new_forward
    output = old_forward(*args, **kwargs)
  File "/home/ubuntu/.local/lib/python3.8/site-packages/transformers/models/llama/modeling_llama.py", line 731, in forward
    loss = loss_fct(shift_logits, shift_labels)
  File "/home/ubuntu/.local/lib/python3.8/site-packages/torch/nn/modules/module.py", line 1501, in _call_impl
    return forward_call(*args, **kwargs)
  File "/home/ubuntu/.local/lib/python3.8/site-packages/torch/nn/modules/loss.py", line 1174, in forward
    return F.cross_entropy(input, target, weight=self.weight,
  File "/home/ubuntu/.local/lib/python3.8/site-packages/torch/nn/functional.py", line 3029, in cross_entropy
    return torch._C._nn.cross_entropy_loss(input, target, weight, _Reduction.get_enum(reduction), ignore_index, label_smoothing)
torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.95 GiB (GPU 0; 22.06 GiB total capacity; 15.54 GiB already allocated; 570.44 MiB free; 20.39 GiB reserved in total by PyTorch) If reserved memory is >> allocated memory try setting max_split_size_mb to avoid fragmentation.  See documentation for Memory Management and PYTORCH_CUDA_ALLOC_CONF
 17%|█▋        | 67/389 [35:28<2:50:30, 31.77s/it]
```

#### Lora UI

```

ubuntu@192-9-155-93:~/alpaca-lora$  python generate.py --load_8bit --base_model '/home/ubuntu/models/llama_7B/' --lora_weights 'tloen/alpaca-lora-7b'
/home/ubuntu/.local/lib/python3.8/site-packages/pandas/core/computation/expressions.py:20: UserWarning: Pandas requires version '2.7.3' or newer of 'numexpr' (version '2.7.1' currently installed).
  from pandas.core.computation.check import NUMEXPR_INSTALLED
2023-03-27 21:14:01.077459: I tensorflow/core/util/util.cc:169] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
--------------------------------------------------------------------------
WARNING: No preset parameters were found for the device that Open MPI
detected:

  Local host:            192-9-155-93
  Device name:           mlx5_0
  Device vendor ID:      0x02c9
  Device vendor part ID: 4126

Default device parameters will be used, which may result in lower
performance.  You can edit any of the files specified by the
btl_openib_device_param_files MCA parameter to set values for your
device.

NOTE: You can turn off this warning by setting the MCA parameter
      btl_openib_warn_no_device_params_found to 0.
--------------------------------------------------------------------------
--------------------------------------------------------------------------
No OpenFabrics connection schemes reported that they were able to be
used on a specific port.  As such, the openib BTL (OpenFabrics
support) will be disabled for this port.

  Local host:           192-9-155-93
  Local device:         mlx5_0
  Local port:           1
  CPCs attempted:       udcm
--------------------------------------------------------------------------

===================================BUG REPORT===================================
Welcome to bitsandbytes. For bug reports, please submit your error trace to: https://github.com/TimDettmers/bitsandbytes/issues
================================================================================
CUDA_SETUP: WARNING! libcudart.so not found in any environmental path. Searching /usr/local/cuda/lib64...
/home/ubuntu/.local/lib/python3.8/site-packages/bitsandbytes/cuda_setup/main.py:136: UserWarning: WARNING: The following directories listed in your path were found to be non-existent: {PosixPath('/usr/local/cuda/lib64')}
  warn(msg)
/home/ubuntu/.local/lib/python3.8/site-packages/bitsandbytes/cuda_setup/main.py:136: UserWarning: WARNING: No libcudart.so found! Install CUDA or the cudatoolkit package (anaconda)!
  warn(msg)
CUDA SETUP: Highest compute capability among GPUs detected: 8.6
CUDA SETUP: Detected CUDA version 117
CUDA SETUP: Loading binary /home/ubuntu/.local/lib/python3.8/site-packages/bitsandbytes/libbitsandbytes_cpu.so...
Loading checkpoint shards: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:07<00:00,  3.98s/it]
Downloading (…)/adapter_config.json: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 370/370 [00:00<00:00, 86.8kB/s]
Downloading adapter_model.bin: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 16.8M/16.8M [00:00<00:00, 101MB/s]
/home/ubuntu/.local/lib/python3.8/site-packages/gradio/inputs.py:27: UserWarning: Usage of gradio.inputs is deprecated, and will not be supported in the future, please import your component from gradio.components
  warnings.warn(
/home/ubuntu/.local/lib/python3.8/site-packages/gradio/deprecation.py:40: UserWarning: `optional` parameter is deprecated, and it has no effect
  warnings.warn(value)
/home/ubuntu/.local/lib/python3.8/site-packages/gradio/deprecation.py:40: UserWarning: `numeric` parameter is deprecated, and it has no effect
  warnings.warn(value)
Running on local URL:  http://127.0.0.1:7860

To create a public link, set `share=True` in `launch()`.
```

> Note: this is no way to visit it publicly. Seems it's not listening 0.0.0.0. I update code as suggest to get a public link. 

![image](https://user-images.githubusercontent.com/4739316/228083891-374bb285-c257-4f93-a54d-9b250963847c.png)

```
Running on local URL:  http://127.0.0.1:7860
Running on public URL: https://3e393531a5a0bed1a5.gradio.live

This share link expires in 72 hours. For free permanent hosting and GPU upgrades (NEW!), check out Spaces: https://huggingface.co/spaces
```


#### Lora distributed training

~~Finetune scripts can not auto detect and adapt the code to multi-GPU. It results in some errors and I document them here https://github.com/tloen/alpaca-lora/issues/188. So currently, I am still using one GPU to fine tune Lora.~~

After reviewing the original issue https://github.com/tloen/alpaca-lora/issues/191 and https://github.com/tloen/alpaca-lora/issues/191, I notice I didn't carefully tune the batch parameters. It actually works after I optimize global batch and per device batch size.

```
WORLD_SIZE=4 CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=3192 finetune.py \
    --base_model '/root/llama-7b-hf/' \
    --data_path './alpaca_data_cleaned.json' \
    --output_dir './lora-alpaca' \
    --batch_size 512 \
    --micro_batch_size 64
```



