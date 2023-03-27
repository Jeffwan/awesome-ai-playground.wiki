
## Preparation

Download alpaca code base,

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
wget https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/llama/convert_llama_weights_to_hf.py

$ python3  convert_llama_weights_to_hf.py --input_dir /root/models/ --model_size 7B --output_dir /root/models/llama_7B
Fetching all parameters from the checkpoint at /root/models/7B.
Loading the checkpoint in a Llama model.
Loading checkpoint shards: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████| 33/33 [00:06<00:00,  5.41it/s]
Saving in the Transformers format.
Fetching the tokenizer from /root/models/tokenizer.model.
```

```

```



```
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
    --fsdp_transformer_layer_cls_to_wrap 'LLaMADecoderLayer' \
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


I actually don't configure wandb, seems there's no progress. 
```
wandb: You chose "Don't visualize my results"
wandb: Tracking run with wandb version 0.14.0
wandb: W&B syncing is set to `offline` in this directory.
wandb: Run `wandb online` or set WANDB_MODE=online to enable cloud syncing.
  0%|      | 0/406 [00:00<?, ?it/s]/usr/local/lib/python3.10/dist-packages/torch/distributed/distributed_c10d.py:2387: UserWarning: torch.distributed._all_gather_base is a private function and will be deprecated. Please use torch.distributed.all_gather_into_tensor instead.
  warnings.warn(
```


```
root@5d83a2b86756:~/stanford_alpaca# nvidia-smi
Tue Mar 21 05:32:50 2023
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 520.56.06    Driver Version: 520.56.06    CUDA Version: 11.8     |
|-------------------------------+----------------------+----------------------+
| GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |
|                               |                      |               MIG M. |
|===============================+======================+======================|
|   0  NVIDIA A100 80G...  On   | 00000000:01:00.0 Off |                    0 |
| N/A   40C    P0    72W / 300W |  10391MiB / 81920MiB |    100%      Default |
|                               |                      |             Disabled |
+-------------------------------+----------------------+----------------------+
|   1  NVIDIA A100 80G...  On   | 00000000:23:00.0 Off |                    0 |
| N/A   41C    P0    74W / 300W |  10399MiB / 81920MiB |    100%      Default |
|                               |                      |             Disabled |
+-------------------------------+----------------------+----------------------+
|   2  NVIDIA A100 80G...  On   | 00000000:41:00.0 Off |                    0 |
| N/A   40C    P0    70W / 300W |  10399MiB / 81920MiB |    100%      Default |
|                               |                      |             Disabled |
+-------------------------------+----------------------+----------------------+
|   3  NVIDIA A100 80G...  On   | 00000000:E1:00.0 Off |                    0 |
| N/A   43C    P0    75W / 300W |  10359MiB / 81920MiB |    100%      Default |
|                               |                      |             Disabled |
+-------------------------------+----------------------+----------------------+

+-----------------------------------------------------------------------------+
| Processes:                                                                  |
|  GPU   GI   CI        PID   Type   Process name                  GPU Memory |
|        ID   ID                                                   Usage      |
|=============================================================================|
+-----------------------------------------------------------------------------+
```



