## Prerequisite

```
sudo apt update
sudo apt install -y git vim tree make gcc git-lfs
sudo apt install -y python3 python3-pip python3-setuptools
python3 -m pip install --upgrade pip
pip install -U pip setuptools 
```

Option 1: Download model using scripts from community -> Unfortunately, by 03/26/2023, this way has been blocked due to DMCA takedown. I do find snapshots available. Use gist link instead
```
# download models
wget https://raw.githubusercontent.com/shawwn/llama-dl/main/llama.sh
wget https://gist.githubusercontent.com/Jeffwan/18b2c98897aee9a8c773efeb7c71ff55/raw/15d70a694988ebfb1d2ee6374806554a8349eb58/llama-download.sh # snapshot


# Download the 7B models and put into models folder.
MODEL_SIZE=7B TARGET_FOLDER=/home/ubuntu/models bash llama.sh
# Latest commands
bash llama-download.sh 7B /home/ubuntu/models

# model structure
ubuntu@ip-172-31-12-2:~/$ tree ~/models/
/home/ubuntu/models/
├── 7B
│   ├── checklist.chk
│   ├── consolidated.00.pth
│   └── params.json
├── tokenizer.model
└── tokenizer_checklist.chk
```

Option 2: Download copies from Hugging Face. Not sure whether these copies will be deleted or blocked in future.
```
# Download model from Hugging Face
git clone https://huggingface.co/nyanko7/LLaMA-7B

# Model structure, it's different from official folder structure, model checkpoint and tokenizer are in the same level
ubuntu@test:~/llama.cpp$ tree ../LLaMA-7B/
../LLaMA-7B/
├── README.md
├── checklist.chk
├── consolidated.00.pth
├── params.json
└── tokenizer.model
```

Option 3: Use BT download
ref: https://www.tomshardware.com/how-to/create-ai-chatbot-server-on-raspberry-pi
I have not tried it yet.

## Llama native GPU inference

```
git clone https://github.com/facebookresearch/llama

# Install dependencies
pip3 install -r requirements.txt

# Run example
python3 -m torch.distributed.run  --nproc_per_node 1 example.py --ckpt_dir /home/ubuntu/models/7B --tokenizer_path /home/ubuntu/models/tokenizer.model
```

GPU Usage metrics. 7B model can fit into one A10 card. 
```
ubuntu@129-159-44-125:~$ nvidia-smi
Fri Mar 17 21:37:32 2023
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 515.65.01    Driver Version: 515.65.01    CUDA Version: 11.7     |
|-------------------------------+----------------------+----------------------+
| GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |
|                               |                      |               MIG M. |
|===============================+======================+======================|
|   0  NVIDIA A10          On   | 00000000:06:00.0 Off |                    0 |
|  0%   50C    P0   149W / 150W |  22051MiB / 23028MiB |     99%      Default |
|                               |                      |                  N/A |
+-------------------------------+----------------------+----------------------+

+-----------------------------------------------------------------------------+
| Processes:                                                                  |
|  GPU   GI   CI        PID   Type   Process name                  GPU Memory |
|        ID   ID                                                   Usage      |
|=============================================================================|
|    0   N/A  N/A     72654      C   /usr/bin/python3                22049MiB |
+-----------------------------------------------------------------------------+
```

> Note, code is implemented in GPU way without considering compatibility. It's impossible to use native code on CPU.

<details>
 <summary>Check error logs on CPU machine</summary>

```
ubuntu@ip-172-31-12-2:~/llama$ ~/.local/bin/torchrun --nproc_per_node 1 example.py --ckpt_dir /home/ubuntu/llama.cpp/models/7B/ --tokenizer_path /home/ubuntu/llama.cpp/models/tokenizer.model
Traceback (most recent call last):
  File "example.py", line 119, in <module>
    fire.Fire(main)
  File "/home/ubuntu/.local/lib/python3.8/site-packages/fire/core.py", line 141, in Fire
    component_trace = _Fire(component, args, parsed_flag_args, context, name)
  File "/home/ubuntu/.local/lib/python3.8/site-packages/fire/core.py", line 475, in _Fire
    component, remaining_args = _CallAndUpdateTrace(
  File "/home/ubuntu/.local/lib/python3.8/site-packages/fire/core.py", line 691, in _CallAndUpdateTrace
    component = fn(*varargs, **kwargs)
  File "example.py", line 74, in main
    local_rank, world_size = setup_model_parallel()
  File "example.py", line 23, in setup_model_parallel
    torch.distributed.init_process_group("nccl")
  File "/home/ubuntu/.local/lib/python3.8/site-packages/torch/distributed/distributed_c10d.py", line 895, in init_process_group
    default_pg = _new_process_group_helper(
  File "/home/ubuntu/.local/lib/python3.8/site-packages/torch/distributed/distributed_c10d.py", line 1009, in _new_process_group_helper
    backend_class = ProcessGroupNCCL(backend_prefix_store, group_rank, group_size, pg_options)
RuntimeError: ProcessGroupNCCL is only supported with GPUs, no GPUs found!
ERROR:torch.distributed.elastic.multiprocessing.api:failed (exitcode: 1) local_rank: 0 (pid: 17758) of binary: /usr/bin/python3
Traceback (most recent call last):
  File "/home/ubuntu/.local/bin/torchrun", line 8, in <module>
    sys.exit(main())
  File "/home/ubuntu/.local/lib/python3.8/site-packages/torch/distributed/elastic/multiprocessing/errors/__init__.py", line 346, in wrapper
    return f(*args, **kwargs)
  File "/home/ubuntu/.local/lib/python3.8/site-packages/torch/distributed/run.py", line 794, in main
    run(args)
  File "/home/ubuntu/.local/lib/python3.8/site-packages/torch/distributed/run.py", line 785, in run
    elastic_launch(
  File "/home/ubuntu/.local/lib/python3.8/site-packages/torch/distributed/launcher/api.py", line 134, in __call__
    return launch_agent(self._config, self._entrypoint, list(args))
  File "/home/ubuntu/.local/lib/python3.8/site-packages/torch/distributed/launcher/api.py", line 250, in launch_agent
    raise ChildFailedError(
torch.distributed.elastic.multiprocessing.errors.ChildFailedError:
============================================================
example.py FAILED
------------------------------------------------------------
Failures:
  <NO_OTHER_FAILURES>
------------------------------------------------------------
Root Cause (first observed failure):
[0]:
  time      : 2023-03-17_00:18:52
  host      : ip-172-31-12-2.us-west-2.compute.internal
  rank      : 0 (local_rank: 0)
  exitcode  : 1 (pid: 17758)
  error_file: <N/A>
  traceback : To enable traceback see: https://pytorch.org/docs/stable/elastic/errors.html
============================================================
```
</details>

## LLama CPU inference

https://github.com/ggerganov/llama.cpp is a project providing inference of [LLaMA](https://arxiv.org/abs/2302.13971) model in pure C/C++.

```
# build this repo
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
make

# obtain the original LLaMA model weights and place them in ./models
ls ./models
65B 30B 13B 7B tokenizer_checklist.chk tokenizer.model

# install Python dependencies
python3 -m pip install torch numpy sentencepiece

# convert the 7B model to ggml FP16 format
# Note: It assumes the facebook official folder structure.. if we use hugging facebook, we need to copy tokenizer.model to parent folder.
python3 convert-pth-to-ggml.py models/7B/ 1

# quantize the model to 4-bits
# Note: seems arguments of quantize.py doesn't work, if we store model outside, it's better to cp models using FB's format under `./models`
python3 quantize.py 7B

# run the inference
./main -m ./models/7B/ggml-model-q4_0.bin -n 128
```


```
ubuntu@ip-172-31-12-2:~/llama.cpp$ tree --du -h ~/llama.cpp/models/
/home/ubuntu/llama.cpp/models/
├── [ 13G]  7B
│   ├── [ 100]  checklist.chk
│   ├── [ 13G]  consolidated.00.pth
│   └── [ 101]  params.json
├── [488K]  tokenizer.model
└── [  50]  tokenizer_checklist.chk

  13G used in 1 directory, 5 files
```

ggml FP16 and Q4 file size
```
ubuntu@ip-172-31-12-2:~/llama.cpp$ tree --du -h models/
models/
├── [ 29G]  7B
│   ├── [ 100]  checklist.chk
│   ├── [ 13G]  consolidated.00.pth
│   ├── [ 13G]  ggml-model-f16.bin
│   ├── [3.9G]  ggml-model-q4_0.bin
│   └── [ 101]  params.json
├── [488K]  tokenizer.model
└── [  50]  tokenizer_checklist.chk

  29G used in 1 directory, 7 files
```

<details>
 <summary>Check logs for convert-pth-to-ggml.py</summary>

```
$ python3 convert-pth-to-ggml.py models/7B/ 0

{'dim': 4096, 'multiple_of': 256, 'n_heads': 32, 'n_layers': 32, 'norm_eps': 1e-06, 'vocab_size': 32000}
n_parts =  1
Processing part  0
Processing variable: tok_embeddings.weight with shape:  torch.Size([32000, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: output.weight with shape:  torch.Size([32000, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.0.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.0.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.0.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.0.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.0.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.0.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.0.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.0.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.0.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.1.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.1.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.1.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.1.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.1.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.1.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.1.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.1.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.1.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.2.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.2.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.2.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.2.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.2.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.2.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.2.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.2.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.2.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.3.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.3.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.3.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.3.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.3.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.3.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.3.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.3.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.3.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.4.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.4.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.4.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.4.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.4.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.4.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.4.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.4.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.4.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.5.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.5.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.5.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.5.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.5.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.5.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.5.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.5.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.5.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.6.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.6.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.6.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.6.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.6.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.6.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.6.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.6.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.6.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.7.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.7.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.7.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.7.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.7.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.7.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.7.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.7.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.7.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.8.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.8.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.8.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.8.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.8.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.8.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.8.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.8.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.8.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.9.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.9.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.9.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.9.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.9.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.9.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.9.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.9.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.9.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.10.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.10.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.10.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.10.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.10.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.10.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.10.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.10.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.10.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.11.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.11.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.11.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.11.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.11.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.11.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.11.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.11.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.11.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.12.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.12.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.12.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.12.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.12.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.12.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.12.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.12.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.12.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.13.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.13.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.13.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.13.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.13.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.13.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.13.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.13.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.13.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.14.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.14.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.14.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.14.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.14.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.14.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.14.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.14.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.14.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.15.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.15.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.15.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.15.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.15.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.15.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.15.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.15.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.15.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.16.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.16.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.16.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.16.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.16.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.16.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.16.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.16.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.16.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.17.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.17.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.17.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.17.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.17.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.17.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.17.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.17.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.17.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.18.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.18.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.18.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.18.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.18.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.18.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.18.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.18.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.18.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.19.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.19.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.19.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.19.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.19.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.19.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.19.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.19.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.19.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.20.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.20.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.20.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.20.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.20.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.20.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.20.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.20.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.20.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.21.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.21.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.21.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.21.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.21.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.21.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.21.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.21.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.21.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.22.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.22.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.22.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.22.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.22.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.22.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.22.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.22.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.22.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.23.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.23.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.23.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.23.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.23.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.23.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.23.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.23.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.23.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.24.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.24.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.24.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.24.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.24.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.24.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.24.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.24.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.24.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.25.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.25.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.25.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.25.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.25.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.25.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.25.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.25.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.25.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.26.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.26.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.26.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.26.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.26.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.26.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.26.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.26.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.26.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.27.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.27.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.27.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.27.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.27.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.27.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.27.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.27.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.27.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.28.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.28.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.28.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.28.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.28.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.28.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.28.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.28.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.28.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.29.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.29.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.29.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.29.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.29.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.29.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.29.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.29.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.29.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.30.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.30.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.30.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.30.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.30.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.30.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.30.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.30.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.30.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.31.attention.wq.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.31.attention.wk.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.31.attention.wv.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.31.attention.wo.weight with shape:  torch.Size([4096, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.31.feed_forward.w1.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.31.feed_forward.w2.weight with shape:  torch.Size([4096, 11008])  and type:  torch.float16
  Converting to float32
Processing variable: layers.31.feed_forward.w3.weight with shape:  torch.Size([11008, 4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.31.attention_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Processing variable: layers.31.ffn_norm.weight with shape:  torch.Size([4096])  and type:  torch.float16
  Converting to float32
Done. Output file: models/7B//ggml-model-f32.bin, (part  0 )
```
</details>



<details>
 <summary>Check logs for python3 quantize.py 7B</summary>

```
ubuntu@ip-172-31-12-2:~/llama.cpp$ python3 quantize.py 7B
llama_model_quantize: loading model from 'models/7B/ggml-model-f16.bin'
llama_model_quantize: n_vocab = 32000
llama_model_quantize: n_ctx   = 512
llama_model_quantize: n_embd  = 4096
llama_model_quantize: n_mult  = 256
llama_model_quantize: n_head  = 32
llama_model_quantize: n_layer = 32
llama_model_quantize: f16     = 1
                           tok_embeddings.weight - [ 4096, 32000], type =    f16 quantizing .. size =   500.00 MB ->    78.12 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                                     norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                                   output.weight - [ 4096, 32000], type =    f16 quantizing .. size =   500.00 MB ->    78.12 MB | hist: 0.000 0.022 0.019 0.032 0.052 0.077 0.104 0.126 0.136 0.126 0.104 0.077 0.052 0.032 0.019 0.022
                    layers.0.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.020 0.015 0.025 0.042 0.068 0.102 0.142 0.172 0.142 0.102 0.068 0.042 0.025 0.015 0.020
                    layers.0.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.021 0.015 0.027 0.045 0.070 0.103 0.139 0.159 0.139 0.104 0.070 0.045 0.027 0.015 0.021
                    layers.0.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.018 0.032 0.051 0.076 0.103 0.128 0.142 0.128 0.103 0.076 0.051 0.032 0.019 0.022
                    layers.0.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.021 0.016 0.028 0.046 0.072 0.105 0.137 0.152 0.137 0.105 0.072 0.046 0.028 0.016 0.021
                 layers.0.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.0.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.126 0.134 0.126 0.104 0.077 0.052 0.033 0.019 0.022
                 layers.0.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.126 0.134 0.125 0.104 0.077 0.052 0.033 0.019 0.022
                  layers.0.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                        layers.0.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                    layers.1.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.018 0.032 0.051 0.076 0.104 0.127 0.137 0.127 0.104 0.077 0.051 0.032 0.019 0.021
                    layers.1.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.021 0.018 0.031 0.051 0.076 0.104 0.128 0.138 0.128 0.104 0.076 0.051 0.032 0.018 0.021
                    layers.1.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.021 0.018 0.031 0.050 0.076 0.104 0.129 0.140 0.129 0.104 0.076 0.051 0.031 0.018 0.021
                    layers.1.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.021 0.016 0.028 0.045 0.071 0.104 0.138 0.155 0.138 0.104 0.071 0.045 0.028 0.016 0.021
                 layers.1.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.1.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.1.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                  layers.1.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                        layers.1.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                    layers.2.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.032 0.052 0.077 0.104 0.126 0.135 0.126 0.104 0.077 0.052 0.033 0.019 0.022
                    layers.2.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.032 0.051 0.076 0.104 0.127 0.138 0.127 0.104 0.077 0.051 0.032 0.019 0.022
                    layers.2.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.126 0.136 0.126 0.104 0.077 0.052 0.033 0.019 0.022
                    layers.2.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.032 0.052 0.077 0.104 0.126 0.135 0.126 0.104 0.077 0.052 0.032 0.019 0.022
                 layers.2.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.2.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.2.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                  layers.2.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                        layers.2.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                    layers.3.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.032 0.052 0.077 0.104 0.126 0.135 0.126 0.104 0.077 0.052 0.032 0.019 0.022
                    layers.3.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.032 0.052 0.077 0.104 0.126 0.136 0.126 0.104 0.077 0.052 0.032 0.019 0.022
                    layers.3.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.125 0.135 0.126 0.104 0.077 0.052 0.033 0.019 0.022
                    layers.3.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.3.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.3.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.3.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                  layers.3.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                        layers.3.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                    layers.4.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.126 0.135 0.126 0.104 0.077 0.052 0.033 0.019 0.022
                    layers.4.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.032 0.052 0.077 0.104 0.126 0.135 0.126 0.104 0.077 0.052 0.032 0.019 0.022
                    layers.4.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.125 0.135 0.125 0.104 0.077 0.052 0.033 0.019 0.022
                    layers.4.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.078 0.104 0.126 0.134 0.125 0.104 0.077 0.053 0.033 0.019 0.022
                 layers.4.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.4.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.4.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                  layers.4.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                        layers.4.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                    layers.5.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.077 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                    layers.5.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.126 0.134 0.126 0.104 0.077 0.052 0.033 0.019 0.022
                    layers.5.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.126 0.135 0.126 0.104 0.077 0.052 0.033 0.019 0.022
                    layers.5.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.132 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.5.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.5.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.5.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                  layers.5.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                        layers.5.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                    layers.6.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.077 0.104 0.125 0.134 0.125 0.104 0.077 0.053 0.033 0.019 0.022
                    layers.6.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.125 0.134 0.126 0.104 0.077 0.052 0.033 0.019 0.022
                    layers.6.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.077 0.104 0.125 0.134 0.125 0.104 0.077 0.052 0.033 0.019 0.022
                    layers.6.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.6.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.6.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.6.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                  layers.6.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                        layers.6.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                    layers.7.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                    layers.7.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.126 0.134 0.126 0.104 0.077 0.052 0.033 0.019 0.022
                    layers.7.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.125 0.135 0.126 0.104 0.077 0.052 0.033 0.019 0.022
                    layers.7.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.7.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.7.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.7.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                  layers.7.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                        layers.7.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                    layers.8.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                    layers.8.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.125 0.134 0.125 0.104 0.077 0.053 0.033 0.019 0.022
                    layers.8.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.126 0.134 0.126 0.104 0.077 0.052 0.033 0.019 0.022
                    layers.8.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.132 0.124 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.8.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.8.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.126 0.134 0.126 0.104 0.078 0.052 0.033 0.019 0.022
                 layers.8.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                  layers.8.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                        layers.8.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                    layers.9.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                    layers.9.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                    layers.9.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.126 0.134 0.125 0.104 0.077 0.052 0.033 0.019 0.022
                    layers.9.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.132 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.9.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.9.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.126 0.134 0.126 0.104 0.077 0.052 0.033 0.019 0.022
                 layers.9.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                  layers.9.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                        layers.9.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                   layers.10.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.10.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.078 0.104 0.125 0.134 0.125 0.104 0.077 0.053 0.033 0.019 0.022
                   layers.10.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.126 0.135 0.126 0.104 0.077 0.052 0.033 0.019 0.022
                   layers.10.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.132 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.10.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.10.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.126 0.134 0.126 0.104 0.077 0.052 0.033 0.019 0.022
                layers.10.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.10.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                       layers.10.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                   layers.11.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.11.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.11.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.126 0.135 0.126 0.104 0.077 0.052 0.033 0.019 0.022
                   layers.11.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.124 0.132 0.124 0.104 0.078 0.053 0.033 0.019 0.022
                layers.11.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.11.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.032 0.052 0.077 0.104 0.126 0.134 0.126 0.104 0.077 0.052 0.032 0.019 0.022
                layers.11.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.11.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                       layers.11.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                   layers.12.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.12.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.12.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.126 0.135 0.126 0.104 0.077 0.052 0.033 0.019 0.022
                   layers.12.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.132 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.12.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.12.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.126 0.134 0.126 0.104 0.077 0.052 0.033 0.019 0.022
                layers.12.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.12.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                       layers.12.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                   layers.13.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.13.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.13.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.126 0.135 0.126 0.104 0.077 0.052 0.033 0.019 0.022
                   layers.13.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.124 0.132 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.13.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.13.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.126 0.134 0.126 0.104 0.077 0.052 0.033 0.019 0.022
                layers.13.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.13.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                       layers.13.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                   layers.14.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.14.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.14.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.126 0.134 0.125 0.104 0.077 0.052 0.033 0.019 0.022
                   layers.14.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.132 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.14.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.14.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.126 0.134 0.126 0.104 0.077 0.052 0.033 0.019 0.022
                layers.14.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.14.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                       layers.14.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                   layers.15.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.15.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.15.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.126 0.134 0.126 0.104 0.077 0.053 0.033 0.019 0.022
                   layers.15.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.132 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.15.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.132 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.15.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.078 0.104 0.126 0.134 0.125 0.104 0.077 0.052 0.033 0.019 0.022
                layers.15.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.15.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                       layers.15.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                   layers.16.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.16.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.077 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.16.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.125 0.135 0.125 0.104 0.077 0.052 0.033 0.019 0.022
                   layers.16.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.132 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.16.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.132 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.16.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.126 0.134 0.126 0.104 0.078 0.052 0.033 0.019 0.022
                layers.16.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.16.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                       layers.16.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                   layers.17.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.17.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.17.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.077 0.104 0.126 0.134 0.125 0.104 0.077 0.052 0.033 0.019 0.022
                   layers.17.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.17.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.132 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.17.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.17.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.17.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                       layers.17.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                   layers.18.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.18.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.18.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.077 0.104 0.125 0.134 0.125 0.104 0.077 0.052 0.033 0.019 0.022
                   layers.18.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.124 0.133 0.124 0.104 0.078 0.053 0.033 0.019 0.022
                layers.18.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.132 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.18.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.18.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.18.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                       layers.18.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                   layers.19.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.19.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.19.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.078 0.104 0.125 0.134 0.125 0.104 0.077 0.053 0.033 0.019 0.022
                   layers.19.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.124 0.132 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.19.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.132 0.124 0.104 0.078 0.053 0.033 0.019 0.022
                layers.19.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.19.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.19.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                       layers.19.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                   layers.20.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.20.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.20.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.20.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.124 0.104 0.078 0.053 0.033 0.019 0.022
                layers.20.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.132 0.124 0.104 0.078 0.053 0.033 0.019 0.022
                layers.20.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.20.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.20.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                       layers.20.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                   layers.21.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.21.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.21.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.21.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.124 0.132 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.21.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.132 0.124 0.104 0.078 0.053 0.033 0.019 0.022
                layers.21.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.21.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.21.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                       layers.21.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                   layers.22.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.22.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.22.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.077 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.22.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.132 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.22.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.132 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.22.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.22.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.22.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                       layers.22.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                   layers.23.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.23.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.052 0.033 0.019 0.022
                   layers.23.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.077 0.104 0.125 0.134 0.125 0.104 0.077 0.053 0.033 0.019 0.022
                   layers.23.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.23.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.132 0.124 0.104 0.078 0.053 0.033 0.019 0.022
                layers.23.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.23.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.23.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                       layers.23.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                   layers.24.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.24.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.077 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.24.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.24.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.132 0.124 0.104 0.078 0.053 0.033 0.019 0.022
                layers.24.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.132 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.24.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.24.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.24.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                       layers.24.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                   layers.25.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.25.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.25.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.25.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.25.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.132 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.25.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.25.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.25.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                       layers.25.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                   layers.26.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.26.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.26.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.26.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.132 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.26.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.132 0.124 0.104 0.078 0.053 0.033 0.019 0.022
                layers.26.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.26.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.26.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                       layers.26.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                   layers.27.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.27.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.27.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.27.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.27.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.132 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.27.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.27.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.27.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                       layers.27.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                   layers.28.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.28.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.28.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.077 0.104 0.125 0.134 0.125 0.104 0.077 0.053 0.033 0.019 0.022
                   layers.28.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.28.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.132 0.124 0.104 0.078 0.053 0.033 0.019 0.022
                layers.28.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.28.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.28.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                       layers.28.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                   layers.29.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.29.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.077 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                   layers.29.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.077 0.104 0.125 0.134 0.125 0.104 0.077 0.053 0.033 0.019 0.022
                   layers.29.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.29.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.29.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.032 0.052 0.077 0.104 0.126 0.134 0.126 0.104 0.077 0.052 0.032 0.019 0.022
                layers.29.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.29.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                       layers.29.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                   layers.30.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.126 0.134 0.125 0.104 0.077 0.052 0.033 0.019 0.022
                   layers.30.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.077 0.104 0.125 0.134 0.125 0.104 0.077 0.053 0.033 0.019 0.022
                   layers.30.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.077 0.104 0.125 0.134 0.125 0.104 0.077 0.053 0.033 0.019 0.022
                   layers.30.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.30.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.30.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.018 0.032 0.051 0.076 0.104 0.128 0.137 0.128 0.104 0.076 0.051 0.032 0.018 0.022
                layers.30.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.30.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                       layers.30.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                   layers.31.attention.wq.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.032 0.052 0.077 0.104 0.126 0.135 0.126 0.104 0.077 0.052 0.032 0.019 0.022
                   layers.31.attention.wk.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.126 0.134 0.126 0.104 0.077 0.052 0.033 0.019 0.022
                   layers.31.attention.wv.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.032 0.052 0.077 0.104 0.126 0.135 0.126 0.104 0.077 0.052 0.033 0.019 0.022
                   layers.31.attention.wo.weight - [ 4096,  4096], type =    f16 quantizing .. size =    64.00 MB ->    10.00 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.31.feed_forward.w1.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.133 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                layers.31.feed_forward.w2.weight - [11008,  4096], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.021 0.018 0.031 0.050 0.075 0.104 0.130 0.140 0.130 0.104 0.075 0.050 0.031 0.018 0.021
                layers.31.feed_forward.w3.weight - [ 4096, 11008], type =    f16 quantizing .. size =   172.00 MB ->    26.88 MB | hist: 0.000 0.022 0.019 0.033 0.052 0.077 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022
                 layers.31.attention_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
                       layers.31.ffn_norm.weight - [ 4096,     1], type =    f32 size =    0.016 MB
llama_model_quantize: model size  = 25705.02 MB
llama_model_quantize: quant size  =  4017.27 MB
llama_model_quantize: hist: 0.000 0.022 0.019 0.033 0.053 0.078 0.104 0.125 0.134 0.125 0.104 0.078 0.053 0.033 0.019 0.022

main: quantize time = 160113.75 ms
main:    total time = 160113.75 ms
```
</details>


## LLama UI

https://github.com/cocktailpeanut/dalai is a project to serve llama and alpaca on laptop using CPU.

```
# install latest version nodejs
curl -sL https://deb.nodesource.com/setup_19.x -o /tmp/nodesource_setup.sh
sudo bash /tmp/nodesource_setup.sh
sudo apt install nodejs
npx dalai llama install 7B # download llama model automatically

# install repos
git clone https://github.com/ggerganov/llama.cpp
git clone https://github.com/facebookresearch/llama
git clone https://github.com/nebuly-ai/nebullvm.git
```

> Note: dalai builds on top of lots of tools, by 03/26/2023, I notice it can not download models correctly, maybe due to llama.sh issue. I won't use such way in future. 
