## Setup

I document most of the steps here https://github.com/EleutherAI/lm-evaluation-harness/issues/401#issuecomment-1487600210.

```
# 1. Install lm-eval
git clone https://github.com/EleutherAI/lm-evaluation-harness.git
cd lm-evaluation-harness
pip install -e .

# 2. Install nightly transformer. (4.27.x doesn't have the LLM support, it's only on master at this moment)
git clone https://github.com/huggingface/transformers.git
cd transformers
pip3 install -e .
pip3 list | grep transformers
transformers             4.28.0.dev0  /root/transformers

# 3. Install other required libraries
sentencepiece

# 4. (Optional) Update Tokenizer name
If you download from decapoda-research/llama-7b-hf. This is not using up to date transformer library so tokenizer name needs to be changed.  Change the name of the tokenizer in the tokenizer_config.json file to `LlamaTokenizer`. 

If you plan to use hugging face to automatically download the mode, that's ok. You can make the change after you first time run the code and encounter such failures. Then update the name

vim ~/.cache/huggingface/hub/models--decapoda-research--llama-7b-hf/snapshots/5f98eefcc80e437ef68d457ad7bf167c2c6a1348/tokenizer_config.json

```

## Run Evaluation

```
python main.py --model hf-causal --model_args pretrained=decapoda-research/llama-7b-hf --device cuda  --tasks boolq,piqa,hellaswag,winogrande,arc_easy,arc_challenge,copa,openbookqa
```

## Metrics Evaluation

|                  | BoolQ | PIQA | HellaSwag | WinoGrande | Arc-challenges | OBQA |
|------------------|-------|------|-----------|------------|----------------|------|
| LLaMA-7B-paper   | 76.5  | 79.8 | 76.1      | 70.1       | 47.6           | 57.2 |
| LLaMA-7B-lm-eval | 73.1  | 78.3 | 56.4      | 67.1       | 38.2           | 28.0 |

![image](https://user-images.githubusercontent.com/4739316/228375025-6cb5fb54-b0e7-40f9-965f-35b777348d36.png)
> note: screenshot is from paper https://arxiv.org/pdf/2302.13971.pdf

For some dataset, it looks big difference between paper and evaluation tool.


## Problems

- Problem 1: Tokenizer class LLaMATokenizer does not exist or is not currently imported.
It's because `decapoda-research/llama-7b-hf` used unstable transformer version to dump the tokenizer setting. This has been fixed in latest version (master version). 

```
Selected Tasks: ['arc_easy', 'hellaswag', 'piqa', 'openbookqa', 'arc_challenge', 'boolq', 'winogrande', 'copa']
Downloading (…)lve/main/config.json: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 427/427 [00:00<00:00, 124kB/s]
Downloading (…)okenizer_config.json: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 141/141 [00:00<00:00, 49.9kB/s]
Traceback (most recent call last):
  File "main.py", line 108, in <module>
    main()
  File "main.py", line 79, in main
    results = evaluator.simple_evaluate(
  File "/home/ubuntu/lm-evaluation-harness/lm_eval/utils.py", line 160, in _wrapper
    return fn(*args, **kwargs)
  File "/home/ubuntu/lm-evaluation-harness/lm_eval/evaluator.py", line 64, in simple_evaluate
    lm = lm_eval.models.get_model(model).create_from_arg_string(
  File "/home/ubuntu/lm-evaluation-harness/lm_eval/base.py", line 114, in create_from_arg_string
    return cls(**args, **args2)
  File "/home/ubuntu/lm-evaluation-harness/lm_eval/models/huggingface.py", line 155, in __init__
    self.tokenizer = self._create_auto_tokenizer(
  File "/home/ubuntu/lm-evaluation-harness/lm_eval/models/huggingface.py", line 374, in _create_auto_tokenizer
    tokenizer = super()._create_auto_tokenizer(
  File "/home/ubuntu/lm-evaluation-harness/lm_eval/models/huggingface.py", line 221, in _create_auto_tokenizer
    tokenizer = self.AUTO_TOKENIZER_CLASS.from_pretrained(
  File "/home/ubuntu/transformers/src/transformers/models/auto/tokenization_auto.py", line 686, in from_pretrained
    raise ValueError(
ValueError: Tokenizer class LLaMATokenizer does not exist or is not currently imported.
```

Just change tokenizer_class to `LlamaTokenizer`
```
vim ~/.cache/huggingface/hub/models--decapoda-research--llama-7b-hf/snapshots/5f98eefcc80e437ef68d457ad7bf167c2c6a1348/tokenizer_config.json

```

- Problem 2: SentencePiece is missing.

This should be a dependency of lm-evaluation-harness. However, the requirements.txt is not a freezed list.
https://github.com/EleutherAI/lm-evaluation-harness/blob/50eb80ba5f23bde87cb80bbe1f1633bb98038e58/requirements.txt#L1
This should definitely be improved in the future.

```
Selected Tasks: ['boolq', 'piqa', 'hellaswag', 'copa', 'arc_easy', 'arc_challenge', 'winogrande', 'openbookqa']
Traceback (most recent call last):
  File "main.py", line 108, in <module>
    main()
  File "main.py", line 79, in main
    results = evaluator.simple_evaluate(
  File "/home/ubuntu/lm-evaluation-harness/lm_eval/utils.py", line 160, in _wrapper
    return fn(*args, **kwargs)
  File "/home/ubuntu/lm-evaluation-harness/lm_eval/evaluator.py", line 64, in simple_evaluate
    lm = lm_eval.models.get_model(model).create_from_arg_string(
  File "/home/ubuntu/lm-evaluation-harness/lm_eval/base.py", line 114, in create_from_arg_string
    return cls(**args, **args2)
  File "/home/ubuntu/lm-evaluation-harness/lm_eval/models/huggingface.py", line 155, in __init__
    self.tokenizer = self._create_auto_tokenizer(
  File "/home/ubuntu/lm-evaluation-harness/lm_eval/models/huggingface.py", line 374, in _create_auto_tokenizer
    tokenizer = super()._create_auto_tokenizer(
  File "/home/ubuntu/lm-evaluation-harness/lm_eval/models/huggingface.py", line 221, in _create_auto_tokenizer
    tokenizer = self.AUTO_TOKENIZER_CLASS.from_pretrained(
  File "/home/ubuntu/transformers/src/transformers/models/auto/tokenization_auto.py", line 689, in from_pretrained
    return tokenizer_class.from_pretrained(pretrained_model_name_or_path, *inputs, **kwargs)
  File "/home/ubuntu/transformers/src/transformers/utils/import_utils.py", line 1065, in __getattribute__
    requires_backends(cls, cls._backends)
  File "/home/ubuntu/transformers/src/transformers/utils/import_utils.py", line 1053, in requires_backends
    raise ImportError("".join(failed))
ImportError:
LlamaTokenizer requires the SentencePiece library but it was not found in your environment. Checkout the instructions on the
installation page of its repo: https://github.com/google/sentencepiece#installation and follow the ones
that match your environment. Please note that you may need to restart your runtime after installation.
```


---

Logs


```
python main.py --model hf-causal --model_args pretrained=decapoda-research/llama-7b-hf --device cuda  --tasks boolq,piqa,hellaswag,winogrande,arc_easy,arc_challenge,copa,openbookqa
/home/ubuntu/.local/lib/python3.8/site-packages/pandas/core/computation/expressions.py:20: UserWarning: Pandas requires version '2.7.3' or newer of 'numexpr' (version '2.7.1' currently installed).
  from pandas.core.computation.check import NUMEXPR_INSTALLED
--------------------------------------------------------------------------
WARNING: No preset parameters were found for the device that Open MPI
detected:

  Local host:            129-146-64-184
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

  Local host:           129-146-64-184
  Local device:         mlx5_0
  Local port:           1
  CPCs attempted:       udcm
--------------------------------------------------------------------------
Selected Tasks: ['boolq', 'piqa', 'openbookqa', 'winogrande', 'copa', 'hellaswag', 'arc_easy', 'arc_challenge']
Downloading tokenizer.model: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 500k/500k [00:00<00:00, 9.80MB/s]
Downloading (…)cial_tokens_map.json: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2.00/2.00 [00:00<00:00, 701B/s]
Downloading (…)model.bin.index.json: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 25.5k/25.5k [00:00<00:00, 473kB/s]
Downloading (…)l-00001-of-00033.bin: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:02<00:00, 159MB/s]
Downloading (…)l-00002-of-00033.bin: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:02<00:00, 199MB/s]
Downloading (…)l-00003-of-00033.bin: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:01<00:00, 209MB/s]
Downloading (…)l-00004-of-00033.bin: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:01<00:00, 203MB/s]
Downloading (…)l-00005-of-00033.bin: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:02<00:00, 194MB/s]
Downloading (…)l-00006-of-00033.bin: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:02<00:00, 200MB/s]
Downloading (…)l-00007-of-00033.bin: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:02<00:00, 196MB/s]
Downloading (…)l-00008-of-00033.bin: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:02<00:00, 198MB/s]
Downloading (…)l-00009-of-00033.bin: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:01<00:00, 203MB/s]
Downloading (…)l-00010-of-00033.bin: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:02<00:00, 202MB/s]
Downloading (…)l-00011-of-00033.bin: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:02<00:00, 200MB/s]
Downloading (…)l-00012-of-00033.bin: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:02<00:00, 200MB/s]
Downloading (…)l-00013-of-00033.bin: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:02<00:00, 147MB/s]
Downloading (…)l-00014-of-00033.bin: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:02<00:00, 159MB/s]
Downloading (…)l-00015-of-00033.bin: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:02<00:00, 171MB/s]
Downloading (…)l-00016-of-00033.bin: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:03<00:00, 108MB/s]
Downloading (…)l-00017-of-00033.bin: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:02<00:00, 159MB/s]
Downloading (…)l-00018-of-00033.bin: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:02<00:00, 139MB/s]
Downloading (…)l-00019-of-00033.bin: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:02<00:00, 158MB/s]
Downloading (…)l-00020-of-00033.bin: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:02<00:00, 181MB/s]
Downloading (…)l-00021-of-00033.bin: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:03<00:00, 105MB/s]
Downloading (…)l-00022-of-00033.bin: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:02<00:00, 155MB/s]
Downloading (…)l-00023-of-00033.bin: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:02<00:00, 160MB/s]
Downloading (…)l-00024-of-00033.bin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:04<00:00, 85.2MB/s]
Downloading (…)l-00025-of-00033.bin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:05<00:00, 79.8MB/s]
Downloading (…)l-00026-of-00033.bin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:04<00:00, 83.7MB/s]
Downloading (…)l-00027-of-00033.bin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:05<00:00, 77.8MB/s]
Downloading (…)l-00028-of-00033.bin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:04<00:00, 81.2MB/s]
Downloading (…)l-00029-of-00033.bin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:05<00:00, 80.7MB/s]
Downloading (…)l-00030-of-00033.bin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:05<00:00, 75.0MB/s]
Downloading (…)l-00031-of-00033.bin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:04<00:00, 81.6MB/s]
Downloading (…)l-00032-of-00033.bin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 405M/405M [00:05<00:00, 79.2MB/s]
Downloading (…)l-00033-of-00033.bin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 524M/524M [00:07<00:00, 74.8MB/s]
Downloading shards: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 33/33 [01:57<00:00,  3.57s/it]
Loading checkpoint shards: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 33/33 [00:09<00:00,  3.59it/s]
Downloading (…)neration_config.json: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 124/124 [00:00<00:00, 35.7kB/s]
Downloading builder script: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 30.7k/30.7k [00:00<00:00, 566kB/s]
Downloading metadata: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 38.7k/38.7k [00:00<00:00, 700kB/s]
Downloading readme: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 14.8k/14.8k [00:00<00:00, 19.3MB/s]
Downloading and preparing dataset super_glue/boolq to /home/ubuntu/.cache/huggingface/datasets/super_glue/boolq/1.0.3/bb9675f958ebfee0d5d6dc5476fafe38c79123727a7258d515c450873dbdbbed...
Downloading data: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 4.12M/4.12M [00:00<00:00, 13.9MB/s]
Dataset super_glue downloaded and prepared to /home/ubuntu/.cache/huggingface/datasets/super_glue/boolq/1.0.3/bb9675f958ebfee0d5d6dc5476fafe38c79123727a7258d515c450873dbdbbed. Subsequent calls will reuse this data.
100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 3/3 [00:00<00:00, 795.28it/s]
Downloading builder script: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 5.36k/5.36k [00:00<00:00, 9.73MB/s]
Downloading metadata: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2.99k/2.99k [00:00<00:00, 5.70MB/s]
Downloading readme: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8.41k/8.41k [00:00<00:00, 14.8MB/s]
Downloading and preparing dataset piqa/plain_text to /home/ubuntu/.cache/huggingface/datasets/piqa/plain_text/1.1.0/6c611c1a9bf220943c4174e117d3b660859665baf1d43156230116185312d011...
Downloading data: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 1.82M/1.82M [00:00<00:00, 24.6MB/s]
Downloading data: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 815k/815k [00:00<00:00, 19.7MB/s]
Downloading data files: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:00<00:00,  2.52it/s]
Extracting data files: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:00<00:00, 66.59it/s]
Dataset piqa downloaded and prepared to /home/ubuntu/.cache/huggingface/datasets/piqa/plain_text/1.1.0/6c611c1a9bf220943c4174e117d3b660859665baf1d43156230116185312d011. Subsequent calls will reuse this data.
100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 3/3 [00:00<00:00, 998.49it/s]
Downloading builder script: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 6.49k/6.49k [00:00<00:00, 11.7MB/s]
Downloading metadata: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 4.55k/4.55k [00:00<00:00, 4.08MB/s]
Downloading readme: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8.69k/8.69k [00:00<00:00, 15.0MB/s]
Downloading and preparing dataset openbookqa/main to /home/ubuntu/.cache/huggingface/datasets/openbookqa/main/1.0.1/f338ccacfbc86fb8c2de3aa1c06d2ce686933de3bca284dba97d32592c52b33f...
Downloading data: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 1.45M/1.45M [00:00<00:00, 6.48MB/s]
Dataset openbookqa downloaded and prepared to /home/ubuntu/.cache/huggingface/datasets/openbookqa/main/1.0.1/f338ccacfbc86fb8c2de3aa1c06d2ce686933de3bca284dba97d32592c52b33f. Subsequent calls will reuse this data.
100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 3/3 [00:00<00:00, 958.63it/s]
Downloading builder script: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 5.65k/5.65k [00:00<00:00, 10.5MB/s]
Downloading metadata: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 11.1k/11.1k [00:00<00:00, 18.4MB/s]
Downloading readme: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 9.92k/9.92k [00:00<00:00, 15.8MB/s]
Downloading and preparing dataset winogrande/winogrande_xl to /home/ubuntu/.cache/huggingface/datasets/winogrande/winogrande_xl/1.1.0/a826c3d3506aefe0e9e9390dcb53271070536586bab95849876b2c1743df56e2...
Downloading data: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 3.40M/3.40M [00:00<00:00, 37.3MB/s]
Dataset winogrande downloaded and prepared to /home/ubuntu/.cache/huggingface/datasets/winogrande/winogrande_xl/1.1.0/a826c3d3506aefe0e9e9390dcb53271070536586bab95849876b2c1743df56e2. Subsequent calls will reuse this data.
100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 3/3 [00:00<00:00, 1001.90it/s]
Downloading and preparing dataset super_glue/copa to /home/ubuntu/.cache/huggingface/datasets/super_glue/copa/1.0.3/bb9675f958ebfee0d5d6dc5476fafe38c79123727a7258d515c450873dbdbbed...
Downloading data: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 44.0k/44.0k [00:00<00:00, 3.31MB/s]
Dataset super_glue downloaded and prepared to /home/ubuntu/.cache/huggingface/datasets/super_glue/copa/1.0.3/bb9675f958ebfee0d5d6dc5476fafe38c79123727a7258d515c450873dbdbbed. Subsequent calls will reuse this data.
100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 3/3 [00:00<00:00, 1002.86it/s]
Downloading builder script: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 4.35k/4.35k [00:00<00:00, 8.18MB/s]
Downloading metadata: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2.33k/2.33k [00:00<00:00, 2.57MB/s]
Downloading readme: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 6.85k/6.85k [00:00<00:00, 11.6MB/s]
Downloading and preparing dataset hellaswag/default to /home/ubuntu/.cache/huggingface/datasets/hellaswag/default/0.1.0/c37cd37196278995f42bc32f532730ae9b0d5f0f4a2d3b97735c17ff3ad67169...
Downloading data: 47.5MB [00:00, 119MB/s]                                                                                                                                                                          | 0/3 [00:00<?, ?it/s]
Downloading data: 11.8MB [00:00, 100MB/s] █████████████████████████████████████████████                                                                                                                    | 1/3 [00:05<00:10,  5.30s/it]
Downloading data: 12.2MB [00:00, 102MB/s] ███████████████████████████████████████████████████████████████████████████████████████████████████████                                                          | 2/3 [00:07<00:03,  3.37s/it]
Downloading data files: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 3/3 [00:10<00:00,  3.36s/it]
Extracting data files: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 3/3 [00:00<00:00, 3032.03it/s]
Dataset hellaswag downloaded and prepared to /home/ubuntu/.cache/huggingface/datasets/hellaswag/default/0.1.0/c37cd37196278995f42bc32f532730ae9b0d5f0f4a2d3b97735c17ff3ad67169. Subsequent calls will reuse this data.
100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 3/3 [00:00<00:00, 651.32it/s]
Downloading builder script: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 5.37k/5.37k [00:00<00:00, 9.23MB/s]
Downloading metadata: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 4.47k/4.47k [00:00<00:00, 8.83MB/s]
Downloading readme: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8.66k/8.66k [00:00<00:00, 15.5MB/s]
Downloading and preparing dataset ai2_arc/ARC-Easy to /home/ubuntu/.cache/huggingface/datasets/ai2_arc/ARC-Easy/1.0.0/1569c2591ea2683779581d9fb467203d9aa95543bb9b75dcfde5da92529fd7f6...
Downloading data: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 681M/681M [00:20<00:00, 33.3MB/s]
Dataset ai2_arc downloaded and prepared to /home/ubuntu/.cache/huggingface/datasets/ai2_arc/ARC-Easy/1.0.0/1569c2591ea2683779581d9fb467203d9aa95543bb9b75dcfde5da92529fd7f6. Subsequent calls will reuse this data.
100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 3/3 [00:00<00:00, 958.77it/s]
Downloading and preparing dataset ai2_arc/ARC-Challenge to /home/ubuntu/.cache/huggingface/datasets/ai2_arc/ARC-Challenge/1.0.0/1569c2591ea2683779581d9fb467203d9aa95543bb9b75dcfde5da92529fd7f6...
Dataset ai2_arc downloaded and prepared to /home/ubuntu/.cache/huggingface/datasets/ai2_arc/ARC-Challenge/1.0.0/1569c2591ea2683779581d9fb467203d9aa95543bb9b75dcfde5da92529fd7f6. Subsequent calls will reuse this data.
100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 3/3 [00:00<00:00, 992.73it/s]

Running loglikelihood requests
100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 62732/62732 [29:06<00:00, 35.93it/s]
{
  "results": {
    "openbookqa": {
      "acc": 0.28,
      "acc_stderr": 0.020099950647503233,
      "acc_norm": 0.424,
      "acc_norm_stderr": 0.022122993778135404
    },
    "hellaswag": {
      "acc": 0.5644293965345548,
      "acc_stderr": 0.004948181367024956,
      "acc_norm": 0.7296355307707628,
      "acc_norm_stderr": 0.0044324037348822745
    },
    "arc_easy": {
      "acc": 0.672979797979798,
      "acc_stderr": 0.009626235849372207,
      "acc_norm": 0.5248316498316499,
      "acc_norm_stderr": 0.010247123122159281
    },
    "boolq": {
      "acc": 0.7314984709480122,
      "acc_stderr": 0.007751265854419972
    },
    "winogrande": {
      "acc": 0.6708760852407262,
      "acc_stderr": 0.013206387089091451
    },
    "piqa": {
      "acc": 0.7834602829162133,
      "acc_stderr": 0.009609984714384607,
      "acc_norm": 0.7731229597388466,
      "acc_norm_stderr": 0.009771584259215179
    },
    "copa": {
      "acc": 0.84,
      "acc_stderr": 0.036845294917747094
    },
    "arc_challenge": {
      "acc": 0.3822525597269625,
      "acc_stderr": 0.014200454049979293,
      "acc_norm": 0.4138225255972696,
      "acc_norm_stderr": 0.014392730009221009
    }
  },
  "versions": {
    "openbookqa": 0,
    "hellaswag": 0,
    "arc_easy": 0,
    "boolq": 1,
    "winogrande": 0,
    "piqa": 0,
    "copa": 0,
    "arc_challenge": 0
  },
  "config": {
    "model": "hf-causal",
    "model_args": "pretrained=decapoda-research/llama-7b-hf",
    "num_fewshot": 0,
    "batch_size": null,
    "device": "cuda",
    "no_cache": false,
    "limit": null,
    "bootstrap_iters": 100000,
    "description_dict": {}
  }
}
hf-causal (pretrained=decapoda-research/llama-7b-hf), limit: None, provide_description: False, num_fewshot: 0, batch_size: None
|    Task     |Version| Metric |Value |   |Stderr|
|-------------|------:|--------|-----:|---|-----:|
|openbookqa   |      0|acc     |0.2800|±  |0.0201|
|             |       |acc_norm|0.4240|±  |0.0221|
|hellaswag    |      0|acc     |0.5644|±  |0.0049|
|             |       |acc_norm|0.7296|±  |0.0044|
|arc_easy     |      0|acc     |0.6730|±  |0.0096|
|             |       |acc_norm|0.5248|±  |0.0102|
|boolq        |      1|acc     |0.7315|±  |0.0078|
|winogrande   |      0|acc     |0.6709|±  |0.0132|
|piqa         |      0|acc     |0.7835|±  |0.0096|
|             |       |acc_norm|0.7731|±  |0.0098|
|copa         |      0|acc     |0.8400|±  |0.0368|
|arc_challenge|      0|acc     |0.3823|±  |0.0142|
|             |       |acc_norm|0.4138|±  |0.0144|

```

