
## LLama CPU inference

```
ubuntu@ip-172-31-12-2:~/llama.cpp$ tree ~/llama.cpp/models/
/home/ubuntu/llama.cpp/models/
├── 7B
│   ├── checklist.chk
│   ├── consolidated.00.pth
│   └── params.json
├── tokenizer.model
└── tokenizer_checklist.chk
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


```
ubuntu@ip-172-31-12-2:~/llama.cpp$ tree --du -h models/
models/
├── [ 25G]  7B
│   ├── [ 100]  checklist.chk
│   ├── [ 13G]  consolidated.00.pth
│   ├── [ 13G]  ggml-model-f16.bin
│   └── [ 101]  params.json
├── [488K]  tokenizer.model
└── [  50]  tokenizer_checklist.chk
```