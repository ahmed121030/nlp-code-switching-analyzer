---
dataset_info:
  features:
  - name: latin
    dtype: string
  - name: arabic
    dtype: string
  - name: source
    dtype: string
  - name: messages
    list:
    - name: content
      dtype: string
    - name: role
      dtype: string
  splits:
  - name: train
    num_bytes: 14178278
    num_examples: 36236
  - name: validation
    num_bytes: 1572371
    num_examples: 4027
  - name: test
    num_bytes: 22834
    num_examples: 49
  download_size: 14042191
  dataset_size: 15773483
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
  - split: validation
    path: data/validation-*
  - split: test
    path: data/test-*
---
