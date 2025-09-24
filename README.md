# Install Dependencies

```sh
pip3 install -r requirements.txt

# gpu version
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# cpu version
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

# Execute Training

```sh
# train with single gpu
python3 run_single.py

# train with distribute gpus
bash remote.sh start

# monitor local gpu
watch -n 1 nvidia-smi
```

# Accelerate Config

```
# accelerate env
# $HOME/.cache/huggingface/accelerate/default_config.yaml

- `Accelerate` default config:
	- compute_environment: LOCAL_MACHINE
	- distributed_type: MULTI_GPU
	- mixed_precision: fp16
	- use_cpu: False
	- debug: False
	- num_processes: 2
	- machine_rank: 0
	- num_machines: 2
	- gpu_ids: all
	- main_process_ip: 21.6.90.139
	- main_process_port: 7890
	- rdzv_backend: static
	- same_network: True
	- main_training_function: main
	- downcast_bf16: no
	- tpu_use_cluster: False
	- tpu_use_sudo: False
	- tpu_env: []
```
