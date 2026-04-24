# python main.py --config config/traffic/deepAR_24_30_50_1.yaml --mode all


# python main.py --config config/etth1/patchTST_24_25_24_1.yaml --mode all

# # 测试3：直接修改config对象
# from omegaconf import OmegaConf

# cfg = OmegaConf.load("config/etth1/patchTST_24_25_24_1.yaml")
# cfg.mean_model.max_epochs = 51
# cfg.log_model.max_epochs = 51

# print(OmegaConf.to_yaml(cfg))

#!/bin/bash

# # ========== 修改这里的值 ==========
# # 只想要 51 和 100
# for epochs in 51 100; do
# # 或者用连续范围: for epochs in {50..54}; do
# # 或者用数组: for epochs in 50 51 75 100 150; do
# # ================================

# for epochs in {50..54}; do (设置参数不能有空格)

log_epochs=88

for mean_epochs in 9999 9; do
    echo "Running with mean_epochs=$mean_epochs, log_epochs=$log_epochs"
    
    python ../main.py \
        --config ../config/etth1/patchTST_24_25_24_1.yaml \
        --mode all \
        --mean-epochs $mean_epochs \
        --log-epochs $log_epochs
done