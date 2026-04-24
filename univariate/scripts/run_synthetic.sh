# # ========== 修改这里的值 ==========
# # 只想要 51 和 100
# for epochs in 51 100; do
# # 或者用连续范围: for epochs in {50..54}; do
# # 或者用数组: for epochs in 50 51 75 100 150; do
# # ================================

# for epochs in {50..54}; do (设置参数不能有空格)


for seed in 2025; do
    echo "Running with seed=$seed"
    
    python ../main.py \
        --config ../config/synthetic/garch11_deepAR.yaml \
        --seed $seed \
        --prob-type "probres"
done