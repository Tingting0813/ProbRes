
seeds=(2028)
pro_types=("probres")
# mean_epochs=15  # 固定值！

for seed in "${seeds[@]}"; do
    for pro_type in "${pro_types[@]}"; do
        echo "Running with seed=$seed, pro_type=$pro_type"
        
        python ../main.py \
            --config ../config/sp500/dlinear_test.yaml \
            --seed $seed \
            --pro-type "$pro_type" \
            # --mean-epochs $mean_epochs
    done
done