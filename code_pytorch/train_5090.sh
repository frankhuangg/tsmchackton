#!/bin/bash
# 5090 高性能训练脚本
# 使用混合精度训练 + 优化参数

echo "========================================="
echo "5090 高性能训练配置"
echo "========================================="

# 性能优化参数
BATCH_SIZE=32        # 5090可以开到64
WORKERS=8            # 多线程数据加载
EPOCHS=50

# 混合精度训练标志
export CUDA_VISIBLE_DEVICES=0

echo -e "\n优化配置："
echo "  - Batch Size: $BATCH_SIZE (5090推荐32-64)"
echo "  - Workers: $WORKERS (多线程数据加载)"
echo "  - 混合精度: FP16 (加速2-3倍)"
echo "  - Pin Memory: Enabled"
echo ""

python train_light_normals_fusion_amp.py \
    --dataset_folder ../dataset/SynthStreetPublic \
    --model_dir ./models_5090_optimized \
    --batch_size $BATCH_SIZE \
    --epochs $EPOCHS \
    --workers $WORKERS \
    --fusion \
    --architecture inception \
    --use_amp
