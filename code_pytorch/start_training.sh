#!/bin/bash
# 服务器端启动训练脚本

echo "========================================="
echo "光照方向估计 - 训练启动脚本"
echo "========================================="

# 检查CUDA
echo -e "\n[1/5] 检查CUDA环境..."
nvidia-smi

# 检查Python环境
echo -e "\n[2/5] 检查Python环境..."
python --version
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}')"

# 检查数据集
echo -e "\n[3/5] 检查数据集..."
if [ -d "../dataset/SynthStreetPublic" ]; then
    echo "✅ 数据集存在"
    ls -lh ../dataset/SynthStreetPublic/ | head -n 10
else
    echo "❌ 数据集不存在，请先上传！"
    exit 1
fi

# 创建模型目录
echo -e "\n[4/5] 创建模型保存目录..."
mkdir -p ./models_fixed

# 启动训练
echo -e "\n[5/5] 启动训练..."
echo "命令: python train_light_normals_fusion.py --dataset_folder ../dataset/SynthStreetPublic --model_dir ./models_fixed --batch_size 16 --epochs 50 --fusion --architecture inception --workers 4"
echo ""
read -p "按Enter开始训练，或Ctrl+C取消..."

nohup python train_light_normals_fusion.py \
    --dataset_folder ../dataset/SynthStreetPublic \
    --model_dir ./models_fixed \
    --batch_size 16 \
    --epochs 50 \
    --fusion \
    --architecture inception \
    --workers 4 \
    > training.log 2>&1 &

PID=$!
echo ""
echo "✅ 训练已在后台启动！"
echo "进程ID: $PID"
echo "日志文件: training.log"
echo ""
echo "查看训练进度："
echo "  tail -f training.log"
echo ""
echo "停止训练："
echo "  kill $PID"
