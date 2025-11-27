# Remove old experiment directory if it exists
EXPERIMENT_NAME="EfficientNet_B0_cc3m_12m_flickr30k_ep50"
LOG_DIR="[path/to/MemPrivacy-preserving/]logs/${EXPERIMENT_NAME}"
if [ -d "$LOG_DIR" ]; then
    echo "Removing old experiment directory: $LOG_DIR"
    rm -rf "$LOG_DIR"
fi

cd src
/home/august/miniconda3/envs/MemPrivacy-preserving/bin/python -m training.main \
    --save-frequency 1 \
    --zeroshot-frequency 1 \
    --report-to tensorboard \
    --train-data="[path/to/MemPrivacy-preserving/]datasets/Flickr30k_Captains/train" \
    --data-root [path/to/MemPrivacy-preserving/]datasets/Flickr30k_Captains \
    --dataset-type parquet \
    --train-num-samples 29000 \
    --csv-img-key filepath \
    --csv-caption-key title \
    --flickr30k-val=[path/to/MemPrivacy-preserving/]datasets/Flickr30k_Captains/val \
    --warmup 10000 \
    --batch-size=32 \
    --lr=1e-3 \
    --wd=0.1 \
    --epochs 10 \
    --workers=1 \
    --model timm-efficientnet-b0 \
    --logs [path/to/MemPrivacy-preserving/]logs \
    --tag EfficientNet_B0_cc3m_12m_flickr30k_ep50 \
    --resume [path/to/MemPrivacy-preserving/]pretrained_models/EfficientNet-B0_cc3m_12m_ep32.pt \
    --name EfficientNet_B0_cc3m_12m_flickr30k_ep50 \
    --final-model-path [path/to/MemPrivacy-preserving/]results/defense_results/unimodal_student_models/EfficientNet_B0_cc3m_12m_flickr30k_ep50.pt
