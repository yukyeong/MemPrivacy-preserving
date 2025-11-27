cd src
python -m training.main_kd \
    --save-frequency 1 \
    --zeroshot-frequency 1 \
    --report-to tensorboard \
    --train-data="[path/to/MemPrivacy-preserving/]datasets/CC3M,[path/to/MemPrivacy-preserving/]datasets/CC12M"  \
    --val-data="[path/to/MemPrivacy-preserving/]datasets/cc3m_val"  \
    --data-root [path/to/MemPrivacy-preserving/]datasets/CC3M,[path/to/MemPrivacy-preserving/]datasets/CC12M \
    --val-data-root [path/to/MemPrivacy-preserving/]datasets/cc3m_val \
    --csv-img-key filepath \
    --csv-caption-key title \
    --imagenet-val=path/to/imagenet/val/ \
    --warmup 10000 \
    --batch-size=32 \
    --lr=1e-3 \
    --wd=0.1 \
    --epochs 32 \
    --workers=2 \
    --model ViT-T-16 \
    --t-model ViT-B-16 \
    --t-model-checkpoint ./pretrained_models/vit_b_16.pt \
    --logs path/to/logs/ \
    --alpha_fd_loss 2000. \
    --tag distill-new 

    