cd src
python -m training.main_kd \
    --save-frequency 1 \
    --zeroshot-frequency 1 \
    --report-to tensorboard \
    --train-data [path/to/MemPrivacy-preserving/]datasets/Imagenet-1k \
    --val-data [path/to/MemPrivacy-preserving/]datasets/Imagenet-1k/val_organized/ \
    --data-root [path/to/MemPrivacy-preserving/]datasets/Imagenet-1k \
    --val-data-root [path/to/MemPrivacy-preserving/]datasets/Imagenet-1k/val_organized/ \
    --csv-img-key "image_id" \
    --csv-caption-key "caption" \
    --csv-separator "" \
    --imagenet-val=[path/to/MemPrivacy-preserving/]datasets/Imagenet-1k/val_organized/ \
    --warmup 10000 \
    --batch-size 16 \
    --lr=1e-3 \
    --wd=0.1 \
    --epochs 5 \
    --workers=1 \
    --model timm-efficientnet-b0 \
    --t-model Efficientnet_b0 \
    --t-model-checkpoint [path/to/MemPrivacy-preserving/]results/defense_results/unimodal_student_models/Efficientnet_b0_cc3m_12m_imagenet_ep16.pt \
    --logs [path/to/MemPrivacy-preserving/]logs \
    --alpha_ckd_loss 1.0 \
    --alpha_icl_loss 1. \
    --alpha_clastask_loss 1. \
    --t-eval \
    --tag Efficientnet_b0_imagenet_kd

