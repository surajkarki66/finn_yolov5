#########################################################
# Quantized Models
#########################################################
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v1/conv/4w4a/yolov1-tiny-quant.yaml --weights '' --batch-size 128 --epochs 900 --hyp data/hyps/hyp.scratch-low.yaml
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v1/conv/4w4a/yolov1-tiny-quant.yaml --weights '' --batch-size 128 --epochs 900 --hyp data/hyps/hyp.scratch.yaml
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v1/yolov1-tiny.yaml --weights '' --batch-size 128 --epochs 900 --hyp data/hyps/hyp.scratch.yaml
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v1/yolov1-tiny.yaml --weights '' --batch-size 128 --epochs 900 --hyp data/hyps/hyp.scratch-low.yaml
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/conv/4w4a/yolov3-tiny-quant.yaml --weights '' --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch-low.yaml --imgsz 320
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/conv/4w4a/yolov3-tiny-quant.yaml --weights '' --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch-low.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/conv/4w4a/yolov3-tiny-quant.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/conv/4w4a/yolov3n-tiny-quant.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/yolov3-tiny.yaml --weights '' --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch-low.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/yolov3.yaml --weights '' --batch-size 32 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/conv/4w4a/yolov3-tiny-quant-modified.yaml --weights '' --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch-low.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/conv/4w4a/yolov3-tiny-quant-modified.yaml --weights '' --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/yolov3.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/4w4a/original/yolov3-quant.yaml --weights '' --batch-size 16 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/8w8a/original/yolov3-quant.yaml --weights '' --batch-size 16 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/conv/4w4a/original/yolov5s-quant.yaml --weights '' --batch-size 16 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/conv/4w4a/original/yolov5m-quant.yaml --weights '' --batch-size 16 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/conv/4w4a/original/yolov5n-quant.yaml --weights '' --batch-size 16 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/4w4a/original/yolov3n-quant.yaml --weights '' --batch-size 32 --epochs 1 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/yolov3n.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

## New
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/4w4a/no-skip/yolov3n-quant-no-skip.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/8w8a/no-skip/yolov3n-quant-no-skip.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/4w4a/no-skip/yolov3n-sppf-quant-no-skip.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/8w8a/no-skip/yolov3n-sppf-quant-no-skip.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/conv/8w8a/yolov3m-tiny-quant.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/conv/8w8a/no-skip/yolov5n-quant-no-skip.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/conv/8w8a/yolov3s-tiny-quant.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/conv/8w8a/no-skip/yolov5s-quant-no-skip.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/conv/8w8a/yolov3n-tiny-quant.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v1/conv/8w8a/yolov1l-tiny-quant.yaml --weights '' --batch-size 128 --epochs 900 --hyp data/hyps/hyp.scratch.yaml
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/conv/4w4a/yolov3s-tiny-quant.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v1/conv/8w8a/yolov1xl-tiny-quant.yaml --weights '' --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/conv/8w8a/yolov3s-tiny-quant.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v1/conv/8w8a/yolov1-tiny-quant.yaml --weights '' --batch-size 128 --epochs 900 --hyp data/hyps/hyp.scratch.yaml
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v1/conv/4w4a/yolov1l-tiny-quant.yaml --weights '' --batch-size 128 --epochs 900 --hyp data/hyps/hyp.scratch.yaml
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/conv/8w8a/yolov3l-tiny-quant.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v1/yolov1l-tiny-quant_8w8a.yaml --weights '' --batch-size 128 --epochs 900 --hyp data/hyps/hyp.scratch.yaml
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/conv/8w8a/yolov3xl-tiny-quant.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v1/conv/4w4a/yolov1s-tiny-quant.yaml --weights '' --batch-size 128 --epochs 900 --hyp data/hyps/hyp.scratch.yaml
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/8w8a/no-skip/yolov3s-quant-no-skip.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/conv/4w4a/yolov3l-tiny-quant.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/8w8a/no-skip/yolov3m-quant-no-skip.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/conv/4w4a/yolov3xl-tiny-quant.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/8w8a/no-skip/yolov3s-sppf-quant-no-skip.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/4w4a/no-skip/yolov3s-quant-no-skip.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v1/conv/8w8a/yolov1n-tiny-quant.yaml --weights '' --batch-size 128 --epochs 900 --hyp data/hyps/hyp.scratch.yaml
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/4w4a/no-skip/yolov3m-quant-no-skip.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/8w8a/no-skip/yolov3m-quant-no-skip_8w8a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/4w4a/no-skip/yolov3s-sppf-quant-no-skip.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/8w8a/no-skip/yolov3s-sppf-quant-no-skip_8w8a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v1/conv/4w4a/yolov1n-tiny-quant.yaml --weights '' --batch-size 128 --epochs 900 --hyp data/hyps/hyp.scratch.yaml
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v1/conv/8w8a/yolov1n-tiny-quant_8w8a.yaml --weights '' --batch-size 128 --epochs 900 --hyp data/hyps/hyp.scratch.yaml

#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v1/conv/8w8a/yolov1-tiny-quant_8w8a.yaml --weights '' --batch-size 128 --epochs 900 --hyp data/hyps/hyp.scratch.yaml
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v1/conv/8w8a/yolov1s-tiny-quant_8w8a.yaml --weights '' --batch-size 128 --epochs 900 --hyp data/hyps/hyp.scratch.yaml
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v1/conv/8w8a/yolov1m-tiny-quant_8w8a.yaml --weights '' --batch-size 128 --epochs 900 --hyp data/hyps/hyp.scratch.yaml
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v1/conv/8w8a/yolov1l-tiny-quant_8w8a.yaml --weights '' --batch-size 128 --epochs 900 --hyp data/hyps/hyp.scratch.yaml
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v1/conv/8w8a/yolov1xl-tiny-quant_8w8a.yaml --weights '' --batch-size 128 --epochs 900 --hyp data/hyps/hyp.scratch.yaml

#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/4w4a/no-skip/yolov3m-sppf-quant-no-skip.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/8w8a/no-skip/yolov3m-sppf-quant-no-skip_8w8a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/conv/8w8a/no-skip/yolov5m-quant-no-skip_8w8a.yaml --weights '' --batch-size 16 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/conv/4w4a/no-skip/yolov5n-quant-no-skip-single-scale.yaml --weights '' --batch-size 128 --epochs 900 --hyp data/hyps/hyp.scratch-high.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/conv/4w4a/no-skip/yolov5n-quant-no-skip-single-scale.yaml --weights '' --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/yolov3n-quant-no-skip-single-scale_new.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/conv/4w4a/no-skip/yolov5n-quant-no-skip-single-scale.yaml --weights '' --batch-size 128 --epochs 900 --hyp data/hyps/hyp.widerface.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/yolov3n-quant-no-skip-single-scale_new.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/4w4a/no-skip/yolov3n-quant-no-skip-single-scale.yaml --weights '' --batch-size 128 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/4w4a/no-skip/yolov3n-quant-no-skip-single-scale.yaml --weights '' --batch-size 128 --epochs 900 --hyp data/hyps/hyp.scratch-high.yaml --imgsz 416


# DWS
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/dws/4w4a/normal/yolov5n-quant-dw.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/dws/4w4a/normal/yolov5s-quant-dw.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/dws/4w4a/no-skip/yolov5n-quant-no-skip-dw.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/dws/4w4a/no-skip/yolov5s-quant-no-skip-dw.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/dws/4w4a/no-skip/yolov5m-quant-no-skip-dw.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/dws/8w8a/no-skip/yolov5n-quant-no-skip-dw.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/dws/8w8a/no-skip/yolov5s-quant-no-skip-dw.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/dws/8w8a/no-skip/yolov5m-quant-no-skip-dw.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/dw/4w4a/no-skip/yolov3n-quant-no-skip-dw.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/dw/4w4a/no-skip/yolov3s-quant-no-skip-dw.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/dw/4w4a/no-skip/yolov3m-quant-no-skip-dw.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/dws/4w4a/yolov3n-tiny-quant-dw.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/dws/4w4a/yolov3s-tiny-quant-dw.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/dws/4w4a/yolov3m-tiny-quant-dw.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/dws/4w4a/yolov3l-tiny-quant-dw.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/dws/4w4a/yolov3xl-tiny-quant-dw.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/dws/8w8a/yolov3n-tiny-quant-dw.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/dws/8w8a/yolov3s-tiny-quant-dw.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/dws/8w8a/yolov3m-tiny-quant-dw.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/dws/8w8a/yolov3l-tiny-quant-dw.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v1/dw/4w4a/yolov1-tiny-quant-dw.yaml --weights '' --batch-size 128 --epochs 900 --hyp data/hyps/hyp.scratch.yaml
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v1/dw/8w8a/yolov1-tiny-quant-dw.yaml --weights '' --batch-size 128 --epochs 900 --hyp data/hyps/hyp.scratch.yaml


#########################################################
# Floating-point Models
#########################################################

## YOLOv1-tiny
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v1/conv/fp_model/yolov1-tiny.yaml --weights '' --batch-size 128 --epochs 900 --hyp data/hyps/hyp.scratch.yaml
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v1/dws/fp_model/yolov1-tiny-dw.yaml --weights '' --batch-size 128 --epochs 900 --hyp data/hyps/hyp.scratch.yaml

## YOLOv3-tiny
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/conv/fp_model/yolov3n-tiny.yaml --weights '' --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/dws/fp_model/yolov3n-tiny-dw.yaml --weights '' --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml

## YOLOv3
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/fp_model/no-skip/yolov3n.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/fp_model/original/yolov3n.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml

## YOLOv5
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/conv/fp_model/no-skip/yolov5n.yaml --weights ./yolov5u.pt --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/dws/fp_model/no-skip/yolov5n-dw.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/conv/fp_model/original/yolov5n.yaml --weights ./yolov5u.pt --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/dws/fp_model/original/yolov5n-dw.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml

#########################################################
# Finetuning Quantized Models
#########################################################

## YOLOv3-tiny
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/conv/4w4a/yolov3n-tiny-quant.yaml --weights ./yolov3n-tiny.pt --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/dws/4w4a/yolov3n-tiny-quant-dw.yaml --weights ./yolov3n-tiny-dw.pt --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml

##YOLOv3
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/4w4a/no-skip/yolov3n-quant-no-skip.yaml --weights ./yolov3.pt --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml

## YOLOv5
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/conv/4w4a/no-skip/yolov5n-quant-no-skip.yaml --weights ./yolov5n.pt --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/dws/4w4a/no-skip/yolov5n-quant-no-skip-dw.yaml --weights ./best.pt --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml


#########################################################
# Hybrid YOLO5 Experimental Models
#########################################################

#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/dws/exp/yolov5n-quant-2w4a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/dws/exp/yolov5n-quant-3w5a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/dws/exp/yolov5n-quant-4w2a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/dws/exp/yolov5n-quant-4w4a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/dws/exp/yolov5n-quant-6w4a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/dws/exp/yolov5n-quant-8w3a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

# v5
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/conv/exp/yolov5n-quant-2w4a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/conv/exp/yolov5n-quant-3w5a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/conv/exp/yolov5n-quant-4w2a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/conv/exp/yolov5n-quant-4w4a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/conv/exp/yolov5n-quant-6w4a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v5/conv/exp/yolov5n-quant-8w3a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

# v3tiny
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/conv/exp/yolov3n-tiny-quant-2w4a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/conv/exp/yolov3n-tiny-quant-3w5a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/conv/exp/yolov3n-tiny-quant-4w2a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/conv/exp/yolov3n-tiny-quant-4w4a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/conv/exp/yolov3n-tiny-quant-6w4a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/conv/exp/yolov3n-tiny-quant-8w3a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

# v3tiny dws
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/dws/exp/yolov3n-tiny-quant-dw-2w4a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/dws/exp/yolov3n-tiny-quant-dw-3w5a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/dws/exp/yolov3n-tiny-quant-dw-4w2a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/dws/exp/yolov3n-tiny-quant-dw-4w4a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/dws/exp/yolov3n-tiny-quant-dw-6w4a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3tiny/dws/exp/yolov3n-tiny-quant-dw-8w3a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

# v3
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/exp/yolov3n-quant-2w4a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/exp/yolov3n-quant-3w5a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/exp/yolov3n-quant-4w2a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/exp/yolov3n-quant-4w4a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/exp/yolov3n-quant-6w4a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data data/hpd2_modified.yaml --cfg models/hub/v3/conv/exp/yolov3n-quant-8w3a.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

# COCO-YOLOv3-tiny
#python3 train.py --data coco.yaml --cfg models/hub/v3tiny/conv/4w4a/yolov3n-tiny-quant.yaml --weights '' --batch-size 32 --epochs 300 --hyp data/hyps/hyp.scratch.yaml
#python3 train.py --data coco.yaml --cfg models/hub/v3tiny/conv/8w8a/yolov3n-tiny-quant.yaml --weights '' --batch-size 32 --epochs 300 --hyp data/hyps/hyp.scratch.yaml

# COCO-YOLOv5
#python3 train.py --data coco.yaml --cfg models/hub/v5/conv/exp/yolov5n-quant-4w4a.yaml --weights '' --batch-size 32 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

# VOC-YOLOv5
#python3 train.py --data VOC.yaml --cfg models/hub/v5/conv/exp/yolov5n-quant-4w4a.yaml --weights '' --batch-size 32 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

#########################################################
# OBB Experimental Models
#########################################################

# DIOR-R-YOLOv3ntiny
#python3 train.py --data ./data/YOLODIOR-R/data.yaml --cfg models/hub/v3tiny/conv/exp/yolov3n-tiny-obb-quant-4w4a.yaml --weights ./best_dior_yolov3tiny.pt --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

# DIOR-R-YOLOv5n
#python3 train.py --data ./data/YOLODIOR-R/data.yaml --cfg models/hub/v5/conv/exp/yolov5n-obb-quant-4w4a.yaml --weights ./best_dior_yolov5.pt --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

# DOTA-YOLOv3n-tiny
#python3 train.py --data ./data/DOTA/data.yaml --cfg models/hub/v3tiny/conv/exp/yolov3n-tiny-obb-quant-4w4a.yaml --weights ./best_yolov3n_tiny_dota.pt --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

# DOTA-YOLOv5n
#python3 train.py --data ./data/DOTA/data.yaml --cfg models/hub/v5/conv/exp/yolov5n-obb-quant-4w4a.yaml --weights ./best_yolov5n_dota.pt --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

# fisheye8k-YOLOv3ntiny
#python3 train.py --data ./data/fisheye8k/data.yaml --cfg models/hub/v3tiny/conv/exp/yolov3n-tiny-obb-quant-4w4a.yaml --weights ./best_yolov3n_fisheye8k.pt --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

# fisheye8k-YOLOv5n
#python3 train.py --data ./data/fisheye8k/data.yaml --cfg models/hub/v5/conv/exp/yolov5n-obb-quant-4w4a.yaml --weights ./best_yolov5n_fisheye8k.pt --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

# Loaf
#python3 train.py --data ./data/loaf/data.yaml --cfg models/hub/v3tiny/conv/exp/yolov3n-tiny-obb-quant-4w4a.yaml --weights runs/yolov3-tiny_float_loaf/exp/weights/best.pt --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data ./data/loaf/data.yaml --cfg models/hub/v3tiny/conv/exp/yolov3n-tiny-obb-quant-4w4a.yaml --weights '' --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416 
#python3 train.py --data ./data/loaf/data.yaml --cfg models/hub/v5/conv/exp/yolov5n-obb-quant-4w4a.yaml --weights ''  --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data ./data/loaf/data.yaml --cfg models/hub/v5/conv/exp/yolov5n-obb-quant-4w4a.yaml --weights runs/yolov5n_float_loaf/exp/weights/best.pt  --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

# HPD2_Modified
#python3 train.py --data ./data/hpd2_modified_obb/data.yaml --cfg models/hub/v3tiny/conv/exp/yolov3n-tiny-obb-quant-4w4a.yaml --weights runs/train/exp/weights/best.pt --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data ./data/hpd2_modified_obb/data.yaml --cfg models/hub/v3tiny/conv/exp/yolov3n-tiny-obb-quant-4w4a.yaml --weights '' --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data ./data/hpd2_modified_obb/data.yaml --cfg models/hub/v5/conv/exp/yolov5n-obb-quant-4w4a.yaml --weights runs/train/exp/weights/best.pt  --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data ./data/hpd2_modified_obb/data.yaml --cfg models/hub/v5/conv/exp/yolov5n-obb-quant-4w4a.yaml --weights ''  --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

# PMOF
#python3 train.py --data ./data/PMOF_416/data.yaml --cfg models/hub/v3tiny/conv/exp/yolov3n-tiny-obb-quant-4w4a.yaml --weights runs/yolov3-tiny_float_pmof/exp/weights/best.pt --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data ./data/PMOF_416/data.yaml --cfg models/hub/v3tiny/conv/exp/yolov3n-tiny-obb-quant-4w4a.yaml --weights '' --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416 
#python3 train.py --data ./data/PMOF_416/data.yaml --cfg models/hub/v5/conv/exp/yolov5n-obb-quant-4w4a.yaml --weights ''  --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data ./data/PMOF_416/data.yaml --cfg models/hub/v5/conv/exp/yolov5n-obb-quant-4w4a.yaml --weights runs/yolov5n_float_pmof/exp/weights/best.pt  --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

# PMOF - Augmentation
#python3 train.py --data ./data/PMOF_aug_416/data.yaml --cfg models/hub/v3tiny/conv/exp/yolov3n-tiny-obb-quant-4w4a.yaml --weights runs/yolov3-tiny_float_pmof_aug/exp/weights/best.pt --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data ./data/PMOF_aug_416/data.yaml --cfg models/hub/v3tiny/conv/exp/yolov3n-tiny-obb-quant-4w4a.yaml --weights '' --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416 
#python3 train.py --data ./data/PMOF_aug_416/data.yaml --cfg models/hub/v5/conv/exp/yolov5n-obb-quant-4w4a.yaml --weights ''  --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data ./data/PMOF_aug_416/data.yaml --cfg models/hub/v5/conv/exp/yolov5n-obb-quant-4w4a.yaml --weights runs/yolov5n_float_pmof_aug/exp/weights/best.pt  --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

# PMOF+CEPDOF
#python3 train.py --data ./data/PMOF+CEPDOF_416/data.yaml --cfg models/hub/v3tiny/conv/exp/yolov3n-tiny-obb-quant-4w4a.yaml --weights runs/yolov3-tiny_float_pmof+cepdof/exp/weights/best.pt --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data ./data/PMOF+CEPDOF_416/data.yaml --cfg models/hub/v3tiny/conv/exp/yolov3n-tiny-obb-quant-4w4a.yaml --weights '' --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416 
#python3 train.py --data ./data/PMOF+CEPDOF_416/data.yaml --cfg models/hub/v5/conv/exp/yolov5n-obb-quant-4w4a.yaml --weights ''  --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data ./data/PMOF+CEPDOF_416/data.yaml --cfg models/hub/v5/conv/exp/yolov5n-obb-quant-4w4a.yaml --weights runs/yolov5n_float_pmof+cepdof/exp/weights/best.pt  --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

# PMOF+CEPDOF - Augmentation
#python3 train.py --data ./data/PMOF+CEPDOF_aug_416/data.yaml --cfg models/hub/v3tiny/conv/exp/yolov3n-tiny-obb-quant-4w4a.yaml --weights runs/yolov3-tiny_float_pmof+cepdof_aug/exp/weights/best.pt --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data ./data/PMOF+CEPDOF_aug_416/data.yaml --cfg models/hub/v3tiny/conv/exp/yolov3n-tiny-obb-quant-4w4a.yaml --weights '' --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416 
#python3 train.py --data ./data/PMOF+CEPDOF_aug_416/data.yaml --cfg models/hub/v5/conv/exp/yolov5n-obb-quant-4w4a.yaml --weights ''  --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data ./data/PMOF+CEPDOF_aug_416/data.yaml --cfg models/hub/v5/conv/exp/yolov5n-obb-quant-4w4a.yaml --weights runs/yolov5n_float_pmof+cepdof_aug/exp/weights/best.pt  --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

# PMOF+CEPDOF, HABOF
#python3 train.py --data ./data/PMOF+CEPDOF+withHABOF/data.yaml --cfg models/hub/v3tiny/conv/exp/yolov3n-tiny-obb-quant-4w4a.yaml --weights runs/yolov3-tiny_float_pmof+cepdof+habof/exp/weights/best.pt --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data ./data/PMOF+CEPDOF+withHABOF/data.yaml --cfg models/hub/v3tiny/conv/exp/yolov3n-tiny-obb-quant-4w4a.yaml --weights '' --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416 
#python3 train.py --data ./data/PMOF+CEPDOF+withHABOF/data.yaml --cfg models/hub/v5/conv/exp/yolov5n-obb-quant-4w4a.yaml --weights ''  --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data ./data/PMOF+CEPDOF+withHABOF/data.yaml --cfg models/hub/v5/conv/exp/yolov5n-obb-quant-4w4a.yaml --weights runs/yolov5n_float_pmof+cepdof+habof/exp/weights/best.pt  --batch-size 32 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416


#########################################################
# OBB Floating Point Models
#########################################################

# DIOR-R-YOLOv3ntiny
#python3 train.py --data ./data/YOLODIOR-R/data.yaml --cfg models/hub/v3tiny/conv/fp_model/yolov3n-tiny-obb.yaml --weights '' --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

# DIOR-R-YOLOv5n
#python3 train.py --data ./data/YOLODIOR-R/data.yaml --cfg models/hub/v5/conv/fp_model/no-skip/yolov5n-obb.yaml --weights '' --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

# fisheye8k-YOLOv3ntiny
#python3 train.py --data ./data/fisheye8k/data.yaml --cfg models/hub/v3tiny/conv/fp_model/yolov3n-tiny-obb.yaml --weights '' --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

# fisheye8k-YOLOv5n
#python3 train.py --data ./data/fisheye8k/data.yaml --cfg models/hub/v5/conv/fp_model/no-skip/yolov5n-obb.yaml --weights '' --batch-size 32 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

# Dota-YOLOv3ntiny
#python3 train.py --data ./data/DOTA/data.yaml --cfg models/hub/v3tiny/conv/fp_model/yolov3n-tiny-obb.yaml --weights '' --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

# Dota-YOLOv5n
#python3 train.py --data ./data/DOTA/data.yaml --cfg models/hub/v5/conv/fp_model/no-skip/yolov5n-obb.yaml --weights '' --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

# HPD2_modified
#python3 train.py --data ./data/hpd2_modified_obb/data.yaml --cfg models/hub/v3tiny/conv/fp_model/yolov3n-tiny-obb.yaml --weights '' --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416
#python3 train.py --data ./data/hpd2_modified_obb/data.yaml --cfg models/hub/v5/conv/fp_model/no-skip/yolov5n-obb.yaml --weights '' --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416

# LOAF
#python3 train.py --data ./data/loaf/data.yaml --cfg models/hub/v3tiny/conv/fp_model/yolov3n-tiny-obb.yaml --weights '' --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416 --project runs/yolov3-tiny_float_loaf
#python3 train.py --data ./data/loaf/data.yaml --cfg models/hub/v5/conv/fp_model/no-skip/yolov5n-obb.yaml --weights '' --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416 --project runs/yolov5n_float_loaf

# PMOF
#python3 train.py --data ./data/PMOF_416/data.yaml --cfg models/hub/v3tiny/conv/fp_model/yolov3n-tiny-obb.yaml --weights '' --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416 --project runs/yolov3-tiny_float_pmof
#python3 train.py --data ./data/PMOF_416/data.yaml --cfg models/hub/v5/conv/fp_model/no-skip/yolov5n-obb.yaml --weights '' --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416 --project runs/yolov5n_float_pmof

# PMOF - Augmentation
#python3 train.py --data ./data/PMOF_aug_416/data.yaml --cfg models/hub/v3tiny/conv/fp_model/yolov3n-tiny-obb.yaml --weights '' --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416 --project runs/yolov3-tiny_float_pmof_aug
#python3 train.py --data ./data/PMOF_aug_416/data.yaml --cfg models/hub/v5/conv/fp_model/no-skip/yolov5n-obb.yaml --weights '' --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416 --project runs/yolov5n_float_pmof_aug

# PMOF+CEPDOF
#python3 train.py --data ./data/PMOF+CEPDOF_416/data.yaml --cfg models/hub/v3tiny/conv/fp_model/yolov3n-tiny-obb.yaml --weights '' --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416 --project runs/yolov3-tiny_float_pmof+cepdof
#python3 train.py --data ./data/PMOF+CEPDOF_416/data.yaml --cfg models/hub/v5/conv/fp_model/no-skip/yolov5n-obb.yaml --weights '' --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416 --project runs/yolov5n_float_pmof+cepdof

# PMOF+CEPDOF - Augmentation
#python3 train.py --data ./data/PMOF+CEPDOF_aug_416/data.yaml --cfg models/hub/v3tiny/conv/fp_model/yolov3n-tiny-obb.yaml --weights '' --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416 --project runs/yolov3-tiny_float_pmof+cepdof_aug
#python3 train.py --data ./data/PMOF+CEPDOF_aug_416/data.yaml --cfg models/hub/v5/conv/fp_model/no-skip/yolov5n-obb.yaml --weights '' --batch-size 64 --epochs 300 --hyp data/hyps/hyp.scratch.yaml --imgsz 416 --project runs/yolov5n_float_pmof+cepdof_aug

# PMOF+CEPDOF, HABOF
#python3 train.py --data ./data/PMOF+CEPDOF+withHABOF/data.yaml --cfg models/hub/v3tiny/conv/fp_model/yolov3n-tiny-obb.yaml --weights '' --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416 --project runs/yolov3-tiny_float_pmof+cepdof+habof
#python3 train.py --data ./data/PMOF+CEPDOF+withHABOF/data.yaml --cfg models/hub/v5/conv/fp_model/no-skip/yolov5n-obb.yaml --weights '' --batch-size 64 --epochs 900 --hyp data/hyps/hyp.scratch.yaml --imgsz 416 --project runs/yolov5n_float_pmof+cepdof+habof
