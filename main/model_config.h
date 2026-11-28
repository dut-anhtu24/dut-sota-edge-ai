#pragma once
/* Cau hinh model (cung kieu esp32_c_infer_script). Doi ten mang theo file .h trong main/models/ */
#include "det_model.h"
#include "textcnn_model.h"
#include "vocab.h"

#define DET_MODEL_DATA   det_model        /* mang trong det_model.cc */
#define TXT_MODEL_DATA   textcnn_model    /* mang trong textcnn_model.cc */
#define VOCAB_DATA       vocab            /* vocab.cc: vocab[k] co token id k+2 */
#define VOCAB_LEN        vocab_len

#define DET_ARENA_KB     2048   /* PSRAM; YOLOMicroESP32 INT8 Est Peak 1288 KB */
#define TXT_ARENA_KB     128
#define CONF_THRESH      0.35f  /* optimal for Model 5: filters phantom noise while retaining all real objects */
#define NMS_IOU          0.35f  /* tighter IoU suppresses duplicate adjacent grid cell detections */

/* Dung cac op 2 model dang dung (doc tu file .tflite). Doi model -> AllocateTensors loi se bao op thieu */
#define RESOLVER_SIZE    18
#define REGISTER_OPS(r) do { \
    (r).AddConv2D(); (r).AddDepthwiseConv2D(); (r).AddMaxPool2D();                          \
    (r).AddConcatenation(); (r).AddResizeNearestNeighbor();       /* YOLOMicro detection */ \
    (r).AddLess(); (r).AddCast(); (r).AddMul(); (r).AddAdd();     /* textcnn */             \
    (r).AddGather(); (r).AddTranspose(); (r).AddPad(); (r).AddReshape();                   \
    (r).AddReduceMax(); (r).AddFullyConnected();                                           \
    (r).AddSelectV2(); (r).AddExpandDims(); (r).AddSoftmax();                              \
} while (0)
