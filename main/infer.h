#pragma once
#include "logic.h"

#ifdef __cplusplus
extern "C" {
#endif

#define IMG_W 320
#define IMG_H 240
#define IMG_BYTES (IMG_W * IMG_H * 3)

int infer_init(void);                                  /* 0 = ok */
int infer_detect(const uint8_t *rgb, det_t *out, int max);   /* rgb 320x240 RGB888, dung CONF_THRESH mac dinh */
int infer_detect_conf(const uint8_t *rgb, det_t *out, int max, float conf_thresh); /* tuy chinh conf */
int infer_detect_thresh(const uint8_t *rgb, det_t *out, int max, const float *class_th); /* tuy chinh tung class */
int infer_intent(const char *norm_q);                  /* index INTENT_NAMES, <0 loi */
int infer_intent_ex(const char *norm_q, int *out_cls); /* tra ve intent, *out_cls = 0..NUM_CLASSES (NONE=NUM_CLASSES, -1 neu khong co head 2) */

#ifdef __cplusplus
}
#endif
