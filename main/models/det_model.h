#pragma once
extern const unsigned char det_model[];
extern const unsigned int det_model_len;

// Optimized Per-Class Confidence Thresholds for ESP32-S3 (Profile 1: High Recall)
// bottle: 0.250, cup: 0.275, phone: 0.375, book: 0.275, mouse: 0.300, box: 0.250, toy_car: 0.225
static const float CLASS_THRESH[7] = {0.250f, 0.275f, 0.375f, 0.275f, 0.300f, 0.250f, 0.225f};
