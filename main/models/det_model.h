#pragma once
extern const unsigned char det_model[];
extern const unsigned int det_model_len;

// Optimized Per-Class Confidence Thresholds for ESP32-S3
static const float CLASS_THRESH[7] = {0.225f, 0.350f, 0.425f, 0.275f, 0.350f, 0.350f, 0.125f};
