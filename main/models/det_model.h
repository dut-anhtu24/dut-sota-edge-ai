#pragma once
extern const unsigned char det_model[];
extern const unsigned int det_model_len;

// Optimized Per-Class Confidence Thresholds for ESP32-S3
static const float CLASS_THRESH[7] = {0.18f, 0.18f, 0.18f, 0.18f, 0.18f, 0.32f, 0.18f};
