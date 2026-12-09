// mlp.h -- runs the gesture model on the board. Read this file: it is the whole "runtime".
//
// The numbers come from model.h, which export_model.py writes from YOUR .npz file.
// The same file runs a float model or an integer one; model.h decides (MODEL_INT8 = 0 or 1).
//
// INTEGER INFERENCE, step by step (the same maths as your int_forward() in NumPy):
//   1. normalise each reading with the training mean and std of its channel (ax ay az gx gy gz)
//   2. quantise:  q = round(x / IN_SCALE), clamped to -127..127                 -> int8
//   3. every layer:  acc = bias_q + sum(w_q * a_q)                               -> int32, exact
//   4. hidden layers: a = round(acc * REQUANT[layer]), clamped to 0..127        -> ReLU and back to int8
//        REQUANT[layer] = in_scale * w_scale / next layer's in_scale
//   5. last layer: score = acc * OUT_SCALE (only to send readable scores; argmax needs no scaling)
// "round" is floor(x + 0.5) in float32, so your NumPy version can match the board exactly.
//
// THREE KERNELS for the hidden layers of an int8 model (KERNEL command):
//   c      the plain loop below, written for you to read
//   ansi   Espressif's ESP-NN library, portable C version
//   simd   Espressif's ESP-NN library, ESP32-S3 version using the chip's vector instructions
// ESP-NN does step 4 with a fixed-point multiplier (an int32 and a shift) instead of a float.
// mlpBegin() converts REQUANT into that form. The last layer always uses the plain loop.
//
// THREE PLACES for the weights (PLACE command): flash (where the upload put them), or a copy
// in internal SRAM, or a copy in external PSRAM.
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "esp_heap_caps.h"
#include "model.h"
#if MODEL_INT8
#include "esp_nn.h"           // comes with the ESP32 Arduino core
typedef int8_t wtype_t;
typedef int32_t btype_t;
#else
typedef float wtype_t;
typedef float btype_t;
#endif

static const int MLP_IN = MLP_SIZES[0];
enum Kernel { K_C = 0, K_ANSI = 1, K_SIMD = 2 };
static const char *KERNEL_NAMES[] = {"c", "ansi", "simd"};
static Kernel kernel = K_C;
static char placeName[8] = "flash";
static const wtype_t *Wp[MLP_N_LAYERS];             // where the weights are read from right now
static const btype_t *Bp[MLP_N_LAYERS];
static uint8_t *placeBlock = nullptr;                // the SRAM or PSRAM copy, if any
#if MODEL_INT8
static int32_t qMult[MLP_N_LAYERS], qShift[MLP_N_LAYERS];
#endif

static size_t mlpWeightBytes() {
  size_t n = 0;
  for (int l = 0; l < MLP_N_LAYERS; l++)
    n += (size_t)MLP_SIZES[l] * MLP_SIZES[l + 1] * sizeof(wtype_t) + (size_t)MLP_SIZES[l + 1] * sizeof(btype_t);
  return n;
}

static void mlpBegin() {
  for (int l = 0; l < MLP_N_LAYERS; l++) { Wp[l] = MLP_W[l]; Bp[l] = MLP_B[l]; }
#if MODEL_INT8
  for (int l = 0; l < MLP_N_LAYERS - 1; l++) {         // float multiplier -> int32 multiplier + shift
    int e; double q = frexp((double)REQUANT[l], &e);   // REQUANT = q * 2^e, 0.5 <= q < 1
    int64_t m = llround(q * 2147483648.0);
    if (m == 2147483648LL) { m /= 2; e++; }
    qMult[l] = (int32_t)m; qShift[l] = e;
  }
#endif
}

// copy the weights to "sram" or "psram", or go back to "flash". Returns "" or an error text.
static const char *mlpPlace(const char *where, size_t *largest) {
  uint32_t caps = !strcmp(where, "sram") ? (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)
                : !strcmp(where, "psram") ? (MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) : 0;
  if (strcmp(where, "flash") && !caps) return "place must be flash, sram or psram";
  heap_caps_free(placeBlock); placeBlock = nullptr;
  for (int l = 0; l < MLP_N_LAYERS; l++) { Wp[l] = MLP_W[l]; Bp[l] = MLP_B[l]; }
  strcpy(placeName, "flash");
  if (!caps) return "";
  size_t need = mlpWeightBytes() + 16 * 2 * MLP_N_LAYERS;
  *largest = heap_caps_get_largest_free_block(caps);
  placeBlock = (uint8_t *)heap_caps_aligned_alloc(16, need, caps);
  if (!placeBlock) return "not enough free memory there";
  uint8_t *p = placeBlock;
  for (int l = 0; l < MLP_N_LAYERS; l++) {
    size_t nw = (size_t)MLP_SIZES[l] * MLP_SIZES[l + 1] * sizeof(wtype_t), nb = (size_t)MLP_SIZES[l + 1] * sizeof(btype_t);
    memcpy(p, MLP_W[l], nw); Wp[l] = (const wtype_t *)p; p += (nw + 15) & ~(size_t)15;
    memcpy(p, MLP_B[l], nb); Bp[l] = (const btype_t *)p; p += (nb + 15) & ~(size_t)15;
  }
  strcpy(placeName, where);
  return "";
}

static inline float normReading(const int16_t *x, int i) {
  int c = i % MODEL_CH;                                 // readings arrive sample by sample, MODEL_CH per sample
  return ((float)x[i] - NORM_MU[c]) / NORM_SD[c];
}

#if MODEL_INT8
static void mlpRun(const int16_t *x, float *scores) {
  alignas(16) static int8_t bufA[1024], bufB[1024];
  int8_t *in = bufA, *out = bufB;
  for (int i = 0; i < MLP_IN; i++) {
    float q = floorf(normReading(x, i) / IN_SCALE + 0.5f);
    in[i] = (int8_t)(q < -127 ? -127 : q > 127 ? 127 : q);
  }
  for (int l = 0; l < MLP_N_LAYERS; l++) {
    const int nin = MLP_SIZES[l], nout = MLP_SIZES[l + 1];
    const int8_t *W = Wp[l]; const int32_t *B = Bp[l];
    bool last = (l == MLP_N_LAYERS - 1);
    if (!last && kernel == K_ANSI) {
      esp_nn_fully_connected_s8_ansi(in, 0, nin, W, 0, B, out, nout, 0, qShift[l], qMult[l], 0, 127);
    } else if (!last && kernel == K_SIMD) {
      esp_nn_fully_connected_s8_esp32s3(in, 0, nin, W, 0, B, out, nout, 0, qShift[l], qMult[l], 0, 127);
    } else {
      for (int o = 0; o < nout; o++) {                  // the plain loop
        int32_t acc = B[o];
        const int8_t *w = W + (size_t)o * nin;
        for (int i = 0; i < nin; i++) acc += (int32_t)w[i] * (int32_t)in[i];
        if (!last) {
          float y = floorf((float)acc * REQUANT[l] + 0.5f);
          out[o] = (int8_t)(y < 0 ? 0 : y > 127 ? 127 : y);
        } else {
          scores[o] = (float)acc * OUT_SCALE;
        }
      }
    }
    int8_t *t = in; in = out; out = t;
  }
}
#else
static void mlpRun(const int16_t *x, float *scores) {
  static float bufA[1024], bufB[1024];
  float *in = bufA, *out = bufB;
  for (int i = 0; i < MLP_IN; i++) in[i] = normReading(x, i);
  for (int l = 0; l < MLP_N_LAYERS; l++) {
    const int nin = MLP_SIZES[l], nout = MLP_SIZES[l + 1];
    const float *W = Wp[l]; const float *B = Bp[l];
    for (int o = 0; o < nout; o++) {
      float acc = B[o];
      const float *w = W + (size_t)o * nin;
      for (int i = 0; i < nin; i++) acc += w[i] * in[i];
      if (l < MLP_N_LAYERS - 1) out[o] = acc > 0 ? acc : 0;
      else scores[o] = acc;
    }
    float *t = in; in = out; out = t;
  }
}
#endif

static size_t mlpRamBytes() { return 2 * 1024 * (MODEL_INT8 ? 1 : 4); }      // the two activation buffers
