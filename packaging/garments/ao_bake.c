// Ambient occlusion per vertex, by depth maps from many directions (no GPU, no ray library).
// For each direction d on a sphere: an orthographic z-buffer of every triangle seen along d; a vertex that is the
// nearest surface there is lit from d, weighted |n·d| (cloth is thin, so both faces count).
// Input (stdin, little-endian): int nv, int nf, float pos[nv*3], float nrm[nv*3], int tri[nf*3], int ndirs, int res,
// float eps (negative: only light reaching each surface's front side counts). Output (stdout): float ao[nv] in 0..1.
// Build: gcc -O3 -march=native -ffast-math -o ao_bake ao_bake.c -lm
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void rd(void *p, size_t n) { if (fread(p, 1, n, stdin) != n) { fprintf(stderr, "short read\n"); exit(1); } }

int main(void) {
  int nv, nf, nd, res; float eps;
  rd(&nv, 4); rd(&nf, 4);
  float *P = malloc(sizeof(float) * 3 * nv), *N = malloc(sizeof(float) * 3 * nv);
  int *F = malloc(sizeof(int) * 3 * nf);
  rd(P, 12 * (size_t)nv); rd(N, 12 * (size_t)nv); rd(F, 12 * (size_t)nf);
  rd(&nd, 4); rd(&res, 4); rd(&eps, 4);
  int one_side = eps < 0;  // (a negative allowance: count only light coming to the front of each surface)
  eps = fabsf(eps);
  double *lit = calloc(nv, sizeof(double)), *tot = calloc(nv, sizeof(double));
  float *zb = malloc(sizeof(float) * res * res);
  float *U = malloc(sizeof(float) * nv), *V = malloc(sizeof(float) * nv), *Z = malloc(sizeof(float) * nv);
  float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
  for (int i = 0; i < nv; i++) for (int k = 0; k < 3; k++) { float v = P[i * 3 + k]; if (v < lo[k]) lo[k] = v; if (v > hi[k]) hi[k] = v; }
  float c[3], rad = 0;
  for (int k = 0; k < 3; k++) { c[k] = 0.5f * (lo[k] + hi[k]); float h = 0.5f * (hi[k] - lo[k]); rad += h * h; }
  rad = sqrtf(rad) * 1.02f;
  for (int di = 0; di < nd; di++) {
    // Fibonacci sphere
    float y = 1.0f - 2.0f * (di + 0.5f) / nd, r = sqrtf(fmaxf(0.f, 1 - y * y)), ph = di * 2.39996323f;
    float d[3] = {r * cosf(ph), y, r * sinf(ph)};
    float a[3] = {fabsf(d[1]) < 0.9f ? 0.f : 1.f, fabsf(d[1]) < 0.9f ? 1.f : 0.f, 0.f};
    float e1[3] = {a[1] * d[2] - a[2] * d[1], a[2] * d[0] - a[0] * d[2], a[0] * d[1] - a[1] * d[0]};
    float l1 = sqrtf(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]); for (int k = 0; k < 3; k++) e1[k] /= l1;
    float e2[3] = {d[1] * e1[2] - d[2] * e1[1], d[2] * e1[0] - d[0] * e1[2], d[0] * e1[1] - d[1] * e1[0]};
    float s = (res - 1) / (2 * rad);
    for (int i = 0; i < nv; i++) {
      float q[3] = {P[i * 3] - c[0], P[i * 3 + 1] - c[1], P[i * 3 + 2] - c[2]};
      U[i] = (q[0] * e1[0] + q[1] * e1[1] + q[2] * e1[2] + rad) * s;
      V[i] = (q[0] * e2[0] + q[1] * e2[1] + q[2] * e2[2] + rad) * s;
      Z[i] = q[0] * d[0] + q[1] * d[1] + q[2] * d[2];  // larger = nearer the light
    }
    for (int i = 0; i < res * res; i++) zb[i] = -1e30f;
    for (int f = 0; f < nf; f++) {
      int i0 = F[f * 3], i1 = F[f * 3 + 1], i2 = F[f * 3 + 2];
      float x0 = U[i0], y0 = V[i0], x1 = U[i1], y1 = V[i1], x2 = U[i2], y2 = V[i2];
      float ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
      if (fabsf(ar) < 1e-12f) continue;
      int bx0 = (int)floorf(fminf(x0, fminf(x1, x2))), bx1 = (int)ceilf(fmaxf(x0, fmaxf(x1, x2)));
      int by0 = (int)floorf(fminf(y0, fminf(y1, y2))), by1 = (int)ceilf(fmaxf(y0, fmaxf(y1, y2)));
      if (bx0 < 0) bx0 = 0; if (by0 < 0) by0 = 0; if (bx1 > res - 1) bx1 = res - 1; if (by1 > res - 1) by1 = res - 1;
      for (int py = by0; py <= by1; py++) for (int px = bx0; px <= bx1; px++) {
        float w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) / ar;
        float w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) / ar;
        float w2 = 1 - w0 - w1;
        if (w0 < -0.01f || w1 < -0.01f || w2 < -0.01f) continue;
        float z = w0 * Z[i0] + w1 * Z[i1] + w2 * Z[i2];
        float *t = &zb[py * res + px];
        if (z > *t) *t = z;
      }
    }
    for (int i = 0; i < nv; i++) {
      float nd = N[i * 3] * d[0] + N[i * 3 + 1] * d[1] + N[i * 3 + 2] * d[2];
      float w = one_side ? fmaxf(0.f, nd) : fabsf(nd);
      if (w <= 0) continue;
      int px = (int)(U[i] + 0.5f), py = (int)(V[i] + 0.5f);
      if (px < 0) px = 0; if (py < 0) py = 0; if (px > res - 1) px = res - 1; if (py > res - 1) py = res - 1;
      float best = zb[py * res + px];
      // the allowance grows where the cloth is seen edge-on (its depth changes fast across a pixel)
      float tn = sqrtf(fmaxf(0.f, 1 - w * w)) / fmaxf(w, 0.25f);
      tot[i] += w;
      if (Z[i] >= best - eps - 1.5f * tn / s) lit[i] += w;
    }
  }
  float *out = malloc(sizeof(float) * nv);
  for (int i = 0; i < nv; i++) out[i] = tot[i] > 0 ? (float)(lit[i] / tot[i]) : 1.f;
  fwrite(out, 4, nv, stdout);
  return 0;
}
