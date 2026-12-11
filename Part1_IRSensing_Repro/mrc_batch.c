#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

enum { CARRIERS = 52, SYMBOLS = 250 };

typedef void (*abs_single)(float *, const float *, size_t, size_t, size_t);

/* Partition a prefix ending at index cut. The low bits of each key encode
   symbol order, so every key is unique and a tie keeps the earlier symbol. */
static void select_prefix(uint64_t *keys, int size, int cut)
{
    int left = 0;
    int right = size - 1;
    while (left < right) {
        const uint64_t pivot = keys[left + (right - left) / 2];
        int i = left;
        int j = right;
        while (i <= j) {
            while (keys[i] > pivot) ++i;
            while (keys[j] < pivot) --j;
            if (i <= j) {
                const uint64_t hold = keys[i];
                keys[i++] = keys[j];
                keys[j--] = hold;
            }
        }
        if (cut <= j) {
            right = j;
        } else if (cut >= i) {
            left = i;
        } else {
            break;
        }
    }
}

__declspec(dllexport)
void mrc_batch(const float *restrict y, const double *restrict x_abs, const float *restrict ratio,
              const float *restrict divisor, const uint32_t *restrict swap,
              float *restrict quotient, float *restrict amplitude, double *restrict output,
              size_t packets, abs_single abs_matlab)
{
    const size_t n = packets * CARRIERS * SYMBOLS;
    for (size_t offset = 0; offset < n; offset += CARRIERS * SYMBOLS) {
        for (size_t s = 0; s < CARRIERS * SYMBOLS; ++s) {
            const size_t i = offset + s;
            const float a = y[2*i];
            const float b = y[2*i + 1];
            const float major = swap[s] ? b : a;
            const float minor = swap[s] ? a : b;
            const float imag = (minor - major*ratio[s]) / divisor[s];
            quotient[2*i] = (major + minor*ratio[s]) / divisor[s];
            quotient[2*i + 1] = swap[s] ? -imag : imag;
        }
    }
    abs_matlab(amplitude, quotient, 1, 1, n);

    for (size_t row = 0; row < packets * CARRIERS; ++row) {
        const float *a = amplitude + row * SYMBOLS;
        const float *received = y + row * SYMBOLS * 2;
        const double *transmit = x_abs + (row % CARRIERS) * SYMBOLS;
        float total = 0.0f;
        for (int s = 0; s < SYMBOLS; ++s) total += a[s];
        const float mean = total / SYMBOLS;
        uint64_t keys[SYMBOLS];
        for (int s = 0; s < SYMBOLS; ++s) {
            const float q = 1.0f / fabsf(a[s] - mean);
            uint32_t bits;
            memcpy(&bits, &q, sizeof bits);
            keys[s] = ((uint64_t)bits << 8) | (255 - s);
        }
        select_prefix(keys, SYMBOLS, 34);
        select_prefix(keys, 35, 9);
        double numer = 0.0;
        double denom = 0.0;
        for (int s = 0; s < 35; ++s) {
            const int symbol = 255 - (int)(keys[s] & 255);
            const double re = received[2*symbol];
            const double im = received[2*symbol + 1];
            const double x = transmit[symbol];
            numer += x * sqrt(re*re + im*im);
            denom += x * x;
            if (s == 9) output[3*row + 1] = numer / denom;
        }
        output[3*row] = a[239];
        output[3*row + 2] = numer / denom;
    }
}
