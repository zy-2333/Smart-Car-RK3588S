#include "zf_common_headfile.h"

float64 randn(void){
    static uint8_t hasSpare = 0;
    static float64 spare;
    if(hasSpare){
        hasSpare = 0;
        return spare;
    }
    float64 u, v, s;
    do{
        u = (float64)rand() / RAND_MAX * 2.0 - 1.0;
        v = (float64)rand() / RAND_MAX * 2.0 - 1.0;
        s = u * u + v * v;
    } while(s >= 1.0 || s == 0.0);
    s = sqrt(-2.0 * log(s) / s);
    spare = v * s;
    hasSpare = 1;
    return u * s;
}

