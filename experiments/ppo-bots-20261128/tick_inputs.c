// One collector3-f32-v1 observation. Input rounds to float32 at the same
// boundary as state_v6.build. All arithmetic below uses double, as in v5.build.
#include <math.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    float state[2][9];
    float status[17][2];
    float items[8][19], powers[2][4][9], platforms[10][5], spawner[12];
} Raw;

typedef struct {
    double ff[2][13], fc[2][10], mask[2], move[2], power[2];
    double itf[8][7], itc[8][8], pwf[2][4][5], pwc[2][4][3], pwid[2][4];
    double plf[10][2], plc[10][3], wf[7], wc[2], held[2][2];
} Packed;

static double zero_nan(double value) { return isnan(value) ? 0.0 : value; }
static double clip(double value, double lo, double hi) {
    return value < lo ? lo : value > hi ? hi : value;
}
static int time_code(double value) {
    return value == 0 ? 1 : value == -1 ? 2 : value == -2 ? 3 : value == -3 || !isfinite(value) ? 4 : 0;
}
static double relative(double value, double now) {
    return time_code(value) == 0 ? (value - now) / 1000.0 : 0.0;
}
static int owner(double value, int first, int second) {
    double id = trunc(zero_nan(value));
    return id == second ? 2 : id == first ? 1 : id == 0 ? 0 : 3;
}

int pack_tick(const Raw *raw, size_t raw_bytes, Packed *out, size_t out_bytes,
              double now, int first, int second) {
    if (raw_bytes != sizeof(Raw) || out_bytes != sizeof(Packed)) return 0;
    for (int j = 0; j < 2; j++) {
        double s[9], c[17];
        for (int i = 0; i < 9; i++) s[i] = zero_nan(raw->state[j][i]);
        for (int i = 0; i < 17; i++) c[i] = zero_nan(raw->status[i][j]);
        if (fabs(s[6]) > INT32_MAX) return 0;
        double *f = out->ff[j], *k = out->fc[j];
        f[0] = isfinite(raw->state[j][0]);
        f[1] = s[0]/1000; f[2] = s[1]/1000;
        f[3] = clip(s[2]/100,-30,30); f[4] = clip(s[3]/100,-30,30);
        f[5] = clip(s[4]/100,0,10); f[6] = s[8]/3;
        f[7] = clip(c[0],0,8)/3; f[8] = clip(c[1]/100,0,10);
        f[9] = clip(c[2],0,8)/7; f[10] = clip(c[3],0,1000)/320;
        f[11] = clip(c[4],0,5000)/2500; f[12] = clip(c[5],0,300)/60;
        k[0] = clip(s[5],0,7);
        for (int i = 1; i <= 5; i++) k[i] = c[i+5] != 0;
        k[6] = clip(c[11],0,2); k[7] = clip(c[12],0,2);
        k[8] = clip(c[13],0,2); k[9] = clip(c[14],0,3);
        out->mask[j] = (int32_t)s[6] & 1023;
        out->move[j] = clip(c[15],0,4999); out->power[j] = clip(c[16]+1,0,4999);
        for (int i = 0; i < 2; i++)
            out->held[j][i] = isnan(raw->status[13+i][j]) ? -1 : c[13+i];
    }
    for (int j = 0; j < 8; j++) {
        double v[19];
        for (int i = 0; i < 19; i++) v[i] = zero_nan(raw->items[j][i]);
        double *f = out->itf[j], *k = out->itc[j];
        double age = relative(v[10],now), armed = relative(v[15],now);
        double left = time_code(v[10]) == 0 && v[11] > 0 ? v[11]/1000 + age : 0;
        f[0] = v[3]/1000; f[1] = v[4]/1000;
        f[2] = clip(v[5]/100,-30,30); f[3] = clip(v[6]/100,-30,30);
        f[4] = clip(-age,0,60)/10; f[5] = clip(left,0,60)/10;
        f[6] = clip(-armed,0,60)/10 * (time_code(v[15]) == 0);
        k[0] = v[0] > 0; k[1] = clip(v[1],0,255); k[2] = clip(v[2],0,7);
        k[3] = owner(v[7],first,second); k[4] = owner(v[12],first,second);
        k[5] = v[13] != 0; k[6] = v[14] != 0; k[7] = v[18] != 0;
        for (int i = 0; i < 7; i++) f[i] *= k[0];
    }
    for (int j = 0; j < 2; j++) for (int p = 0; p < 4; p++) {
        const float *v = raw->powers[j][p];
        int present = v[0] > 0;
        for (int i = 0; i < 4; i++) out->pwf[j][p][i] = zero_nan(v[3+i])/1000 * present;
        out->pwf[j][p][4] = clip(zero_nan(v[7]),0,300)/60 * present;
        out->pwc[j][p][0] = present; out->pwc[j][p][1] = clip(zero_nan(v[2]),0,15);
        out->pwc[j][p][2] = zero_nan(v[8]) != 0;
        out->pwid[j][p] = present ? clip(zero_nan(v[1])+1,0,4999) : 0;
    }
    for (int j = 0; j < 10; j++) {
        const float *v = raw->platforms[j];
        int present = v[0] > 0;
        for (int i = 0; i < 2; i++) out->plf[j][i] = zero_nan(v[2+i])/1000 * present;
        out->plc[j][0] = present; out->plc[j][1] = clip(zero_nan(v[1]),0,31);
        out->plc[j][2] = zero_nan(v[4]) != 0;
    }
    const float *sp = raw->spawner;
    for (int j = 0; j < 2; j++) {
        double next = sp[j*5+4];
        out->wc[j] = time_code(next);
        out->wf[3*j] = clip(relative(next,now),-5,60)/10;
        out->wf[3*j+1] = clip(sp[j*5+3],0,8)/4;
        out->wf[3*j+2] = clip(sp[j*5+2],0,8)/4;
    }
    out->wf[6] = clip(zero_nan(sp[11])/480000,-2,2);
    return 1;
}
