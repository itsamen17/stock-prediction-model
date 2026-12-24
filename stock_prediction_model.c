#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>

#ifndef MAX_PRICES
#define MAX_PRICES 10000
#endif

#ifndef DEFAULT_WINDOW
#define DEFAULT_WINDOW 20
#endif

#define FORECAST_DAYS  5

static double prices[MAX_PRICES];
static int    n_prices = 0;

enum { MODEL_MEAN = 0, MODEL_TREND = 1, MODEL_AR = 2, MODEL_COUNT = 3 };

static const char *MODEL_NAMES[MODEL_COUNT] = {
    "moving average", "linear trend", "AR(1)"
};

typedef struct {
    double a;
    double b;
} Model;

static Model fit_model(int model_id, int end, int window)
{
    int start = end - window + 1;
    if (start < 0) start = 0;
    int count = end - start + 1;

    Model m = { prices[end], 0.0 };

    if (model_id == MODEL_MEAN) {
        double sum = 0.0;
        for (int i = start; i <= end; i++) sum += prices[i];
        m.a = sum / count;
    } else if (model_id == MODEL_TREND) {
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (int i = start; i <= end; i++) {
            double x = (double)(i - end);
            double y = prices[i];
            sx  += x;
            sy  += y;
            sxx += x * x;
            sxy += x * y;
        }
        double denom = count * sxx - sx * sx;
        if (denom != 0.0) {
            m.b = (count * sxy - sx * sy) / denom;
            m.a = (sy - m.b * sx) / count;
        }
    } 
    else 
    {
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        int pairs = 0;
        for (int i = start + 1; i <= end; i++) {
            double x = prices[i - 1];
            double y = prices[i];
            sx  += x;
            sy  += y;
            sxx += x * x;
            sxy += x * y;
            pairs++;
        }
        double denom = pairs * sxx - sx * sx;
        if (pairs > 1 && denom != 0.0) {
            m.b = (pairs * sxy - sx * sy) / denom;
            m.a = (sy - m.b * sx) / pairs;
        }
    }
    return m;
}

static double forecast(const Model *m, int model_id, double last_price, int h)
{
    if (model_id == MODEL_MEAN)
        return m->a;

    if (model_id == MODEL_TREND)
        return m->a + m->b * h;

    double x = last_price;
    for (int step = 0; step < h; step++)
        x = m->a + m->b * x;
    return x;
}

static int backtest(int model_id, int window, double *rmse_out, double *mape_out)
{
    double sum_sq = 0.0, sum_ape = 0.0;
    int tested = 0;

    for (int t = window; t < n_prices; t++) {
        Model m = fit_model(model_id, t - 1, window);
        double pred = forecast(&m, model_id, prices[t - 1], 1);
        double err  = pred - prices[t];

        sum_sq  += err * err;
        sum_ape += fabs(err) / prices[t];
        tested++;
    }

    if (tested == 0) return 0;
    *rmse_out = sqrt(sum_sq / tested);     
    *mape_out = 100.0 * sum_ape / tested;     
    return tested;
}

static int parse_number(const char *s, double *out)
{
    char *end;
    while (*s && isspace((unsigned char)*s)) s++;
    if (*s == '\0') return 0;

    double v = strtod(s, &end);
    if (end == s) return 0;

    while (*end && isspace((unsigned char)*end)) end++;
    if (*end != '\0') return 0;

    *out = v;
    return 1;
}

static int load_csv(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) return -1;

    char line[512];
    n_prices = 0;

    while (fgets(line, sizeof line, f)) {
        line[strcspn(line, "\r\n")] = '\0';    
        if (line[0] == '\0') continue;

        char *fields[16];
        int nf = 0;
        char *p = line;
        while (nf < 16) {
            fields[nf++] = p;
            char *comma = strchr(p, ',');
            if (!comma) break;
            *comma = '\0';
            p = comma + 1;
        }

        double v;
        int ok = 0;
        if (nf >= 5) 
            ok = parse_number(fields[4], &v);
        if (!ok)    
             ok = parse_number(fields[nf - 1], &v);
        if (ok && v > 0.0 && n_prices < MAX_PRICES)
            prices[n_prices++] = v;
    }

    fclose(f);
    return n_prices;
}

static void generate_sample(int count)
{
    unsigned long seed = 12345;
    double price = 100.0;
    n_prices = 0;

    for (int i = 0; i < count; i++) {
        seed = seed * 1103515245UL + 12345UL;                 
        double u = (double)((seed >> 16) & 0x7FFF) / 32767.0; 
        double noise = (u - 0.5) * 1.6;                       
        double drift = 0.08;
        double cycle = 0.9 * sin(i * 0.15);

        price = price + drift + cycle + noise;
        if (price < 1.0) price = 1.0;
        prices[n_prices++] = price;
    }
}


int main(int argc, char **argv)
{
    const char *path = (argc > 1) ? argv[1] : NULL;
    int loaded = 0;

    if (path) {
        loaded = load_csv(path);
        if (loaded < 0)
            fprintf(stderr, "Could not open '%s'. Using sample data instead.\n", path);
    }
    if (loaded <= 0) {
        if (!path) printf("No CSV given, so using generated sample data.\n");
        generate_sample(260);
    }

    int window = DEFAULT_WINDOW;
    if (n_prices < window + 2) {
        fprintf(stderr, "Need at least %d prices, got %d. Nothing to do.\n",
                window + 2, n_prices);
        return 1;
    }

    printf("Loaded %d daily closing prices. Last close: %.2f\n",
           n_prices, prices[n_prices - 1]);
    printf("Training window: last %d days per prediction.\n\n", window);

    double best_rmse = 0.0;
    int best = -1;

    printf("Walk-forward backtest (%d one-day-ahead predictions each)\n",
           n_prices - window);
    printf("  %-16s %10s %10s\n", "model", "RMSE", "MAPE %");

    for (int id = 0; id < MODEL_COUNT; id++) {
        double rmse, mape;
        int tested = backtest(id, window, &rmse, &mape);
        if (tested == 0) continue;

        printf("  %-16s %10.3f %9.2f%%\n", MODEL_NAMES[id], rmse, mape);
        if (best < 0 || rmse < best_rmse) {
            best = id;
            best_rmse = rmse;
        }
    }

    if (best < 0) {
        fprintf(stderr, "All backtests failed (bad data?).\n");
        return 1;
    }

    Model final_model = fit_model(best, n_prices - 1, window);

    printf("\nBest backtest model: %s\n", MODEL_NAMES[best]);
    if (best == MODEL_MEAN)
        printf("  %d-day average: %.2f\n", window, final_model.a);
    else if (best == MODEL_TREND)
        printf("  Trend: %+.3f per day (fitted value on last day: %.2f)\n",
               final_model.b, final_model.a);
    else
        printf("  p[t] = %.3f + %.4f * p[t-1]\n", final_model.a, final_model.b);

    printf("\nForecast (not investment advice):\n");
    for (int h = 1; h <= FORECAST_DAYS; h++) {
        printf("  day +%d: %.2f\n", h,
               forecast(&final_model, best, prices[n_prices - 1], h));
    }

    printf("\nNote: forecast error grows quickly with distance, and real prices\n"
           "react to news that no price-only model can see. Use this to learn,\n"
           "not to trade.\n");
    return 0;
}
