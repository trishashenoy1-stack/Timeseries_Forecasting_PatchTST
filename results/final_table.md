# Final results: ETTh1, input L=336

All errors are on **scaled** data (train mean/std). Lower is better. **Bold** = best value in that column *for that horizon* (ties are all bold).

## Table 1: full test set, all models with all-column scores

Every test window (2,785 windows at H=96 down to 2,161 at H=720). `*_all` = averaged over all 7 columns; `*_OT` = oil temperature only.

| H | model | mse_all | mae_all | mse_OT | mae_OT |
|---|---|---|---|---|---|
| 96 | naive | 1.294 | 0.713 | 0.069 | 0.203 |
| 96 | seasonal_naive_24 | 0.512 | 0.433 | 0.071 | 0.211 |
| 96 | ridge | **0.370** | **0.392** | 0.064 | 0.184 |
| 96 | dlinear | 0.389 | 0.413 | 0.103 | 0.249 |
| 96 | dlinear_revin | 0.381 | 0.401 | 0.053 | 0.175 |
| 96 | patchtst | 0.372 | 0.396 | **0.052** | **0.171** |
| 192 | naive | 1.325 | 0.733 | 0.092 | 0.236 |
| 192 | seasonal_naive_24 | 0.581 | 0.469 | 0.092 | 0.237 |
| 192 | ridge | **0.404** | **0.413** | 0.092 | 0.223 |
| 192 | dlinear | 0.423 | 0.432 | 0.108 | 0.249 |
| 192 | dlinear_revin | 0.416 | 0.423 | **0.067** | **0.199** |
| 192 | patchtst | 0.409 | 0.419 | 0.068 | 0.200 |
| 336 | naive | 1.330 | 0.746 | 0.113 | 0.265 |
| 336 | seasonal_naive_24 | 0.650 | 0.501 | 0.111 | 0.263 |
| 336 | ridge | **0.433** | **0.434** | 0.136 | 0.285 |
| 336 | dlinear | 0.451 | 0.452 | 0.174 | 0.331 |
| 336 | dlinear_revin | 0.453 | 0.446 | **0.077** | **0.218** |
| 336 | patchtst | 0.443 | 0.443 | 0.082 | 0.226 |
| 720 | naive | 1.335 | 0.755 | 0.129 | 0.283 |
| 720 | seasonal_naive_24 | 0.655 | 0.514 | 0.125 | 0.280 |
| 720 | ridge | 0.470 | 0.489 | 0.299 | 0.466 |
| 720 | dlinear | 0.514 | 0.521 | 0.417 | 0.557 |
| 720 | dlinear_revin | 0.457 | **0.465** | **0.096** | **0.244** |
| 720 | patchtst | **0.456** | 0.471 | 0.099 | 0.248 |

Not in this table: arima_112, arima_111. ARIMA was run on OT only and on every 24th test window, so it has no all-column scores and its OT scores come from a different set of windows. It is compared fairly in Table 2.

## Table 2: OT only, on the same every-24th test windows ARIMA used

Every model here was scored on exactly the same windows (n_windows column), so this is the fair comparison with ARIMA. These numbers are **not** comparable with Table 1: they use fewer windows.

| H | model | mse_OT | mae_OT | n_windows |
|---|---|---|---|---|
| 96 | naive | 0.0647 | 0.1971 | 117 |
| 96 | seasonal_naive_24 | 0.0715 | 0.2107 | 117 |
| 96 | ridge | 0.0638 | 0.1845 | 117 |
| 96 | dlinear | 0.1039 | 0.2510 | 117 |
| 96 | dlinear_revin | 0.0522 | 0.1742 | 117 |
| 96 | arima_112 | 0.0559 | 0.1775 | 117 |
| 96 | arima_111 | 0.0562 | 0.1782 | 117 |
| 96 | patchtst | **0.0519** | **0.1714** | 117 |
| 192 | naive | 0.0880 | 0.2291 | 113 |
| 192 | seasonal_naive_24 | 0.0913 | 0.2366 | 113 |
| 192 | ridge | 0.0916 | 0.2229 | 113 |
| 192 | dlinear | 0.1085 | 0.2491 | 113 |
| 192 | dlinear_revin | **0.0679** | **0.1995** | 113 |
| 192 | arima_112 | 0.0711 | 0.2028 | 113 |
| 192 | arima_111 | 0.0721 | 0.2043 | 113 |
| 192 | patchtst | 0.0680 | 0.1997 | 113 |
| 336 | naive | 0.1049 | 0.2545 | 107 |
| 336 | seasonal_naive_24 | 0.1104 | 0.2629 | 107 |
| 336 | ridge | 0.1354 | 0.2849 | 107 |
| 336 | dlinear | 0.1741 | 0.3317 | 107 |
| 336 | dlinear_revin | **0.0764** | **0.2174** | 107 |
| 336 | arima_112 | 0.0823 | 0.2239 | 107 |
| 336 | arima_111 | 0.0840 | 0.2265 | 107 |
| 336 | patchtst | 0.0822 | 0.2264 | 107 |
| 720 | naive | 0.1163 | 0.2690 | 91 |
| 720 | seasonal_naive_24 | 0.1253 | 0.2796 | 91 |
| 720 | ridge | 0.2985 | 0.4658 | 91 |
| 720 | dlinear | 0.4201 | 0.5587 | 91 |
| 720 | dlinear_revin | **0.0973** | **0.2453** | 91 |
| 720 | arima_112 | 0.1045 | 0.2530 | 91 |
| 720 | arima_111 | 0.1047 | 0.2530 | 91 |
| 720 | patchtst | 0.0998 | 0.2487 | 91 |

## Figures (results/figures/)

- `mse_all_by_horizon.png`: MSE over all 7 columns vs horizon (Table 1 models).
- `mse_ot_by_horizon.png`: OT-only MSE vs horizon; left = full test set (Table 1), right = every-24th windows (Table 2, all models that could be scored there, including ARIMA).
- `windows_H{96,192,336,720}.png`: the 5 fixed test windows, in degrees: 336-hour history, the truth, and each model's forecast.
