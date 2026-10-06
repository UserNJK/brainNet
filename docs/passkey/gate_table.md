Ridge-probe accuracy of the passkey (10 keys, chance 0.10) from the lobe's reservoir spike counts.

| run | lobe | ms/token | engine | step-0 bug | episodes (test) | at digit | end of chunk | at question | rate Hz | scale (rec) |
|---|---|---|---|---|---|---|---|---|---|---|
| gate_gpu/t10ms | FROZEN | 10 | gpu | no | 1000 (200) | 0.320 | 0.105 | 0.170 | 98.8 | 1.00 (1.00) |
| gate_gpu_stpres/t10ms | FROZEN | 10 | gpu | no | 1000 (200) | 0.320 | 0.105 | 0.170 | 98.8 | 1.00 (1.00) |
| gate_gpu/t50ms | FROZEN | 50 | gpu | no | 1000 (200) | 0.755 | 0.085 | 0.080 | 97.3 | 1.00 (1.00) |
| gate_gpu_decay/t50ms | FROZEN | 50 | gpu | no | 1000 (200) | 0.755 | 0.085 | 0.080 | 97.3 | 1.00 (1.00) |
| gate_gpu_stpres/t50ms | FROZEN | 50 | gpu | no | 1000 (200) | 0.755 | 0.085 | 0.080 | 97.3 | 1.00 (1.00) |
| gate_gpu/t100ms | FROZEN | 100 | gpu | no | 1000 (200) | 0.890 | 0.120 | 0.065 | 97.2 | 1.00 (1.00) |
| gate_gpu_decay/t100ms | FROZEN | 100 | gpu | no | 1000 (200) | 0.890 | 0.120 | 0.065 | 97.2 | 1.00 (1.00) |
| gate_gpu_hidden/t100ms | FROZEN | 100 | gpu | no | 1000 (200) | 0.890 | 0.120 | 0.065 | 97.2 | 1.00 (1.00) |
| gate_gpu_stpres/t100ms | FROZEN | 100 | gpu | no | 1000 (200) | 0.890 | 0.120 | 0.065 | 97.2 | 1.00 (1.00) |
| gate_gpu/t200ms | FROZEN | 200 | gpu | no | 1000 (200) | 0.990 | 0.090 | 0.115 | 97.1 | 1.00 (1.00) |
| gate_gpu_stpres/t200ms | FROZEN | 200 | gpu | no | 1000 (200) | 0.990 | 0.090 | 0.115 | 97.1 | 1.00 (1.00) |
| gate_gpu/t500ms | FROZEN | 500 | gpu | no | 1000 (200) | 0.995 | 0.120 | 0.070 | 97.1 | 1.00 (1.00) |
| gate_gpu_hidden/t500ms | FROZEN | 500 | gpu | no | 1000 (200) | 0.995 | 0.120 | 0.070 | 97.1 | 1.00 (1.00) |
| gate_gpu_stpres/t500ms | FROZEN | 500 | gpu | no | 1000 (200) | 0.995 | 0.120 | 0.070 | 97.1 | 1.00 (1.00) |
| gate_gpu/t10ms | STP | 10 | gpu | no | 1000 (200) | 0.105 | 0.085 | 0.095 | 98.4 | 80.73 (1.00) |
| gate_gpu/t50ms | STP | 50 | gpu | no | 1000 (200) | 0.125 | 0.110 | 0.075 | 90.7 | 79.64 (1.00) |
| gate_gpu/t100ms | STP | 100 | gpu | no | 1000 (200) | 0.320 | 0.050 | 0.105 | 90.0 | 80.18 (1.00) |
| gate_gpu_hidden/t100ms | STP | 100 | gpu | no | 1000 (200) | 0.320 | 0.050 | 0.105 | 90.0 | 80.18 (1.00) |
| gate_gpu/t200ms | STP | 200 | gpu | no | 1000 (200) | 0.510 | 0.110 | 0.105 | 92.6 | 84.07 (1.00) |
| gate_gpu/t500ms | STP | 500 | gpu | no | 1000 (200) | 0.700 | 0.060 | 0.090 | 96.8 | 89.96 (1.00) |
| gate_gpu_hidden/t500ms | STP | 500 | gpu | no | 1000 (200) | 0.700 | 0.060 | 0.090 | 96.8 | 89.96 (1.00) |
| gate_gpu_stpres/t10ms | STP_RES | 10 | gpu | no | 1000 (200) | 0.250 | 0.090 | 0.095 | 99.2 | 1.00 (15.06) |
| gate_gpu_decay/t50ms | STP_RES | 50 | gpu | no | 1000 (200) | 0.750 | 0.075 | 0.095 | 101.2 | 1.00 (15.17) |
| gate_gpu_stpres/t50ms | STP_RES | 50 | gpu | no | 1000 (200) | 0.750 | 0.075 | 0.095 | 101.2 | 1.00 (15.17) |
| gate_gpu_decay/t100ms | STP_RES | 100 | gpu | no | 1000 (200) | 0.915 | 0.100 | 0.105 | 101.5 | 1.00 (15.17) |
| gate_gpu_hidden/t100ms | STP_RES | 100 | gpu | no | 1000 (200) | 0.900 | 0.075 | 0.105 | 101.5 | 1.00 (15.17) |
| gate_gpu_stpres/t100ms | STP_RES | 100 | gpu | no | 1000 (200) | 0.915 | 0.100 | 0.105 | 101.5 | 1.00 (15.17) |
| gate_gpu_stpres/t200ms | STP_RES | 200 | gpu | no | 1000 (200) | 0.975 | 0.095 | 0.075 | 100.7 | 1.00 (15.80) |
| gate_gpu_hidden/t500ms | STP_RES | 500 | gpu | no | 1000 (200) | 1.000 | 0.110 | 0.105 | 99.0 | 1.00 (17.02) |
| gate_gpu_stpres/t500ms | STP_RES | 500 | gpu | no | 1000 (200) | 1.000 | 0.060 | 0.110 | 99.0 | 1.00 (17.02) |
| gate | FROZEN | 10 | cpu | yes | 1000 (200) | 0.135 | 0.090 | 0.070 | 107.8 | 1.00 (1.00) |
| gate_50ms | FROZEN | 50 | cpu | yes | 600 (120) | 0.417 | 0.100 | 0.125 | 106.6 | 1.00 (1.00) |
| gate_100ms | FROZEN | 100 | cpu | yes | 400 (80) | 0.588 | 0.113 | 0.050 | 106.4 | 1.00 (1.00) |
| gate_200ms | FROZEN | 200 | cpu | yes | 300 (60) | 0.833 | 0.117 | 0.033 | 106.4 | 1.00 (1.00) |
| gate | STP | 10 | cpu | yes | 1000 (200) | 0.100 | 0.130 | 0.115 | 113.0 | 98.90 (1.00) |

Analog references (same token stream, no spikes):

| run | key-token vector | chunk mean | ESN leak 0.1 | ESN leak 0.03 |
|---|---|---|---|---|
| gate | 1.000 | 0.995 | 0.990 | 1.000 |
| gate_100ms | 1.000 | 0.988 | 0.938 | 1.000 |
| gate_200ms | 1.000 | 0.983 | 0.900 | 1.000 |
| gate_50ms | 1.000 | 0.992 | 1.000 | 1.000 |
| gate_gpu/t100ms | 1.000 | 0.995 | 0.990 | 1.000 |
| gate_gpu/t10ms | 1.000 | 0.995 | 0.990 | 1.000 |
| gate_gpu/t200ms | 1.000 | 0.995 | 0.990 | 1.000 |
| gate_gpu/t500ms | 1.000 | 0.995 | 0.990 | 1.000 |
| gate_gpu/t50ms | 1.000 | 0.995 | 0.990 | 1.000 |
| gate_gpu_decay/t100ms | 1.000 | 0.995 | 0.990 | 1.000 |
| gate_gpu_decay/t50ms | 1.000 | 0.995 | 0.990 | 1.000 |
| gate_gpu_hidden/t100ms | 1.000 | 0.995 | 0.990 | 1.000 |
| gate_gpu_hidden/t500ms | 1.000 | 0.995 | 0.990 | 1.000 |
| gate_gpu_stpres/t100ms | 1.000 | 0.995 | 0.990 | 1.000 |
| gate_gpu_stpres/t10ms | 1.000 | 0.995 | 0.990 | 1.000 |
| gate_gpu_stpres/t200ms | 1.000 | 0.995 | 0.990 | 1.000 |
| gate_gpu_stpres/t500ms | 1.000 | 0.995 | 0.990 | 1.000 |
| gate_gpu_stpres/t50ms | 1.000 | 0.995 | 0.990 | 1.000 |
