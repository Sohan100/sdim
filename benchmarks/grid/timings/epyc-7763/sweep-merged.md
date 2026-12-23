# sweep-merged

SDIM revision `b27a61e3371556af69daf5a9064c52b188c7ae4c`.

Run the grid with `--threads 1,4,16,64 --circuits rot-d5,rot-d11 --steps frame_sample,dem_sample,decoder_setup,decode --batches 1024,65536 --outputs default,packed --tools sdim,stim,pymatching,xtim`. The [protocol](README.md) describes the common flags and environment.

Across both orders there were 416 measurements, 288 unsupported cases and 0 cases above the size limit.

| Circuit | Threads | Step | Shots | Form | Tool | Unit | SDIM first | SDIM last |
|---|---:|---|---:|---|---|---|---:|---:|
| rot-d11 | 1 | decode | 1024 | — | pymatching | µs/shot | 5.025985 | 5.015666 |
| rot-d11 | 1 | decode | 1024 | — | sdim | µs/shot | 2.020064 | 2.026581 |
| rot-d11 | 1 | decode | 65536 | — | pymatching | µs/shot | 5.11384 | 5.106625 |
| rot-d11 | 1 | decode | 65536 | — | sdim | µs/shot | 1.959654 | 1.963006 |
| rot-d11 | 1 | decoder_setup | — | — | pymatching | µs/call | 25989.08 | 25698.75 |
| rot-d11 | 1 | decoder_setup | — | — | sdim | µs/call | 7040.405 | 7098.202 |
| rot-d11 | 1 | dem_sample | 1024 | default | sdim | µs/shot | 0.3764357 | 0.3762504 |
| rot-d11 | 1 | dem_sample | 1024 | default | stim | µs/shot | 5.568973 | 5.578302 |
| rot-d11 | 1 | dem_sample | 1024 | packed | sdim | µs/shot | 0.3351404 | 0.3361365 |
| rot-d11 | 1 | dem_sample | 1024 | packed | stim | µs/shot | 5.374438 | 5.373681 |
| rot-d11 | 1 | dem_sample | 1024 | packed | xtim | µs/shot | 0.213049 | 0.2143601 |
| rot-d11 | 1 | dem_sample | 65536 | default | sdim | µs/shot | 0.4401433 | 0.4399099 |
| rot-d11 | 1 | dem_sample | 65536 | default | stim | µs/shot | 4.529092 | 4.539248 |
| rot-d11 | 1 | dem_sample | 65536 | packed | sdim | µs/shot | 0.3096005 | 0.3114427 |
| rot-d11 | 1 | dem_sample | 65536 | packed | stim | µs/shot | 5.361682 | 5.345567 |
| rot-d11 | 1 | dem_sample | 65536 | packed | xtim | µs/shot | 0.2098546 | 0.2097085 |
| rot-d11 | 1 | frame_sample | 1024 | default | sdim | µs/shot | 0.799101 | 0.7904125 |
| rot-d11 | 1 | frame_sample | 1024 | default | stim | µs/shot | 3.812287 | 3.81824 |
| rot-d11 | 1 | frame_sample | 1024 | packed | sdim | µs/shot | 0.7866681 | 0.7816531 |
| rot-d11 | 1 | frame_sample | 1024 | packed | stim | µs/shot | 3.604685 | 3.609495 |
| rot-d11 | 1 | frame_sample | 1024 | packed | xtim | µs/shot | 0.7419114 | 0.7407035 |
| rot-d11 | 1 | frame_sample | 65536 | default | sdim | µs/shot | 0.3468642 | 0.346558 |
| rot-d11 | 1 | frame_sample | 65536 | default | stim | µs/shot | 4.389506 | 4.378665 |
| rot-d11 | 1 | frame_sample | 65536 | packed | sdim | µs/shot | 0.3287655 | 0.3260629 |
| rot-d11 | 1 | frame_sample | 65536 | packed | stim | µs/shot | 5.160093 | 5.111499 |
| rot-d11 | 1 | frame_sample | 65536 | packed | xtim | µs/shot | 0.3519393 | 0.3521422 |
| rot-d11 | 16 | decode | 1024 | — | pymatching | µs/shot | 5.054842 | 5.079461 |
| rot-d11 | 16 | decode | 1024 | — | sdim | µs/shot | 2.047751 | 2.024206 |
| rot-d11 | 16 | decode | 65536 | — | pymatching | µs/shot | 5.178623 | 5.193294 |
| rot-d11 | 16 | decode | 65536 | — | sdim | µs/shot | 1.975609 | 1.950834 |
| rot-d11 | 16 | decoder_setup | — | — | pymatching | µs/call | 26232.89 | 25948.01 |
| rot-d11 | 16 | decoder_setup | — | — | sdim | µs/call | 7190.87 | 7057.391 |
| rot-d11 | 16 | dem_sample | 1024 | default | sdim | µs/shot | 0.418391 | 0.4193882 |
| rot-d11 | 16 | dem_sample | 1024 | default | stim | µs/shot | 5.66744 | 5.656224 |
| rot-d11 | 16 | dem_sample | 1024 | packed | sdim | µs/shot | 0.3339856 | 0.3396917 |
| rot-d11 | 16 | dem_sample | 1024 | packed | stim | µs/shot | 5.462301 | 5.475738 |
| rot-d11 | 16 | dem_sample | 1024 | packed | xtim | µs/shot | 0.2391706 | 0.2385177 |
| rot-d11 | 16 | dem_sample | 65536 | default | sdim | µs/shot | 0.1450614 | 0.1432161 |
| rot-d11 | 16 | dem_sample | 65536 | default | stim | µs/shot | 4.59536 | 4.629004 |
| rot-d11 | 16 | dem_sample | 65536 | packed | sdim | µs/shot | 0.06752938 | 0.06803663 |
| rot-d11 | 16 | dem_sample | 65536 | packed | stim | µs/shot | 5.368833 | 5.428918 |
| rot-d11 | 16 | dem_sample | 65536 | packed | xtim | µs/shot | 0.01660111 | 0.01651903 |
| rot-d11 | 16 | frame_sample | 1024 | default | sdim | µs/shot | 0.7906112 | 0.8044295 |
| rot-d11 | 16 | frame_sample | 1024 | default | stim | µs/shot | 4.604438 | 3.887593 |
| rot-d11 | 16 | frame_sample | 1024 | packed | sdim | µs/shot | 0.7808224 | 0.7970202 |
| rot-d11 | 16 | frame_sample | 1024 | packed | stim | µs/shot | 4.048529 | 3.751498 |
| rot-d11 | 16 | frame_sample | 1024 | packed | xtim | µs/shot | 1.656084 | 1.642703 |
| rot-d11 | 16 | frame_sample | 65536 | default | sdim | µs/shot | 0.3470293 | 0.3521111 |
| rot-d11 | 16 | frame_sample | 65536 | default | stim | µs/shot | 4.918872 | 4.456798 |
| rot-d11 | 16 | frame_sample | 65536 | packed | sdim | µs/shot | 0.3268613 | 0.3327843 |
| rot-d11 | 16 | frame_sample | 65536 | packed | stim | µs/shot | 5.174458 | 5.273296 |
| rot-d11 | 16 | frame_sample | 65536 | packed | xtim | µs/shot | 0.03914832 | 0.04110706 |
| rot-d11 | 4 | decode | 1024 | — | pymatching | µs/shot | 5.081177 | 5.048707 |
| rot-d11 | 4 | decode | 1024 | — | sdim | µs/shot | 2.04187 | 2.030616 |
| rot-d11 | 4 | decode | 65536 | — | pymatching | µs/shot | 5.157686 | 5.187544 |
| rot-d11 | 4 | decode | 65536 | — | sdim | µs/shot | 1.946545 | 1.952694 |
| rot-d11 | 4 | decoder_setup | — | — | pymatching | µs/call | 26003.66 | 25880.07 |
| rot-d11 | 4 | decoder_setup | — | — | sdim | µs/call | 7069.166 | 7254.964 |
| rot-d11 | 4 | dem_sample | 1024 | default | sdim | µs/shot | 0.3755492 | 0.3732074 |
| rot-d11 | 4 | dem_sample | 1024 | default | stim | µs/shot | 5.556108 | 5.581857 |
| rot-d11 | 4 | dem_sample | 1024 | packed | sdim | µs/shot | 0.3352057 | 0.3379432 |
| rot-d11 | 4 | dem_sample | 1024 | packed | stim | µs/shot | 5.367016 | 5.452279 |
| rot-d11 | 4 | dem_sample | 1024 | packed | xtim | µs/shot | 0.2128205 | 0.2107764 |
| rot-d11 | 4 | dem_sample | 65536 | default | sdim | µs/shot | 0.1366769 | 0.1368149 |
| rot-d11 | 4 | dem_sample | 65536 | default | stim | µs/shot | 4.53154 | 4.544077 |
| rot-d11 | 4 | dem_sample | 65536 | packed | sdim | µs/shot | 0.08737748 | 0.08704837 |
| rot-d11 | 4 | dem_sample | 65536 | packed | stim | µs/shot | 5.379547 | 5.408803 |
| rot-d11 | 4 | dem_sample | 65536 | packed | xtim | µs/shot | 0.0537234 | 0.0534731 |
| rot-d11 | 4 | frame_sample | 1024 | default | sdim | µs/shot | 0.7936691 | 0.7891516 |
| rot-d11 | 4 | frame_sample | 1024 | default | stim | µs/shot | 3.806936 | 3.831188 |
| rot-d11 | 4 | frame_sample | 1024 | packed | sdim | µs/shot | 0.7809682 | 0.7803799 |
| rot-d11 | 4 | frame_sample | 1024 | packed | stim | µs/shot | 3.60242 | 3.663937 |
| rot-d11 | 4 | frame_sample | 1024 | packed | xtim | µs/shot | 1.150566 | 1.25318 |
| rot-d11 | 4 | frame_sample | 65536 | default | sdim | µs/shot | 0.3491462 | 0.3476555 |
| rot-d11 | 4 | frame_sample | 65536 | default | stim | µs/shot | 4.390373 | 4.416834 |
| rot-d11 | 4 | frame_sample | 65536 | packed | sdim | µs/shot | 0.3274929 | 0.3268413 |
| rot-d11 | 4 | frame_sample | 65536 | packed | stim | µs/shot | 5.154252 | 5.22413 |
| rot-d11 | 4 | frame_sample | 65536 | packed | xtim | µs/shot | 0.1304498 | 0.1285976 |
| rot-d11 | 64 | decode | 1024 | — | pymatching | µs/shot | 5.080877 | 5.070778 |
| rot-d11 | 64 | decode | 1024 | — | sdim | µs/shot | 2.020991 | 2.02345 |
| rot-d11 | 64 | decode | 65536 | — | pymatching | µs/shot | 5.126174 | 5.14535 |
| rot-d11 | 64 | decode | 65536 | — | sdim | µs/shot | 1.960235 | 1.961247 |
| rot-d11 | 64 | decoder_setup | — | — | pymatching | µs/call | 25699.48 | 25858.2 |
| rot-d11 | 64 | decoder_setup | — | — | sdim | µs/call | 7071.465 | 7101.462 |
| rot-d11 | 64 | dem_sample | 1024 | default | sdim | µs/shot | 0.4041707 | 0.3944864 |
| rot-d11 | 64 | dem_sample | 1024 | default | stim | µs/shot | 5.565604 | 5.552265 |
| rot-d11 | 64 | dem_sample | 1024 | packed | sdim | µs/shot | 0.3435051 | 0.3372812 |
| rot-d11 | 64 | dem_sample | 1024 | packed | stim | µs/shot | 5.369133 | 5.37805 |
| rot-d11 | 64 | dem_sample | 1024 | packed | xtim | µs/shot | 0.2377481 | 0.2330428 |
| rot-d11 | 64 | dem_sample | 65536 | default | sdim | µs/shot | 0.2010181 | 0.2034838 |
| rot-d11 | 64 | dem_sample | 65536 | default | stim | µs/shot | 4.534746 | 4.514715 |
| rot-d11 | 64 | dem_sample | 65536 | packed | sdim | µs/shot | 0.1774668 | 0.1781086 |
| rot-d11 | 64 | dem_sample | 65536 | packed | stim | µs/shot | 5.380928 | 5.373653 |
| rot-d11 | 64 | dem_sample | 65536 | packed | xtim | µs/shot | 0.01243561 | 0.01211458 |
| rot-d11 | 64 | frame_sample | 1024 | default | sdim | µs/shot | 0.7930215 | 0.7898213 |
| rot-d11 | 64 | frame_sample | 1024 | default | stim | µs/shot | 3.781051 | 3.804005 |
| rot-d11 | 64 | frame_sample | 1024 | packed | sdim | µs/shot | 0.7796955 | 0.7809308 |
| rot-d11 | 64 | frame_sample | 1024 | packed | stim | µs/shot | 4.039516 | 3.660709 |
| rot-d11 | 64 | frame_sample | 1024 | packed | xtim | µs/shot | 2.053029 | 2.077485 |
| rot-d11 | 64 | frame_sample | 65536 | default | sdim | µs/shot | 0.348434 | 0.3467323 |
| rot-d11 | 64 | frame_sample | 65536 | default | stim | µs/shot | 4.349856 | 4.387714 |
| rot-d11 | 64 | frame_sample | 65536 | packed | sdim | µs/shot | 0.327316 | 0.3255214 |
| rot-d11 | 64 | frame_sample | 65536 | packed | stim | µs/shot | 5.19314 | 5.174768 |
| rot-d11 | 64 | frame_sample | 65536 | packed | xtim | µs/shot | 0.03673426 | 0.0383278 |
| rot-d5 | 1 | decode | 1024 | — | pymatching | µs/shot | 0.3573457 | 0.3651647 |
| rot-d5 | 1 | decode | 1024 | — | sdim | µs/shot | 0.3932341 | 0.4517775 |
| rot-d5 | 1 | decode | 65536 | — | pymatching | µs/shot | 0.3577698 | 0.358993 |
| rot-d5 | 1 | decode | 65536 | — | sdim | µs/shot | 0.1210772 | 0.1204179 |
| rot-d5 | 1 | decoder_setup | — | — | pymatching | µs/call | 1857.253 | 1872.692 |
| rot-d5 | 1 | decoder_setup | — | — | sdim | µs/call | 717.7554 | 708.1045 |
| rot-d5 | 1 | dem_sample | 1024 | default | sdim | µs/shot | 0.0414979 | 0.04096864 |
| rot-d5 | 1 | dem_sample | 1024 | default | stim | µs/shot | 0.4635459 | 0.4665493 |
| rot-d5 | 1 | dem_sample | 1024 | packed | sdim | µs/shot | 0.03647752 | 0.03662519 |
| rot-d5 | 1 | dem_sample | 1024 | packed | stim | µs/shot | 0.4579526 | 0.4585733 |
| rot-d5 | 1 | dem_sample | 1024 | packed | xtim | µs/shot | 0.02245041 | 0.02240603 |
| rot-d5 | 1 | dem_sample | 65536 | default | sdim | µs/shot | 0.03295138 | 0.03299938 |
| rot-d5 | 1 | dem_sample | 65536 | default | stim | µs/shot | 0.3452171 | 0.3419979 |
| rot-d5 | 1 | dem_sample | 65536 | packed | sdim | µs/shot | 0.02738585 | 0.02751335 |
| rot-d5 | 1 | dem_sample | 65536 | packed | stim | µs/shot | 0.391699 | 0.3934214 |
| rot-d5 | 1 | dem_sample | 65536 | packed | xtim | µs/shot | 0.02073784 | 0.02070616 |
| rot-d5 | 1 | frame_sample | 1024 | default | sdim | µs/shot | 0.1683255 | 0.1664655 |
| rot-d5 | 1 | frame_sample | 1024 | default | stim | µs/shot | 0.3551595 | 0.3606092 |
| rot-d5 | 1 | frame_sample | 1024 | packed | sdim | µs/shot | 0.1498837 | 0.1465017 |
| rot-d5 | 1 | frame_sample | 1024 | packed | stim | µs/shot | 0.3502955 | 0.3502909 |
| rot-d5 | 1 | frame_sample | 1024 | packed | xtim | µs/shot | 0.08111151 | 0.08083885 |
| rot-d5 | 1 | frame_sample | 65536 | default | sdim | µs/shot | 0.03596842 | 0.0357379 |
| rot-d5 | 1 | frame_sample | 65536 | default | stim | µs/shot | 0.3548403 | 0.3517099 |
| rot-d5 | 1 | frame_sample | 65536 | packed | sdim | µs/shot | 0.03413132 | 0.03393685 |
| rot-d5 | 1 | frame_sample | 65536 | packed | stim | µs/shot | 0.3990972 | 0.4022392 |
| rot-d5 | 1 | frame_sample | 65536 | packed | xtim | µs/shot | 0.04075776 | 0.04108578 |
| rot-d5 | 16 | decode | 1024 | — | pymatching | µs/shot | 0.366999 | 0.3701543 |
| rot-d5 | 16 | decode | 1024 | — | sdim | µs/shot | 0.3961736 | 0.4445198 |
| rot-d5 | 16 | decode | 65536 | — | pymatching | µs/shot | 0.3674979 | 0.3678311 |
| rot-d5 | 16 | decode | 65536 | — | sdim | µs/shot | 0.1219161 | 0.1201159 |
| rot-d5 | 16 | decoder_setup | — | — | pymatching | µs/call | 1907.403 | 1899.25 |
| rot-d5 | 16 | decoder_setup | — | — | sdim | µs/call | 716.4407 | 711.2382 |
| rot-d5 | 16 | dem_sample | 1024 | default | sdim | µs/shot | 0.04598197 | 0.04656472 |
| rot-d5 | 16 | dem_sample | 1024 | default | stim | µs/shot | 0.4645091 | 0.4645525 |
| rot-d5 | 16 | dem_sample | 1024 | packed | sdim | µs/shot | 0.03644769 | 0.03658405 |
| rot-d5 | 16 | dem_sample | 1024 | packed | stim | µs/shot | 0.4620116 | 0.4591202 |
| rot-d5 | 16 | dem_sample | 1024 | packed | xtim | µs/shot | 0.02505148 | 0.02518147 |
| rot-d5 | 16 | dem_sample | 65536 | default | sdim | µs/shot | 0.05790772 | 0.05859883 |
| rot-d5 | 16 | dem_sample | 65536 | default | stim | µs/shot | 0.345059 | 0.3444897 |
| rot-d5 | 16 | dem_sample | 65536 | packed | sdim | µs/shot | 0.04524051 | 0.04635234 |
| rot-d5 | 16 | dem_sample | 65536 | packed | stim | µs/shot | 0.4015753 | 0.3935079 |
| rot-d5 | 16 | dem_sample | 65536 | packed | xtim | µs/shot | 0.002101952 | 0.002098674 |
| rot-d5 | 16 | frame_sample | 1024 | default | sdim | µs/shot | 0.1670566 | 0.1678761 |
| rot-d5 | 16 | frame_sample | 1024 | default | stim | µs/shot | 0.3548691 | 0.3510507 |
| rot-d5 | 16 | frame_sample | 1024 | packed | sdim | µs/shot | 0.149419 | 0.1467246 |
| rot-d5 | 16 | frame_sample | 1024 | packed | stim | µs/shot | 0.349932 | 0.3769229 |
| rot-d5 | 16 | frame_sample | 1024 | packed | xtim | µs/shot | 0.1780858 | 0.183339 |
| rot-d5 | 16 | frame_sample | 65536 | default | sdim | µs/shot | 0.03607117 | 0.0359144 |
| rot-d5 | 16 | frame_sample | 65536 | default | stim | µs/shot | 0.3547793 | 0.3504978 |
| rot-d5 | 16 | frame_sample | 65536 | packed | sdim | µs/shot | 0.03417007 | 0.03418412 |
| rot-d5 | 16 | frame_sample | 65536 | packed | stim | µs/shot | 0.3985186 | 0.4002761 |
| rot-d5 | 16 | frame_sample | 65536 | packed | xtim | µs/shot | 0.00641795 | 0.006457858 |
| rot-d5 | 4 | decode | 1024 | — | pymatching | µs/shot | 0.3617413 | 0.3638102 |
| rot-d5 | 4 | decode | 1024 | — | sdim | µs/shot | 0.3984685 | 0.4210669 |
| rot-d5 | 4 | decode | 65536 | — | pymatching | µs/shot | 0.3629169 | 0.3670287 |
| rot-d5 | 4 | decode | 65536 | — | sdim | µs/shot | 0.1216883 | 0.1194325 |
| rot-d5 | 4 | decoder_setup | — | — | pymatching | µs/call | 1869.252 | 1871.884 |
| rot-d5 | 4 | decoder_setup | — | — | sdim | µs/call | 711.0186 | 735.9626 |
| rot-d5 | 4 | dem_sample | 1024 | default | sdim | µs/shot | 0.04130115 | 0.0412929 |
| rot-d5 | 4 | dem_sample | 1024 | default | stim | µs/shot | 0.4599246 | 0.4708533 |
| rot-d5 | 4 | dem_sample | 1024 | packed | sdim | µs/shot | 0.03694618 | 0.03636808 |
| rot-d5 | 4 | dem_sample | 1024 | packed | stim | µs/shot | 0.4590818 | 0.4587539 |
| rot-d5 | 4 | dem_sample | 1024 | packed | xtim | µs/shot | 0.02276869 | 0.02246558 |
| rot-d5 | 4 | dem_sample | 65536 | default | sdim | µs/shot | 0.01409299 | 0.01416716 |
| rot-d5 | 4 | dem_sample | 65536 | default | stim | µs/shot | 0.3468605 | 0.3483972 |
| rot-d5 | 4 | dem_sample | 65536 | packed | sdim | µs/shot | 0.01142025 | 0.01145458 |
| rot-d5 | 4 | dem_sample | 65536 | packed | stim | µs/shot | 0.39219 | 0.3915829 |
| rot-d5 | 4 | dem_sample | 65536 | packed | xtim | µs/shot | 0.005458425 | 0.00548315 |
| rot-d5 | 4 | frame_sample | 1024 | default | sdim | µs/shot | 0.1685345 | 0.1669746 |
| rot-d5 | 4 | frame_sample | 1024 | default | stim | µs/shot | 0.3546655 | 0.3659248 |
| rot-d5 | 4 | frame_sample | 1024 | packed | sdim | µs/shot | 0.1482304 | 0.1478941 |
| rot-d5 | 4 | frame_sample | 1024 | packed | stim | µs/shot | 0.350975 | 0.3508497 |
| rot-d5 | 4 | frame_sample | 1024 | packed | xtim | µs/shot | 0.1314598 | 0.1290807 |
| rot-d5 | 4 | frame_sample | 65536 | default | sdim | µs/shot | 0.03580467 | 0.03567834 |
| rot-d5 | 4 | frame_sample | 65536 | default | stim | µs/shot | 0.3513184 | 0.3540277 |
| rot-d5 | 4 | frame_sample | 65536 | packed | sdim | µs/shot | 0.03397357 | 0.03400534 |
| rot-d5 | 4 | frame_sample | 65536 | packed | stim | µs/shot | 0.3979863 | 0.3965717 |
| rot-d5 | 4 | frame_sample | 65536 | packed | xtim | µs/shot | 0.01551862 | 0.01561296 |
| rot-d5 | 64 | decode | 1024 | — | pymatching | µs/shot | 0.3652227 | 0.3632897 |
| rot-d5 | 64 | decode | 1024 | — | sdim | µs/shot | 0.4156776 | 0.4153381 |
| rot-d5 | 64 | decode | 65536 | — | pymatching | µs/shot | 0.3658078 | 0.3675594 |
| rot-d5 | 64 | decode | 65536 | — | sdim | µs/shot | 0.1208084 | 0.1209514 |
| rot-d5 | 64 | decoder_setup | — | — | pymatching | µs/call | 1876.795 | 1855.438 |
| rot-d5 | 64 | decoder_setup | — | — | sdim | µs/call | 712.7335 | 710.5279 |
| rot-d5 | 64 | dem_sample | 1024 | default | sdim | µs/shot | 0.04372908 | 0.04346852 |
| rot-d5 | 64 | dem_sample | 1024 | default | stim | µs/shot | 0.4619968 | 0.4624708 |
| rot-d5 | 64 | dem_sample | 1024 | packed | sdim | µs/shot | 0.03638564 | 0.03635526 |
| rot-d5 | 64 | dem_sample | 1024 | packed | stim | µs/shot | 0.4587524 | 0.4578829 |
| rot-d5 | 64 | dem_sample | 1024 | packed | xtim | µs/shot | 0.02515797 | 0.0260079 |
| rot-d5 | 64 | dem_sample | 65536 | default | sdim | µs/shot | 0.1335113 | 0.1365544 |
| rot-d5 | 64 | dem_sample | 65536 | default | stim | µs/shot | 0.3442337 | 0.3465083 |
| rot-d5 | 64 | dem_sample | 65536 | packed | sdim | µs/shot | 0.1201362 | 0.1198322 |
| rot-d5 | 64 | dem_sample | 65536 | packed | stim | µs/shot | 0.4014662 | 0.3900036 |
| rot-d5 | 64 | dem_sample | 65536 | packed | xtim | µs/shot | 0.004685862 | 0.003500299 |
| rot-d5 | 64 | frame_sample | 1024 | default | sdim | µs/shot | 0.1662896 | 0.1674447 |
| rot-d5 | 64 | frame_sample | 1024 | default | stim | µs/shot | 0.3531289 | 0.3522538 |
| rot-d5 | 64 | frame_sample | 1024 | packed | sdim | µs/shot | 0.1477469 | 0.1475139 |
| rot-d5 | 64 | frame_sample | 1024 | packed | stim | µs/shot | 0.3508911 | 0.3927055 |
| rot-d5 | 64 | frame_sample | 1024 | packed | xtim | µs/shot | 0.316738 | 0.2902095 |
| rot-d5 | 64 | frame_sample | 65536 | default | sdim | µs/shot | 0.03575216 | 0.0357121 |
| rot-d5 | 64 | frame_sample | 65536 | default | stim | µs/shot | 0.3513015 | 0.348994 |
| rot-d5 | 64 | frame_sample | 65536 | packed | sdim | µs/shot | 0.03408084 | 0.03392663 |
| rot-d5 | 64 | frame_sample | 65536 | packed | stim | µs/shot | 0.4049822 | 0.399435 |
| rot-d5 | 64 | frame_sample | 65536 | packed | xtim | µs/shot | 0.007121319 | 0.007367311 |

## Comparison with each tool

The verdict uses unrounded times in both orders. A tie includes cases that switched order.

| Threads | Tool | Faster | Tie | Slower | No SDIM time | One order |
|---:|---|---:|---:|---:|---:|---:|
| 1 | pymatching | 5 | 0 | 1 | 0 | 0 |
| 1 | stim | 16 | 0 | 0 | 0 | 0 |
| 1 | xtim | 3 | 1 | 12 | 0 | 0 |
| 4 | pymatching | 5 | 0 | 1 | 0 | 0 |
| 4 | stim | 16 | 0 | 0 | 0 | 0 |
| 4 | xtim | 2 | 0 | 14 | 0 | 0 |
| 16 | pymatching | 5 | 0 | 1 | 0 | 0 |
| 16 | stim | 16 | 0 | 0 | 0 | 0 |
| 16 | xtim | 4 | 0 | 12 | 0 | 0 |
| 64 | pymatching | 5 | 0 | 1 | 0 | 0 |
| 64 | stim | 16 | 0 | 0 | 0 | 0 |
| 64 | xtim | 4 | 0 | 12 | 0 | 0 |
